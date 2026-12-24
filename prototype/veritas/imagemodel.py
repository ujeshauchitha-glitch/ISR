"""Learned picture score: does the noise in this picture behave like a camera's?

profile  - camera physics. Sensor noise grows with brightness, so the noise level is first fitted against
           brightness, then every region is compared with what that fit predicts. Pasted or repainted regions
           stand out even in dark or bright areas.
cooc     - how neighbouring pixel differences occur together (steganalysis-style co-occurrence counts). Built from
           subtractions and table counts only.
scan     - windows of several shapes slide over a grain map and report the most and least grainy region, compared
           with what its brightness predicts. This is what finds a small pasted patch.
A small neural net and a logistic regression each turn all three into one score. They are trained on the picture bank of
fakebank.py: thousands of randomised, made-up generators, every picture as made and re-shared. The unseen generator G3
and the HELD_OUT families are never in the bank.
"""
from __future__ import annotations

import base64
import functools

import numpy as np

from .common import box_blur, gray, radial_spectrum

OFFSET = 16384            # larger than any pixel difference used below
BANK_SEED, BANK_JOBS = 200000, 2100           # 32 pictures per part, each also re-shared once


def integ(a):
    I = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    np.cumsum(np.cumsum(a, 0), 1, out=I[1:, 1:])
    return I
def win(I, k, s): return I[k:, k:][::s, ::s] - I[:-k, k:][::s, ::s] - I[k:, :-k][::s, ::s] + I[:-k, :-k][::s, ::s]
def noise_profile(img):
    g = gray(img).astype(np.float64); f = {}
    sm = box_blur(g, 5); res = g - box_blur(g, 3)
    gy, gx = np.gradient(sm); tex = np.sqrt(gx * gx + gy * gy); tex = box_blur(tex, 5)
    flat = (tex <= np.quantile(tex, .6)) & (sm > .04) & (sm < .96)
    r2 = np.where(flat, res * res, 0.0); If, Ir, Ig = integ(flat.astype(float)), integ(r2), integ(np.where(flat, sm, 0))
    # noise vs brightness on 8 x 8 windows
    n = win(If, 8, 4); ok = n >= 40
    v = win(Ir, 8, 4)[ok] / n[ok] + 1e-8; b = win(Ig, 8, 4)[ok] / n[ok]
    if ok.sum() > 12:
        x, y = np.log(b), np.log(v); w = np.ones(len(x))
        for _ in range(4):
            A = np.stack([x, np.ones_like(x)], 1) * w[:, None]; c = np.linalg.solve(A.T @ (A) + 1e-3 * np.eye(2), A.T @ (y * w)); e = y - c[0] * x - c[1]
            s = 1.4826 * np.median(np.abs(e)) + 1e-3; w = np.sqrt(1 / (1 + (e / (2 * s)) ** 2))
        f["nlf_slope"], f["nlf_scatter"], f["nlf_level"], f["nlf_range"] = c[0], np.log(s), c[1], x.std()
    else: c = np.array([0, np.log(v.mean()) if len(v) else -8]); f.update(nlf_slope=0, nlf_scatter=0, nlf_level=c[1], nlf_range=0)
    ex = np.exp(c[0] * np.log(sm[flat]) + c[1]); e0 = np.zeros_like(sm); e0[flat] = ex; Ie = integ(e0)     # noise the fit expects, flat areas only
    for k in (10, 16, 24):
        n = win(If, k, 2); ok = n >= .45 * k * k
        q = np.log((win(Ir, k, 2)[ok] + 1e-9) / (win(Ie, k, 2)[ok] + 1e-9)) if ok.any() else np.zeros(1)
        f[f"loc_min{k}"], f[f"loc_max{k}"], f[f"loc_sd{k}"] = q.min(), q.max(), q.std()
    z = res[flat] / np.sqrt(ex); z2 = z * z; m2 = z2.mean(); f["kurt"] = np.log((z2 * z2).mean() / m2 ** 2)
    zf = np.zeros_like(res); zf[flat] = z
    for dy, dx in ((0, 1), (1, 1), (0, 2), (2, 2), (0, 3), (0, 4)):
        H = lambda dy, dx: np.einsum("ij,ij", zf[:zf.shape[0] - dy, :zf.shape[1] - dx], zf[dy:, dx:]) / np.count_nonzero(flat[:zf.shape[0] - dy, :zf.shape[1] - dx] & flat[dy:, dx:]) / m2
        f[f"ac{dy}{dx}"] = .5 * (H(dy, dx) + H(dx, dy))
    S = radial_spectrum(zf, 16); f.update({f"rs{i}": S[i] - S[4:].mean() for i in range(2, 16)})
    return f


@functools.lru_cache(maxsize=16)
def _levels(q, T):
    """Table: difference + OFFSET -> clip(round(difference / q), -T, T) + T."""
    return (np.clip(np.round(np.arange(-OFFSET, OFFSET + 1) / q), -T, T) + T).astype(np.uint8)


def cooc(d, q, T=2):
    """Joint counts of 3 neighbouring quantised differences, along and across; sign- and direction-symmetric."""
    B = 2 * T + 1                                                # T = 2: codes run to 124, so 8 bits are enough
    k = _levels(q, T).take(d + OFFSET)                       # table look-up instead of divide, round and clip
    h = np.bincount((k[:, :-2] * (B * B) + k[:, 1:-1] * B + k[:, 2:]).ravel(), minlength=B ** 3)
    h += np.bincount((k[:-2] * (B * B) + k[1:-1] * B + k[2:]).ravel(), minlength=B ** 3)
    return h.astype(float)
_s = None
def fold(h):
    global _s
    if _s is None:
        i = np.arange(125); a, b, c = i // 25, i // 5 % 5, i % 5; n = lambda a, b, c: a * 25 + b * 5 + c
        rep = np.minimum.reduce([n(a, b, c), n(c, b, a), n(4 - a, 4 - b, 4 - c), n(4 - c, 4 - b, 4 - a)]); u, _s = np.unique(rep, return_inverse=True)
    v = np.bincount(_s, h); return np.sqrt(v / v.sum())
def rich(img):
    c = (np.clip(img, 0, 1) * 255).astype(np.int32); R, G, B = c[..., 0], c[..., 1], c[..., 2]
    Y = R + 2 * G + B; f = []                                  # 4 x luma
    d1 = Y[:, 1:] - Y[:, :-1]; d1v = (Y[1:] - Y[:-1])
    for d, qs in ((Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:] - 4 * Y[1:-1, 1:-1], (12, 32)),
                  (2 * (Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:]) - Y[:-2, :-2] - Y[:-2, 2:] - Y[2:, :-2] - Y[2:, 2:] - 4 * Y[1:-1, 1:-1], (12, 32))):
        for q in qs: f.append(fold(cooc(d, q)))
    for q in (6, 16): f.append(fold(cooc(d1, q) * 1.0)); f.append(fold(cooc(d1v, q)))
    for C in (R - G, B - G):                                    # colour noise
        d = C[:-2, 1:-1] + C[2:, 1:-1] + C[1:-1, :-2] + C[1:-1, 2:] - 4 * C[1:-1, 1:-1]; f.append(fold(cooc(d, 3)))
    # size of the residual at each brightness (what sensor noise ties together)
    d = np.abs(Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:] - 4 * Y[1:-1, 1:-1]); b = np.minimum(Y[1:-1, 1:-1] // 102, 9); l = np.minimum(np.searchsorted([4, 10, 20, 36, 60, 100], d.ravel()), 6)
    H = np.bincount(b.ravel() * 7 + l, minlength=70).reshape(10, 7) + .5; f.append(np.where(H.sum(1, keepdims=True) > 60, np.sqrt(H / H.sum(1, keepdims=True)), np.nan).ravel()); f.append(np.sqrt(H.sum(1) / H.sum()))
    return np.concatenate(f)


SCAN_WINDOWS = ((14, 14), (22, 22), (32, 24), (24, 32), (40, 30))


def scan(img) -> np.ndarray:
    """Is the grain wrong somewhere? Three grain maps (log size, share of dead pixels, capped size), each compared with
    its mean at that brightness, then averaged over sliding windows. Returns extremes and spread per window shape."""
    g = gray(img).astype(np.float64)
    h = (g[:-2, :-2] + g[:-2, 2:] + g[2:, :-2] + g[2:, 2:] + 4 * g[1:-1, 1:-1]
         - 2 * (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]))          # blind to edges and slopes
    e = np.abs(h) * 255
    level = np.clip((box_blur(g, 5)[1:-1, 1:-1] * 8).astype(int), 0, 7).ravel()
    n = np.maximum(np.bincount(level, minlength=8), 1)
    out = []
    for m in (np.log(np.minimum(e, np.quantile(e, .9) + 1e-6) + .5), (e < 1.5).astype(float), np.minimum(e, np.median(e) * 1.5)):
        r = m - (np.bincount(level, m.ravel(), 8) / n)[level].reshape(m.shape)
        r -= np.median(r)
        sd = r.std() + 1e-6
        I = integ(r / sd)
        for a, b in SCAN_WINDOWS:
            w = (I[a:, b:] - I[:-a, b:] - I[a:, :-b] + I[:-a, :-b])[::2, ::2] / np.sqrt(a * b)
            out += [w.max(), w.min(), w.std()]
        out.append(np.log(sd))
    return np.array(out)


N_SCAN = 3 * (3 * len(SCAN_WINDOWS) + 1)


def features(img: np.ndarray, basic: dict) -> tuple[np.ndarray, dict]:
    """(feature vector, camera-physics profile). basic: the hand-made measurements of image_forensics."""
    p = noise_profile(img)
    return np.concatenate([list(basic.values()), list(p.values()), scan(img), rich(img)]), p


class ImageModel:
    """Two scores from the same standardised features (the physics part also enters squared).

    net     - a neural net with one hidden layer. Far better on known kinds of fake, above all once re-shared.
    linear  - logistic regression. Weaker, but it holds up slightly better on generators it has never seen."""
    HIDDEN, EPOCHS, BATCH, RATE, SMOOTH = 160, 25, 128, 1e-3, 0.02
    ARRAYS = ("fill", "m0", "s0", "mu", "sd", "w", "W1", "W2")

    def _z(self, X):
        X = np.where(np.isfinite(X), X, self.fill)
        A = np.clip((X[:, :self.k] - self.m0) / self.s0, -5, 5) ** 2
        return np.c_[np.clip((np.c_[X, A] - self.mu) / self.sd, -6, 6), np.ones(len(X), np.float32)].astype(np.float32)

    def fit(self, X, y, k: int, l2: float = 0.01, seed: int = 0):
        X, y = np.array(X, np.float32), np.asarray(y, np.float32)
        self.k = k
        X[~np.isfinite(X)] = np.nan
        self.fill = np.nan_to_num(np.nanmean(X, 0, dtype=np.float64)).astype(np.float32)
        X = np.where(np.isnan(X), self.fill, X)
        real = X[y == 0, :k].astype(np.float64)
        self.m0, self.s0 = real.mean(0).astype(np.float32), (real.std(0) + 1e-9).astype(np.float32)
        E = np.c_[X, np.clip((X[:, :k] - self.m0) / self.s0, -5, 5) ** 2]
        self.mu = E.mean(0, dtype=np.float64).astype(np.float32)
        self.sd = (E.std(0, dtype=np.float64) + 1e-6).astype(np.float32)
        del E
        Z = self._z(X)
        r = np.random.default_rng(seed)
        self._fit_linear(Z, y, r.permutation(len(y))[:10000], l2)
        self._fit_net(Z, y, r)
        return self

    def _fit_linear(self, Z, y, some, l2):
        Z, y = Z[some].astype(np.float64), y[some].astype(np.float64)
        w = np.zeros(Z.shape[1])
        sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        for _ in range(12):                                   # Newton steps
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            H = (Z * (p * (1 - p) * sw + 1e-6)[:, None]).T @ Z / len(Z) + l2 * np.eye(len(w))
            w -= np.linalg.solve(H, Z.T @ ((p - y) * sw) / len(Z) + l2 * w)
        self.w = w.astype(np.float32)

    def _fit_net(self, Z, y, r):
        """Adam with a cosine learning rate, class-balanced logistic loss."""
        n, d, h = len(Z), Z.shape[1], self.HIDDEN
        P = [r.normal(0, np.sqrt(2 / d), (d, h)).astype(np.float32),
             r.normal(0, 0.1 * np.sqrt(2 / h), (h + 1, 1)).astype(np.float32)]
        M, V = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
        sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean())).astype(np.float32)
        goal = y * (1 - 2 * self.SMOOTH) + self.SMOOTH
        steps, t = self.EPOCHS * (n // self.BATCH), 0
        for _ in range(self.EPOCHS):
            order = r.permutation(n)
            for i in range(0, n - self.BATCH + 1, self.BATCH):
                b = order[i:i + self.BATCH]
                a0 = Z[b]
                a1 = np.maximum(a0 @ P[0], 0)
                out = (a1 @ P[1][:-1])[:, 0] + P[1][-1, 0]
                g = ((1 / (1 + np.exp(-np.clip(out, -30, 30))) - goal[b]) * sw[b] / self.BATCH)[:, None]
                G = [a0.T @ ((g @ P[1][:-1].T) * (a1 > 0)), np.r_[a1.T @ g, g.sum(0, keepdims=True)]]
                t += 1
                rate = self.RATE * 0.5 * (1 + np.cos(np.pi * t / steps))
                for j in (0, 1):
                    M[j] += np.float32(0.1) * (G[j] - M[j])
                    V[j] += np.float32(0.001) * (G[j] * G[j] - V[j])
                    P[j] -= np.float32(rate) * (M[j] / np.float32(1 - 0.9 ** t)
                                                / (np.sqrt(V[j] / np.float32(1 - 0.999 ** t)) + np.float32(1e-8)))
        self.W1, self.W2 = P

    def scores(self, X):
        """(net, linear), each above 0 when the picture looks synthetic or edited."""
        Z = self._z(np.atleast_2d(X))
        net = (np.maximum(Z @ self.W1, 0) @ self.W2[:-1])[:, 0] + self.W2[-1, 0]
        return np.clip(net, -12, 12), np.clip(Z @ self.w, -12, 12)

    def score(self, x) -> tuple[float, float]:
        net, lin = self.scores(x)
        return float(net[0]), float(lin[0])

    def to_dict(self):
        a = {n: getattr(self, n).astype("<f4") for n in self.ARRAYS}
        return dict(k=self.k, **{n: [list(v.shape), base64.b64encode(v.tobytes()).decode()] for n, v in a.items()})

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.k = d["k"]
        for n in cls.ARRAYS:
            shape, data = d[n]
            setattr(m, n, np.frombuffer(base64.b64decode(data), "<f4").reshape(shape))
        return m

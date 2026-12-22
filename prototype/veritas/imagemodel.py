"""Learned picture score: does the noise in this picture behave like a camera's?

profile  - camera physics. Sensor noise grows with brightness, so the noise level is first fitted against
           brightness, then every region is compared with what that fit predicts. Pasted or repainted regions
           stand out even in dark or bright areas.
cooc     - how neighbouring pixel differences occur together (steganalysis-style co-occurrence counts). Built from
           subtractions and table counts only.
A logistic regression turns both into one score. It is trained on its own simulated picture bank, half of it
re-shared (cropped, rescaled, recoloured, recompressed). The unseen generator family G3 is never in the bank.
"""
from __future__ import annotations

import functools

import numpy as np

from .common import box_blur, gray, radial_spectrum

OFFSET = 16384            # larger than any pixel difference used below
BANK_KINDS = ("real", "real_denoised", "real_heavy", "G1", "G2", "splice")
BANK_SEED, BANK_JOBS, BANK_PER_JOB = 91000, 160, 60


def integ(a):
    I = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    np.cumsum(np.cumsum(a, 0), 1, out=I[1:, 1:])
    return I
def win(I, k, s): return I[k:, k:][::s, ::s] - I[:-k, k:][::s, ::s] - I[k:, :-k][::s, ::s] + I[:-k, :-k][::s, ::s]
def noise_profile(img):
    g = gray(img).astype(np.float64); f = {}
    sm = box_blur(g, 5); res = g - box_blur(g, 3)
    gy, gx = np.gradient(sm); tex = np.hypot(gy, gx); tex = box_blur(tex, 5)
    flat = (tex <= np.quantile(tex, .6)) & (sm > .04) & (sm < .96)
    r2 = np.where(flat, res ** 2, 0.0); If, Ir, Ig = integ(flat.astype(float)), integ(r2), integ(np.where(flat, sm, 0))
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
    exp = np.exp(c[0] * np.log(np.clip(sm, .04, .96)) + c[1]); Ie = integ(np.where(flat, exp, 0))
    for k in (10, 16, 24):
        n = win(If, k, 2); ok = n >= .45 * k * k
        q = np.log((win(Ir, k, 2)[ok] + 1e-9) / (win(Ie, k, 2)[ok] + 1e-9)) if ok.any() else np.zeros(1)
        f[f"loc_min{k}"], f[f"loc_max{k}"], f[f"loc_sd{k}"] = q.min(), q.max(), q.std()
    z = res[flat] / np.sqrt(exp[flat]); m2 = (z ** 2).mean(); f["kurt"] = np.log((z ** 4).mean() / m2 ** 2)
    zf = np.where(flat, res / np.sqrt(exp), 0)
    for dy, dx in ((0, 1), (1, 1), (0, 2), (2, 2), (0, 3), (0, 4)):
        H = lambda dy, dx: (zf[:zf.shape[0] - dy, :zf.shape[1] - dx] * zf[dy:, dx:]).sum() / (flat[:zf.shape[0] - dy, :zf.shape[1] - dx] & flat[dy:, dx:]).sum() / m2
        f[f"ac{dy}{dx}"] = .5 * (H(dy, dx) + H(dx, dy))
    S = radial_spectrum(zf, 16); f.update({f"rs{i}": S[i] - S[4:].mean() for i in range(2, 16)})
    return f


@functools.lru_cache(maxsize=16)
def _levels(q, T):
    """Table: difference + OFFSET -> clip(round(difference / q), -T, T) + T."""
    return (np.clip(np.round(np.arange(-OFFSET, OFFSET + 1) / q), -T, T) + T).astype(np.int64)


def cooc(d, q, T=2):
    """Joint counts of 3 neighbouring quantised differences, along and across; sign- and direction-symmetric."""
    B = 2 * T + 1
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


def features(img: np.ndarray, basic: dict) -> tuple[np.ndarray, dict]:
    """(feature vector, camera-physics profile). basic: the hand-made measurements of image_forensics."""
    p = noise_profile(img)
    return np.concatenate([list(basic.values()), list(p.values()), rich(img)]), p


class ImageModel:
    """Logistic regression on standardised features; the physics part also enters squared."""

    def _z(self, X):
        X = np.where(np.isfinite(X), X, self.fill)
        A = np.clip((X[:, :self.k] - self.m0) / self.s0, -5, 5) ** 2
        return np.c_[np.clip((np.c_[X, A] - self.mu) / self.sd, -6, 6), np.ones(len(X))]

    def fit(self, X, y, k: int, l2: float = 0.01):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.k = k
        X = np.where(np.isfinite(X), X, np.nan)
        self.fill = np.nan_to_num(np.nanmean(X, 0))
        X = np.where(np.isnan(X), self.fill, X)
        self.m0, self.s0 = X[y == 0, :k].mean(0), X[y == 0, :k].std(0) + 1e-9
        E = np.c_[X, np.clip((X[:, :k] - self.m0) / self.s0, -5, 5) ** 2]
        self.mu, self.sd = E.mean(0), E.std(0) + 1e-6
        Z = self._z(X)
        w = np.zeros(Z.shape[1])
        sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        for _ in range(12):                                   # Newton steps
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            H = (Z * (p * (1 - p) * sw + 1e-6)[:, None]).T @ Z / len(Z) + l2 * np.eye(len(w))
            w -= np.linalg.solve(H, Z.T @ ((p - y) * sw) / len(Z) + l2 * w)
        self.w = w
        return self

    def score(self, x) -> float:
        return float(np.clip(self._z(np.atleast_2d(x)) @ self.w, -12, 12)[0])

    def to_dict(self):
        return dict(k=self.k, **{n: np.round(getattr(self, n), 9).tolist() for n in ("fill", "m0", "s0", "mu", "sd", "w")})

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.k = d["k"]
        for n in ("fill", "m0", "s0", "mu", "sd", "w"):
            setattr(m, n, np.array(d[n]))
        return m

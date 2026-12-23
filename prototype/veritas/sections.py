"""Section-by-section checks: WHERE in a recording or video is something wrong?

One number for a whole file hides a short edit: five altered seconds in a long speech disappear in the average. Here
the file is cut into overlapping windows of several lengths, every window is measured on its own, and a small neural net
scores each one. The most suspicious window decides, so the limit is set on whole genuine files (their most suspicious
window), which keeps false alarms the same however many windows a file has.
"""
from __future__ import annotations

import numpy as np

from .feedsim import FPS, SR
from .imagemodel import ImageModel


class SectionModel(ImageModel):
    """Scores every window. A short window swings more than a long one: 0.8 s of real speech is sometimes perfectly
    steady by chance. So each window length has its own zero: the level only 1 in 200 genuine files goes beyond."""
    HIDDEN, EPOCHS, BATCH, RATE, SMOOTH = 64, 40, 128, 2e-3, 0.02
    ARRAYS = ImageModel.ARRAYS + ("zero",)
    sizes = ()
    zero = np.zeros(4, np.float32)

    def _rank(self, W):
        """0 = the whole file, 1.. = the window sizes."""
        n = np.array([b - a for a, b in W])
        r = np.searchsorted(self.sizes, n) + 1
        r[0] = 0
        return r

    def set_zero(self, genuine):
        """genuine: (windows, measurements) of authentic files that were not trained on."""
        top = [[] for _ in range(len(self.sizes) + 1)]
        for W, X in genuine:
            s, r = self.scores(X)[0], self._rank(W)
            for i in set(r.tolist()):
                top[i].append(s[r == i].max())
        self.zero = np.zeros(4, np.float32)
        self.zero[:len(top)] = [np.quantile(t, 0.995) if t else 0 for t in top]
        return self

    def judge(self, W, X):
        """One score per window, comparable between lengths; above 0 is rare for genuine files."""
        return self.scores(X)[0] - self.zero[self._rank(W)]


class VoiceModel(SectionModel):
    sizes = (80, 150)


class VideoModel(SectionModel):
    sizes = (14, 26, 50)


def windows(n: int, sizes, step: int):
    """(start, end) pairs covering n units; the whole file is always one of them."""
    out = [(0, n)]
    for s in sizes:
        if s < n:
            starts = list(range(0, n - s + 1, step))
            if starts[-1] != n - s:
                starts.append(n - s)
            out += [(a, a + s) for a in starts]
    return out


def ranges(hits, total):
    """Merge overlapping suspicious windows into (start, end) stretches."""
    out = []
    for a, b in sorted(hits):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, min(b, total)) for a, b in out]


# ------------------------------------------------------------------------------------------------ video
VIDEO_SIZES, VIDEO_STEP = VideoModel.sizes, 4
LAGS = np.arange(-12, 13)


def video_signals(face_noise, bg_noise, temporal, residual, mouth, loudness, colour, width, skin_step, tone,
                  back_tone, rows) -> dict:
    """Per-frame measurements from video_forensics, as plain arrays of the same length."""
    return dict(face=np.log10(face_noise + 1e-5), bg=np.log10(bg_noise + 1e-5), temporal=np.log10(temporal + 1e-5),
                residual=residual, mouth=mouth, loud=loudness, colour=colour, width=width,
                skin=np.log10(skin_step + 1e-5), tone=tone, back=back_tone, rows=rows)


def _by_length(W):
    """Windows of one length are measured together: (their positions in W, one row of indices per window)."""
    a, b = np.array(W).T
    for n in dict.fromkeys((b - a).tolist()):
        at = np.flatnonzero(b - a == n)
        yield at, a[at][:, None] + np.arange(n)


def _lag_match(m, l, W):
    """Correlation of mouth[t] with loudness[t - k] inside every window, for every lag k (running sums, no loops over
    windows). Fewer than 10 usable frames: -1; no movement or no sound: 0."""
    T = len(m)
    a, b = np.array(W).T
    out = np.full((len(LAGS), len(W)), -1.0)
    m, l = m - m.mean(), l - l.mean()
    for i, k in enumerate(LAGS):
        u, v = m[max(k, 0):T + min(k, 0)], l[max(-k, 0):T - max(k, 0)]
        S = np.concatenate([np.zeros((5, 1)), np.cumsum([u, v, u * u, v * v, u * v], 1)], 1)
        p = a + max(k, 0)
        q = np.maximum(np.minimum(b, T + min(k, 0)), p)
        n = q - p
        ok = n >= 10
        x, y, xx, yy, xy = (S[:, q - max(k, 0)] - S[:, p - max(k, 0)])[:, ok] / n[ok]
        su, sv = np.sqrt(np.maximum(xx - x * x, 0)), np.sqrt(np.maximum(yy - y * y, 0))
        moving = (su > 1e-4) & (sv > 1e-4)
        out[i, ok] = np.where(moving, (xy - x * y) / np.where(moving, su * sv, 1), 0.0)
    return out.T


def video_windows(s: dict):
    T = len(s["bg"])
    W = windows(T, VIDEO_SIZES, VIDEO_STEP)
    med = lambda v: np.median(v, 1)
    fb, tb = s["face"] - s["bg"], s["temporal"] - s["bg"]
    base = dict(fb=np.median(fb), tb=np.median(tb), bg=np.median(s["bg"]))
    m, l = s["mouth"], np.sqrt(s["loud"])
    sb = s["skin"] - s["temporal"]
    jump = lambda v: np.abs(v[1:-1] - 0.5 * (v[:-2] + v[2:]))        # flicker: not explained by the frames around it
    edge = lambda v: np.r_[v[:1], v, v[-1:]]
    skin_fl, back_fl = edge(jump(s["tone"].mean(1))), edge(jump(s["back"]))
    hue = s["tone"] - s["tone"].mean(1, keepdims=True)
    hue_fl, width_fl = edge(np.abs(hue[1:-1] - 0.5 * (hue[:-2] + hue[2:])).max(1)), edge(jump(s["rows"]))
    X = np.empty((len(W), 32), np.float32)
    # lips against sound: does the natural delay (0-2 frames) explain the mouth, or a different one?
    c = _lag_match(m, l, W)
    near, far = c[:, 12:15].max(1), np.maximum(c[:, :10].max(1), c[:, 16:].max(1))
    for at, ix in _by_length(W):
        n = ix.shape[1]
        w = s["width"][ix]
        fbw, tbw, bgw, sbw = med(fb[ix]), med(tb[ix]), med(s["bg"][ix]), med(sb[ix])
        rest_fb, scene = np.zeros(len(at)), np.zeros(len(at))
        if T - n > 8:                                                # compared with everything outside the window
            t = np.arange(T - n)
            out = t + (t >= ix[:, :1]) * n
            rest_fb = fbw - med(fb[out])
            # a different scene cut in (ordinary editing) looks different in the background too
            scene = np.abs(s["back"][ix].mean(1) - s["back"][out].mean(1))
        x = [fbw, fb[ix].mean(1), tbw, np.quantile(tb[ix], .2, axis=1), bgw, med(s["face"][ix]), fbw - base["fb"], tbw - base["tb"],
             rest_fb, bgw - base["bg"], np.log(s["residual"][ix].min(1) + 1e-3),
             np.log10(s["colour"][ix].std(1).mean(1) + 1e-5), np.log10(w.std(1) / (w.mean(1) + 1e-6) + 1e-4), m[ix].std(1),
             sbw, sbw - np.median(sb), scene, np.log10(back_fl[ix].max(1) + 1e-5)]
        for v in (skin_fl, back_fl, hue_fl, width_fl):
            x += [np.log10(med(v[ix]) + 1e-5), np.log10(np.quantile(v[ix], .85, axis=1) + 1e-5)]
        x += [near[at], far[at], (near - far)[at], np.abs(LAGS[c[at].argmax(1)]), l[ix].std(1), np.full(len(at), np.log(n))]
        X[at] = np.stack(x, 1)
    return W, X


# ------------------------------------------------------------------------------------------------ voice
VOICE_SIZES, VOICE_STEP = VoiceModel.sizes, 20                    # 10 ms steps: 0.8 s and 1.5 s


def _known(v):
    """Rows sorted with the missing values (NaN) last, and how many are known in each row."""
    return np.sort(v, 1), (~np.isnan(v)).sum(1)


def _quantile(ranked, n, q, need):
    """Quantile of the known values of every row; NaN if there are fewer than `need`."""
    pos = np.maximum(n - 1, 0) * q
    lo = np.floor(pos).astype(int)
    r = np.arange(len(n))
    a, b = ranked[r, lo], ranked[r, np.minimum(lo + 1, np.maximum(n - 1, 0))]
    return np.where(n >= need, a + (b - a) * (pos - lo), np.nan)


def voice_windows(f0, rms_db, bands):
    """f0: pitch per 10 ms (NaN where there is none); rms_db: loudness; bands: [steps, 3] energy in dB."""
    n = len(f0)
    lf = np.log(f0)
    curves = []
    for k in (1, 2, 4):                                    # how irregular is the pitch over 20, 40 and 80 ms?
        d = np.full(n, np.nan)
        d[k:-k] = lf[k:-k] - 0.5 * (lf[:-2 * k] + lf[2 * k:])
        d[np.abs(d) > 0.15] = np.nan
        curves.append(np.abs(d))
    top = np.quantile(rms_db, 0.95)
    W = windows(n, VOICE_SIZES, VOICE_STEP)
    X = np.empty((len(W), 20), np.float32)
    for at, ix in _by_length(W):
        r, x = rms_db[ix], []
        for d in curves:
            v, cnt = _known(d[ix])
            mean = np.where(cnt >= 12, np.nansum(v, 1) / np.maximum(cnt, 1), np.nan)
            x += [np.log10(_quantile(v, cnt, q, 12) + 1e-5) for q in (.5, .8)] + [np.log10(mean + 1e-5)]
        loud = r > top - 18
        x += [r.min(1) - top, np.quantile(r, .1, axis=1) - top, loud.mean(1), np.isnan(lf[ix]).mean(1),
              np.full(len(at), np.log(ix.shape[1]))]
        x += [_quantile(*_known(np.where(loud, bands[:, i][ix], np.nan)), .5, 6) for i in range(3)]
        x += [bands[:, i][ix].min(1) - top for i in range(3)]
        X[at] = np.stack(x, 1)
    return W, X


# ------------------------------------------------------------------------------------------------ training
def training_rows(items, unit):
    """items: (kind, windows, measurements, manipulated part). A window counts as manipulated if at least 60% of it is,
    as genuine if none of it is; windows in between teach nothing and are left out. unit: seconds per step for sound,
    1 for video (whose manipulated part is one yes/no per frame)."""
    X, y = [], []
    for kind, W, M, bad in items:
        for (a, b), v in zip(W, M):
            if bad is None:
                share = float(kind.startswith("clone"))
            elif isinstance(bad, tuple):
                share = max(0.0, min(b * unit, bad[1]) - max(a * unit, bad[0])) / ((b - a) * unit)
            else:
                share = bad[a:b].mean()
            if share == 0 or share >= 0.6:
                X.append(v)
                y.append(share > 0)
    return np.array(X), np.array(y, float)

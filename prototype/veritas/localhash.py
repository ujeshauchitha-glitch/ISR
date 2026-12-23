"""Crop- and mirror-proof matching with small binary hashes. Compared with XOR + bit count.

CropIndex  - pictures. The work is done once, when a picture is enrolled: every crop window on a fine grid, and its
             mirror image, gets a 64-bit hash. A query then needs ONE hash and one scan. Shortlisted windows are
             aligned to sub-pixel accuracy and compared tile by tile, in colour. The tile test is what stops a
             genuine photo matching a doctored copy of itself.
AudioIndex - sound. 32 bits per 16 ms step: the sign of band-energy differences over time and frequency
             (Haitsma-Kalker). Survives trimming, volume changes and phone codecs.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from PIL import Image

from .common import _dct_matrix

N = 128                       # pictures are compared at 128 x 128
SIZES = (128, 122, 116, 110, 104, 98, 92, 86, 80)
STEP = 6                      # window grid, pixels
HASH_RADIUS = 14              # of 63 bits: loose, because every shortlisted window is verified on pixels
READY = 64                    # prepared pictures kept (about 9 MB)
SHORTLIST = 32                # windows given the cheap look
LOOK_CORR = 0.55              # unaligned grey correlation needed before the exact alignment
MIN_CORR, MAX_TILE_ERR = 0.93, 0.50
_D8 = _dct_matrix(32)[:8]
_THIRD = np.full(3, 1 / 3, np.float32)


def to_rgb8(img: np.ndarray) -> np.ndarray:
    c = (np.clip(img if img.ndim == 3 else np.repeat(img[..., None], 3, 2), 0, 1) * 255).astype(np.uint8)
    return c if c.shape[:2] == (N, N) else np.asarray(Image.fromarray(c).resize((N, N), Image.BILINEAR))


def _integral(a: np.ndarray) -> np.ndarray:
    """Summed-area table: any box average afterwards costs a few additions."""
    I = np.zeros((a.shape[0] + 1, a.shape[1] + 1) + a.shape[2:])
    np.cumsum(np.cumsum(a, 0, dtype=np.float64), 1, out=I[1:, 1:])
    return I


def _cells(I: np.ndarray, y: float, x: float, s: float, n: int = 32) -> np.ndarray:
    """n x n box averages of the window with corner (y, x) and side s (fractions of a pixel allowed)."""
    def at(J, p):
        p = np.clip(p, 0, N)
        i = np.minimum(p.astype(int), N - 1)
        f = (p - i).reshape((-1,) + (1,) * (J.ndim - 1))
        return J[i] * (1 - f) + J[i + 1] * f
    k = np.arange(n + 1) * (s / n)
    A = np.diff(at(I, y + k), axis=0)
    return np.diff(at(A.swapaxes(0, 1), x + k), axis=0).swapaxes(0, 1) / (s / n) ** 2


def _worst_tile(D: np.ndarray) -> float:
    C = np.pad(D.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    return float(np.abs(C[3:, 3:] - C[:-3, 3:] - C[3:, :-3] + C[:-3, :-3]).max() / 9)


def _hash(c: np.ndarray) -> np.ndarray:
    """[..., 32, 32] cell averages -> 63-bit hashes: which low-frequency terms lie above their median."""
    d = (_D8 @ c @ _D8.T).reshape(*c.shape[:-2], 64)[..., 1:]
    b = d > np.median(d, axis=-1, keepdims=True)
    b = np.concatenate([np.zeros((*b.shape[:-1], 1), bool), b], -1)
    return np.ascontiguousarray(np.packbits(b, axis=-1)).view(np.uint64)[..., 0]


def _windows() -> np.ndarray:
    out = []
    for s in SIZES:
        g = np.unique(np.linspace(0, N - s, int(np.ceil((N - s) / STEP)) + 1))
        out += [(y, x, s) for y in g for x in g]
    return np.array(out, np.float32)


WINDOWS = _windows()


@dataclass
class Match:
    case: int
    corr: float
    tile_err: float
    zoom: float
    mirrored: bool


# every way to change at most 3 of 16 bits
_FLIPS = np.array([sum(1 << b for b in c) for r in range(4) for c in combinations(range(16), r)], np.int64)


class HashTables:
    """All stored hashes within HASH_RADIUS (14) bits of a query, without scanning them all.

    A 64-bit hash is cut into four 16-bit pieces. If at most 14 bits differ in total, at least one piece differs in at
    most 3 bits (4 pieces with 4 or more would make 16), so looking up the 697 near values of each piece cannot miss a
    match. Each table keeps the hashes sorted by its piece, so one lookup reads neighbours in memory. Small sets, and
    hashes added since the tables were built, are simply scanned."""
    BUILD_AT = 100_000

    def __init__(self):
        self._parts: list = []                 # hashes not in the tables yet
        self._tail = np.empty(0, np.uint64)
        self._tables: list = []                # per piece: (sorted hashes, their positions, bucket starts)
        self._built = 0

    def __len__(self):
        return self._built + len(self._tail) + sum(map(len, self._parts))

    def add(self, h: np.ndarray) -> None:
        self._parts.append(h)

    def _build(self):
        H = self._tail
        if self._built:
            all_ = np.empty(self._built, np.uint64)
            all_[self._tables[0][1]] = self._tables[0][0]
            H = np.concatenate([all_, H])
        self._tables = []
        for j in range(4):
            key = ((H >> np.uint64(16 * j)) & np.uint64(0xFFFF)).astype(np.uint16)
            order = np.argsort(key, kind="stable").astype(np.int32)          # radix sort: linear time
            self._tables.append((H[order], order, np.r_[0, np.bincount(key, minlength=65536).cumsum()]))
        self._built, self._tail = len(H), np.empty(0, np.uint64)

    def near(self, q: int) -> tuple[np.ndarray, np.ndarray]:
        """(positions in ascending order, differing bits)"""
        if self._parts:
            self._tail = np.concatenate([self._tail] + self._parts)
            self._parts = []
        if len(self._tail) > max(self.BUILD_AT, self._built // 4):
            self._build()
        q64 = np.uint64(q)
        d = np.bitwise_count(self._tail ^ q64)
        i = np.flatnonzero(d <= HASH_RADIUS)
        pos, dist = [i + self._built], [d[i]]
        for j, (H, order, start) in enumerate(self._tables):
            b = np.sort(((int(q) >> (16 * j)) & 0xFFFF) ^ _FLIPS)
            a, n = start[b], start[b + 1] - start[b]
            a, n = a[n > 0], n[n > 0]
            if not len(n):
                continue
            at = np.repeat(a - np.r_[0, n.cumsum()[:-1]], n) + np.arange(n.sum())
            d = np.bitwise_count(H[at] ^ q64)
            k = d <= HASH_RADIUS
            pos.append(order[at[k]].astype(np.int64))
            dist.append(d[k])
        pos, first = np.unique(np.concatenate(pos), return_index=True)
        return pos, np.concatenate(dist)[first]


_last_query: tuple = (None, None, 0)


def _query(img: np.ndarray) -> tuple[np.ndarray, int]:
    """(32 x 32 colour cell averages, hash) of a picture; remembered, because two databases are asked in a row."""
    global _last_query
    src, Q, code = _last_query
    if src is not img:
        q = to_rgb8(img).astype(np.uint16)
        q = q[::4] + q[1::4] + q[2::4] + q[3::4]                       # whole-number sums: exact and quick
        Q = (q[:, ::4] + q[:, 1::4] + q[:, 2::4] + q[:, 3::4]) / 16.0
        code = int(_hash(Q.mean(2)))
        _last_query = (img, Q, code)
    return Q, code


class CropIndex:
    def __init__(self):
        self.cases: list = []                  # (payload, colour 128 x 128 uint8)
        self.hashes = HashTables()
        self._ready: dict = {}                 # the most recently compared pictures, prepared for comparison

    def __len__(self):
        return len(self.cases)

    def add(self, img: np.ndarray, payload) -> None:
        c8 = to_rgb8(img)
        self.cases.append((payload, c8))
        I = _integral(c8.mean(2))
        C = np.stack([_cells(I, *w) for w in WINDOWS])
        self.hashes.add(np.concatenate([_hash(C), _hash(C[:, :, ::-1])]))

    def search(self, img: np.ndarray) -> Match | None:
        if not self.cases:
            return None
        Q, code = _query(img)
        hit, d = self.hashes.near(code)
        if not len(hit):
            return None
        hit = hit[np.argsort(d, kind="stable")]
        W, best, tried = len(WINDOWS), None, {}
        for h in hit[:200]:
            cid, k = divmod(int(h), 2 * W)
            tag = (cid, k >= W)
            if tried.get(tag, 0) >= 4 or sum(tried.values()) >= SHORTLIST:       # four starting windows per picture
                continue
            tried[tag] = tried.get(tag, 0) + 1
            ready = self._ready.pop(tag, None)                 # prepared once, not once per window and post
            if ready is None:
                src = self.cases[cid][1]
                src = src[:, ::-1] if k >= W else src
                ready = (src, _integral(src @ _THIRD))
                if len(self._ready) >= READY:
                    del self._ready[next(iter(self._ready))]   # the least recently used one
            self._ready[tag] = ready
            m = self._verify(Q, cid, WINDOWS[k % W], k >= W, *ready)
            if m and (best is None or m.corr > best.corr):
                best = m
                if m.corr > 0.97:
                    break
        return best

    def _verify(self, Q, cid, w, mir, src, Ig) -> Match | None:
        y, x, s = (float(v) for v in w)
        if mir:
            x = N - s - x
        z = lambda a: (a - a.mean()) / (a.std() + 1e-6)
        qg = z(Q.mean(2))
        if (z(_cells(Ig, y, x, s)) * qg).mean() < LOOK_CORR:
            return None
        I = _integral(src)
        for _ in range(6):                                     # Gauss-Newton on (y, x, size about the centre)
            c = z(_cells(Ig, y, x, s))
            J = np.stack([z(_cells(Ig, y + 1, x, s)) - c, z(_cells(Ig, y, x + 1, s)) - c,
                          z(_cells(Ig, y - .5, x - .5, s + 1)) - c], -1).reshape(-1, 3)
            step = np.linalg.lstsq(J.T @ J + 1e-3 * np.eye(3), J.T @ (qg - c).ravel(), rcond=None)[0].clip(-4, 4)
            s2 = min(max(s + step[2], 70.0), N + 4.0)
            y, x, s = y + step[0] - (s2 - s) / 2, x + step[1] - (s2 - s) / 2, s2
            if np.abs(step).max() < 0.05:
                break
        k = np.arange(32) * (s / 32)
        vy, vx = (y + k >= -.5) & (y + k + s / 32 <= N + .5), (x + k >= -.5) & (x + k + s / 32 <= N + .5)
        if vy.sum() < 28 or vx.sum() < 28:
            return None
        u, v = z(Q[np.ix_(vy, vx)]), z(_cells(I, y, x, s)[np.ix_(vy, vx)])
        corr = float((u * v).mean())
        # Largest colour shift of any 3 x 3-cell tile. Signed first: re-saving smears colour across an edge, which
        # averages out, while pasted content does not. Channels clipped to black or white carry no information.
        raw = Q[np.ix_(vy, vx)]
        D = np.where((raw > 248) | (raw < 6), 0.0, u - v)
        err = max(_worst_tile(D), 0.7 * _worst_tile(np.abs(D)))
        self.last = (corr, err)
        if corr < MIN_CORR or err > MAX_TILE_ERR:
            return None
        return Match(cid, corr, err, N / s, mir)


# ------------------------------------------------------------------------------------------------ audio
_L, _H = 2048, 256
_EDGES = np.geomspace(300, 3000, 34)
MAX_BER = 0.27                # unrelated sound: about 0.5 of the bits differ
MIN_STEPS = 60                # about one second


def audio_bits(x: np.ndarray, sr: int) -> np.ndarray:
    """One 32-bit word per 16 ms: sign of the band-energy differences across frequency and time."""
    n = 1 + (len(x) - _L) // _H
    if n < 2:
        return np.empty(0, np.uint32)
    fr = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float32), _L)[::_H][:n]
    P = np.abs(np.fft.rfft(fr * np.hanning(_L).astype(np.float32), axis=1)) ** 2
    e = np.round(_EDGES * _L / sr).astype(int)
    C = np.concatenate([np.zeros((n, 1)), np.cumsum(P, 1)], 1)
    E = np.log(np.diff(C[:, e], axis=1) + 1e-9)
    D = np.diff(E, axis=1)
    b = np.diff(D, axis=0) > 0
    return np.ascontiguousarray(np.packbits(b, axis=1)).view(np.uint32).ravel()


class AudioIndex:
    def __init__(self):
        self.cases: list = []                  # (payload, words)
        self._table: dict[int, list] = {}

    def __len__(self):
        return len(self.cases)

    def add(self, x: np.ndarray, sr: int, payload) -> None:
        w = audio_bits(x, sr)
        cid = len(self.cases)
        self.cases.append((payload, w))
        for shift in (0, 16):                          # look up on 16-bit halves: exact halves survive noise
            for i, v in enumerate(((w >> np.uint32(shift)) & np.uint32(0xFFFF)).tolist()):
                self._table.setdefault((shift << 16) | v, []).append((cid, i))

    def search(self, x: np.ndarray, sr: int) -> tuple[int, float] | None:
        """(case, share of differing bits) for the best alignment, or None."""
        if not self.cases:
            return None
        w = audio_bits(x, sr)
        votes: dict = {}
        for shift in (0, 16):
            for i, v in enumerate(((w >> np.uint32(shift)) & np.uint32(0xFFFF)).tolist()):
                for cid, j in self._table.get((shift << 16) | v, ()):
                    k = (cid, j - i)
                    votes[k] = votes.get(k, 0) + 1
        best = None
        for (cid, off), n in sorted(votes.items(), key=lambda t: -t[1])[:12]:
            ref = self.cases[cid][1]
            a, b = max(0, -off), min(len(w), len(ref) - off)
            if b - a < MIN_STEPS:
                continue
            ber = float(np.bitwise_count(w[a:b] ^ ref[a + off:b + off]).mean() / 32)
            if ber <= MAX_BER and (best is None or ber < best[1]):
                best = (cid, ber)
        return best

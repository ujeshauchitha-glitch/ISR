"""Multiplier-free similarity search: binary codes compared with XOR + bit count.

PackedHashes  - 64-bit perceptual hashes in one contiguous array. An exact scan: it returns the same
                matches as comparing the hashes one by one, only faster.
HadamardCodes - compresses a 1024-value thumbnail to a short sign code. The projection is a randomised
                Walsh-Hadamard transform, so encoding needs only sign flips, additions and subtractions.
                For unit-variance thumbnails, P(bit differs) = angle / pi, so a correlation threshold
                maps directly to a Hamming radius. Approximate: re-check the shortlist exactly.
"""
from __future__ import annotations

import math

import numpy as np


class PackedHashes:
    """Packed mirror of an append-only list of tuples whose first element is a 64-bit integer hash."""

    def __init__(self):
        self._buf = np.empty(64, np.uint64)
        self._n = 0

    def _sync(self, entries: list):
        n = len(entries)
        if n < self._n:                       # the list was cut or replaced: start again
            self._n = 0
        if n > len(self._buf):
            grown = np.empty(max(n, 2 * len(self._buf)), np.uint64)
            grown[:self._n] = self._buf[:self._n]
            self._buf = grown
        for i in range(self._n, n):
            self._buf[i] = entries[i][0]
        self._n = n

    def within(self, entries: list, h: int, radius: int) -> list[tuple[int, int]]:
        """(distance, position) of every entry within `radius` bits, nearest first, ties in list order."""
        self._sync(entries)
        d = np.bitwise_count(self._buf[:self._n] ^ np.uint64(h))
        pos = np.flatnonzero(d <= radius)
        return sorted((int(d[i]), int(i)) for i in pos)


def fwht(x: np.ndarray) -> np.ndarray:
    """Walsh-Hadamard transform over the last axis (length a power of two): additions and subtractions only."""
    x = np.array(x, np.float32)
    n = x.shape[-1]
    h = 1
    while h < n:
        y = x.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :].copy(), y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        h *= 2
    return x


class HadamardCodes:
    def __init__(self, dim: int = 1024, bits: int = 256, seed: int = 2026):
        if dim & (dim - 1) or bits % 64 or bits > dim:
            raise ValueError("dim must be a power of two, and bits a multiple of 64 no larger than dim")
        rng = np.random.default_rng(seed)
        self.dim, self.bits = dim, bits
        self.flip = rng.random((2, dim)) < 0.5
        self.pick = np.sort(rng.choice(dim, bits, replace=False))

    def encode(self, X: np.ndarray) -> np.ndarray:
        """(n, dim) vectors -> (n, bits / 64) uint64 codes. Two flip-and-transform rounds mix the values well."""
        Y = np.asarray(X, np.float32).reshape(-1, self.dim)
        for s in self.flip:
            Y = fwht(np.where(s, -Y, Y))
        return np.ascontiguousarray(np.packbits(Y[:, self.pick] > 0, axis=1)).view(np.uint64)

    def radius(self, corr: float, sigmas: float = 4.0) -> int:
        """Hamming radius that keeps vectors with at least this correlation (binomial mean + `sigmas` sd)."""
        p = math.acos(corr) / math.pi
        return int(math.ceil(self.bits * p + sigmas * math.sqrt(self.bits * p * (1 - p))))

    @staticmethod
    def distances(codes: np.ndarray, q: np.ndarray) -> np.ndarray:
        d = np.bitwise_count(codes[:, 0] ^ q[0]).astype(np.uint16)
        for w in range(1, codes.shape[1]):
            d += np.bitwise_count(codes[:, w] ^ q[w])
        return d

    def shortlist(self, codes: np.ndarray, q: np.ndarray, radius: int) -> np.ndarray:
        return np.flatnonzero(self.distances(codes, q) <= radius)

"""Shared signal-processing helpers (numpy + Pillow only)."""
from __future__ import annotations

import functools
import io
import hashlib
import hmac
import json
import re
import unicodedata

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- images

def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    """Compress a float [0,1] grayscale/RGB image as JPEG and decode it again."""
    buf = io.BytesIO()
    Image.fromarray(to_uint8(img)).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf), dtype=np.float32) / 255.0


def jpeg_roundtrip_u8(img: np.ndarray, quality: int) -> np.ndarray:
    """jpeg_roundtrip for 8-bit pictures: same bytes, without the detour through floats."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf))


def gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 3 and img.dtype.kind == "f":      # same sum as mean(axis=2), 5 x faster
        return (img[..., 0] + img[..., 1] + img[..., 2]) / img.dtype.type(3)
    return img.mean(axis=2) if img.ndim == 3 else img


def box_blur(x: np.ndarray, k: int = 3) -> np.ndarray:
    """k x k mean over the last two axes (earlier axes: a stack of pictures)."""
    pad = k // 2
    h, w = x.shape[-2:]
    if min(h, w) > pad:                       # reflect padding by index: same values as np.pad, less overhead
        iy = np.r_[pad:0:-1, 0:h, h - 2:h - 2 - pad:-1]
        ix = np.r_[pad:0:-1, 0:w, w - 2:w - 2 - pad:-1]
        xp = x.take(iy, axis=-2).take(ix, axis=-1)
    else:
        xp = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(pad, pad)] * 2, mode="reflect")
    rows = xp[..., :h, :].copy()              # a box is a column sum of row sums: 2(k - 1) additions, not k * k
    for d in range(1, k):
        rows += xp[..., d:d + h, :]
    out = rows[..., :w].copy()
    for d in range(1, k):
        out += rows[..., d:d + w]
    return out / (k * k)


def noise_residual(img: np.ndarray) -> np.ndarray:
    """High-pass residual: image minus a local mean (a cheap denoiser)."""
    g = gray(img).astype(np.float64)
    return g - box_blur(g, 3)


def gaussian_filter(x: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur via FFT (periodic boundary; fine for synthesis)."""
    h, w = x.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    g = np.exp(-2 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(x) * g))


@functools.lru_cache(maxsize=8)
def _radial_bins(h: int, w: int, nbins: int):
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    bins = np.clip((r * nbins).astype(int), 0, nbins - 1).ravel()
    return bins, np.maximum(np.bincount(bins, None, nbins), 1)


def radial_spectrum(x: np.ndarray, nbins: int = 32) -> np.ndarray:
    """Azimuthally averaged log power spectrum."""
    h, w = x.shape
    if h % 2 or w % 2:
        f = np.fft.fftshift(np.abs(np.fft.fft2(x - x.mean())) ** 2)
        bins, count = _radial_bins(h, w, nbins)
        return np.log10(np.bincount(bins, f.ravel(), nbins) / count + 1e-12)
    bins, twice, count = _half_bins(h, w, nbins)              # real input: half the spectrum holds all of it
    F = np.fft.rfft2(x - x.mean())
    return np.log10(np.bincount(bins, ((F.real ** 2 + F.imag ** 2) * twice).ravel(), nbins) / count + 1e-12)


@functools.lru_cache(maxsize=8)
def _half_bins(h: int, w: int, nbins: int):
    bins, count = _radial_bins(h, w, nbins)
    twice = np.full(w // 2 + 1, 2.0)                          # every column but the first and last has a mirror image
    twice[[0, -1]] = 1.0
    return np.fft.ifftshift(bins.reshape(h, w))[:, :w // 2 + 1].ravel(), twice, count


def abs_fft2(x: np.ndarray) -> np.ndarray:
    """|fft2(x)| of a real picture, from half the transform."""
    h, w = x.shape
    F = np.fft.rfft2(x)
    H = np.sqrt(F.real ** 2 + F.imag ** 2)
    out = np.empty((h, w))
    m = w // 2 + 1
    out[:, :m] = H
    out[0, m:] = H[0, w - m:0:-1]
    out[1:, m:] = H[:0:-1, w - m:0:-1]
    return out


def neighbour_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of two equally shaped pictures."""
    a, b = x - x.mean(), y - y.mean()
    e = np.einsum
    with np.errstate(invalid="ignore", divide="ignore"):      # a constant picture has no correlation: NaN, as before
        return float(e("ij,ij", a, b) / np.sqrt(e("ij,ij", a, a) * e("ij,ij", b, b)))


_planes: dict = {}


def _plane(K: np.ndarray) -> np.ndarray:
    """First channel of a registered fingerprint, stored without gaps (fingerprints are fixed once enrolled)."""
    hit = _planes.get(id(K))
    if hit is None or hit[0] is not K:
        if len(_planes) > 256:
            _planes.clear()
        hit = _planes[id(K)] = (K, np.ascontiguousarray(K[..., 0]))
    return hit[1]


# ---------------------------------------------------------------- perceptual hash

def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] /= np.sqrt(2)
    return m * np.sqrt(2 / n)


_D32 = _dct_matrix(32)


def phash(img: np.ndarray) -> int:
    """64-bit DCT perceptual hash (robust to recompression, mild crops, recolouring)."""
    g = Image.fromarray(to_uint8(gray(img))).resize((32, 32), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float64)
    d = _D32 @ a @ _D32.T
    low = d[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------- text (with anti-evasion normalisation)

ZERO_WIDTH = "​‌‍⁠﻿­"
_ZW = dict.fromkeys(map(ord, ZERO_WIDTH), None)
HOMOGLYPHS = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
              "ѕ": "s", "ԁ": "d", "ɡ": "g", "ⅼ": "l", "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M",
              "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "ο": "o", "α": "a", "ν": "v"}
_HOMO = str.maketrans(HOMOGLYPHS)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_LEET_WORD = re.compile(r"[a-z][0-9@$]+[a-z]", re.I)


def normalize_text(text: str) -> str:
    """Undo common filter-evasion tricks: Unicode compatibility forms, zero-width characters,
    look-alike letters from other scripts and in-word leetspeak ('fl00d' -> 'flood')."""
    s = unicodedata.normalize("NFKC", text).translate(_ZW).translate(_HOMO)
    return " ".join(w.translate(_LEET) if _LEET_WORD.search(w) else w for w in s.split())


def obfuscation_count(text: str) -> int:
    """How many evasion tricks the raw text contains (evasion itself is evidence of intent)."""
    zw = sum(text.count(c) for c in ZERO_WIDTH)
    homo = sum(c in HOMOGLYPHS for c in text)
    leet = len(_LEET_WORD.findall(text))
    return zw + homo + leet


def _clean_tokens(text: str) -> list:
    t = normalize_text(text)
    return [w for w in "".join(c.lower() if c.isalnum() else " " for c in t).split() if w]


def shingles(text: str, k: int = 3) -> set:
    toks = _clean_tokens(text)
    return {" ".join(toks[i:i + k]) for i in range(max(len(toks) - k + 1, 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(len(a | b), 1)


def tokens(text: str) -> set:
    return {t for t in _clean_tokens(text) if len(t) > 2}


# ---------------------------------------------------------------- keyed invisible watermarks

def _key_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


WM_TILE = 32


def wm_image_tile(key: str) -> np.ndarray:
    """Zero-mean, unit-variance +-1 pattern on a 32x32 tile, tiled over the image (about +-2.5 grey levels)."""
    rng = np.random.default_rng(_key_seed(key))
    p = rng.choice([-1.0, 1.0], (WM_TILE, WM_TILE))
    return (p - p.mean()) / (p.std() + 1e-9)


@functools.lru_cache(maxsize=64)
def _wm_tile_conj(key: str) -> np.ndarray:
    return np.conj(np.fft.fft2(wm_image_tile(key)))


def wm_image_zs(img: np.ndarray, keys) -> list[float]:
    """Detection strength of each keyed image watermark. Folds the noise residual onto one tile (so any
    crop offset is handled) and runs a phase-only correlation; z ~ 0-4.5 by chance, >= 7 is a match.
    The residual and its transform do not depend on the key, so they are computed once per image."""
    g = gray(img).astype(np.float64)
    r = g - box_blur(g, 3)
    k = (r.shape[0] // WM_TILE) * WM_TILE
    if k == 0:
        return [0.0 for _ in keys]
    F = np.fft.fft2(r[:k, :k].reshape(k // WM_TILE, WM_TILE, k // WM_TILE, WM_TILE).mean((0, 2)))
    out = []
    for key in keys:
        X = F * _wm_tile_conj(key)
        cc = np.real(np.fft.ifft2(X / (np.abs(X) + 1e-12)))
        out.append(float((cc.max() - cc.mean()) / (cc.std() + 1e-12)))
    return out


def wm_image_rescaled_zs(img: np.ndarray, keys, sizes) -> list[tuple]:
    """The same test for a picture that was cropped and scaled back up: that stretches the 32-pixel pattern, so each
    plausible original size is tried. Returns (strongest z, size) per key; more tries, but chance stays below ~6."""
    grey = Image.fromarray(gray(img).astype(np.float32), "F")
    tiles = []
    for s in sizes:
        g = np.asarray(grey.resize((s, s), Image.BICUBIC), np.float64)
        r = g - box_blur(g, 3)
        i = np.arange(s) % WM_TILE
        cell = (i[:, None] * WM_TILE + i[None]).ravel()
        n = np.bincount(cell, minlength=WM_TILE ** 2)
        tiles.append((np.bincount(cell, r.ravel(), WM_TILE ** 2) / n).reshape(WM_TILE, WM_TILE))
    F = np.fft.fft2(np.stack(tiles))
    out = []
    for key in keys:
        X = F * _wm_tile_conj(key)
        cc = np.real(np.fft.ifft2(X / (np.abs(X) + 1e-12)))
        z = (cc.max((1, 2)) - cc.mean((1, 2))) / (cc.std((1, 2)) + 1e-12)
        out.append((float(z.max()), int(sizes[int(z.argmax())])))
    return out


def wm_image_z(img: np.ndarray, key: str) -> float:
    return wm_image_zs(img, [key])[0]


@functools.lru_cache(maxsize=64)
def _wm_audio_conj(key: str, period: int, sr: int) -> np.ndarray:
    return np.conj(np.fft.rfft(wm_audio_key(key, period, sr)))


def wm_audio_z(wave: np.ndarray, key: str, sr: int) -> float:
    """Detection strength of a keyed audio watermark (period 0.5 s, 1.5-3.5 kHz). Survives trimming,
    time shifts and phone codecs; z ~ 0-4.5 by chance, >= 7 is a match."""
    P = sr // 2
    n = (len(wave) // P) * P
    if n == 0:
        return 0.0
    F = wave[:n].astype(np.float64).reshape(-1, P).sum(0)
    f = np.fft.rfftfreq(P, 1 / sr)
    X = np.fft.rfft(F) * _wm_audio_conj(key, P, sr) * ((f > 1500) & (f < 3500))
    cc = np.fft.irfft(X / (np.abs(X) + 1e-12), P)
    return float((cc.max() - cc.mean()) / (cc.std() + 1e-12))


def prnu_zs(img: np.ndarray, Ks) -> list[float]:
    """Camera-of-origin test: correlation of the image's noise residual with each expected PRNU fingerprint
    term I*K, as a z-score (about N(0,1) for a different camera). The residual is computed once per size."""
    g0 = gray(img).astype(np.float64)
    parts, out = {}, []
    for K in Ks:
        n = min(g0.shape[0], K.shape[0])
        if n not in parts:
            g = g0[:n, :n]
            W = g - box_blur(g, 3)
            a = W - W.mean()
            parts[n] = (g, a, np.vdot(a, a))
        g, a, aa = parts[n]
        S = g * _plane(K)[:n, :n]
        S = S - box_blur(S, 3)
        b = S - S.mean()
        out.append(float(np.vdot(a, b) / np.sqrt(aa * np.vdot(b, b) + 1e-18) * np.sqrt(a.size)))
    return out


def prnu_z(img: np.ndarray, K: np.ndarray) -> float:
    return prnu_zs(img, [K])[0]


def wm_audio_key(key: str, period: int, sr: int) -> np.ndarray:
    """Periodic spread-spectrum sequence limited to 1.5-3.5 kHz, unit RMS."""
    rng = np.random.default_rng(_key_seed(key))
    x = rng.normal(size=period)
    f = np.fft.rfftfreq(period, 1 / sr)
    x = np.fft.irfft(np.fft.rfft(x) * ((f > 1500) & (f < 3500)), period)
    return x / (np.sqrt((x ** 2).mean()) + 1e-12)


# ---------------------------------------------------------------- provenance (C2PA-like)

def sign_manifest(manifest: dict, key: bytes) -> str:
    body = json.dumps(manifest, sort_keys=True).encode()
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def verify_manifest(manifest: dict, key: bytes, signature: str) -> bool:
    """Constant-time signature check (no timing side channel)."""
    return hmac.compare_digest(sign_manifest(manifest, key), str(signature or ""))


def hmac_hex(key: bytes, data: bytes) -> str:
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def content_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(to_uint8(arr).tobytes()).hexdigest()[:32]

"""The agent's tool belt. Every tool returns MEASURED facts (numbers, frame indices,
timestamps, regions, hash distances, signature checks) - never a verdict.

Evidence types (used for the independent-agreement rule):
  provenance  - C2PA manifest + EXIF/metadata checks + newsroom camera fingerprint (PRNU)
  watermark   - keyed invisible watermarks published by AI-generator vendors
  similarity  - reverse-image / known-fake / archive / debunked-claim lookups
  artifact    - pixel, voice and video forensics
  context     - account, propagation (coordination) and claim-vs-fact checks
"""
from __future__ import annotations

import heapq
import math
import functools
import time
from dataclasses import dataclass, field

import numpy as np

import re

from .common import (abs_fft2, neighbour_corr, box_blur, gray, hamming, jaccard, noise_residual, phash, radial_spectrum,
                     shingles, verify_manifest, content_digest, tokens, normalize_text, obfuscation_count,
                     wm_image_rescaled_zs, wm_image_zs, wm_audio_z, prnu_zs)
from .imagemodel import features as picture_features
from .message import read as read_message, without_chatbot
from .sections import ranges, video_signals, video_windows, voice_windows
from .feedsim import (thumb, IPTC_AI, VISIBLE_MARKS, AUDIO_WM_KEYS, CAMERA_REGISTRY, DEBUNKED, FPS, IMAGE_WM_KEYS, SR, TRUSTED_ISSUERS,
                      VERIFIED_FACTS)

WM_RESCALED_Z = 6.5      # 63 tries per picture instead of 3; the highest of 480 unmarked pictures was 5.4
WM_SIZES = range(100, 121)
WM_MATCH_Z = 8.0         # chance level stays below ~5 (phase-only correlation over all tile offsets)
PRNU_MATCH_Z = 4.5       # chance level ~N(0,1) per enrolled camera


@dataclass
class Fact:
    """One checkable finding with a locator (where to look)."""
    text: str
    locator: str = ""
    suspicious: bool = True
    etype: str = "artifact"


@dataclass
class ToolResult:
    tool: str
    etype: str
    features: dict = field(default_factory=dict)
    facts: list = field(default_factory=list)
    ms: float = 0.0
    note: str = ""
    signals: dict = field(default_factory=dict)      # per-frame measurements, for the section-by-section check
    message: object = None                           # what the post says (message.py), from the context check


class NothingToMeasure(ValueError):
    """Blank picture, silent recording: no evidence either way."""


def silent(wave) -> bool:
    return wave is None or len(wave) < 8000 or float(np.std(wave)) < 1e-5


def _timed(fn):
    def wrap(*a, **k):
        t0 = time.perf_counter()
        r = fn(*a, **k)
        r.ms = (time.perf_counter() - t0) * 1000
        return r
    wrap.__name__ = fn.__name__
    return wrap


# ============================================================================ provenance
_GEN_SW = re.compile("|".join([*IMAGE_WM_KEYS, *AUDIO_WM_KEYS, "NovaDiffuse", r"diffusion", r"\bTTS\b",
                                r"generat", r"clone"]), re.I)


_MARKS_Z = {v: (t - t.mean()) / (t.std() + 1e-9) for v, t in VISIBLE_MARKS.items()}
_MARKS_M = np.stack([tz.ravel() for tz in _MARKS_Z.values()], 1)      # 64 pixels x vendors


def visible_mark(img: np.ndarray) -> tuple[float, str | None]:
    """Search the four corners for a registered vendor logo (normalised cross-correlation).
    One matrix product scores all 81 offsets x 4 corners x vendors; the winner is then scored exactly."""
    h, w = img.shape[:2]
    regs = [gray(img[y0:y0 + 16, x0:x0 + 16]) for y0, x0 in ((0, 0), (0, w - 16), (h - 16, 0), (h - 16, w - 16))]
    P = np.stack([np.lib.stride_tricks.sliding_window_view(q, (8, 8)) for q in regs]).reshape(4, 81, 64).astype(np.float64)
    P -= P.mean(2, keepdims=True)
    P /= np.sqrt((P * P).mean(2, keepdims=True)) + 1e-9
    S = (P @ _MARKS_M / 64).transpose(0, 2, 1)                        # corner, vendor, offset
    best, who = 0.0, None
    names = list(_MARKS_Z)
    for ci, vi, o in np.argwhere(S >= S.max() - 1e-4):                # exact score, original scan order
        dy, dx = divmod(int(o), 9)
        p = regs[ci][dy:dy + 8, dx:dx + 8]
        c = float(((p - p.mean()) / (p.std() + 1e-9) * _MARKS_Z[names[vi]]).mean())
        if c > best:
            best, who = c, names[vi]
    return best, who


def _median_u8(frames_u8: np.ndarray) -> np.ndarray:
    """Per-pixel median in [0, 1], selected on the 8-bit values with a radix sort (same result as on floats)."""
    T = len(frames_u8)
    s = np.sort(np.ascontiguousarray(frames_u8.reshape(T, -1).T), axis=1, kind="stable")
    mid = s[:, (T - 1) // 2:T // 2 + 1].T.reshape(-1, *frames_u8.shape[1:])
    return np.mean(mid.astype(np.float32) / 255, axis=0)


def _corners(frames_u8: np.ndarray) -> np.ndarray:
    """The four 16 x 16 corners as one small clip: all the logo search needs."""
    a = np.concatenate([frames_u8[:, :16], frames_u8[:, -16:]], 1)
    return np.concatenate([a[:, :, :16], a[:, :, -16:]], 2)


_last_phash: tuple = (None, 0)


def _phash(img: np.ndarray) -> int:
    """phash, remembered for the latest picture (three tools ask for it)."""
    global _last_phash
    src, h = _last_phash
    if src is not img:
        h = phash(img)
        _last_phash = (img, h)
    return h


SYNTH_FACT = 1.5
VIS_MATCH = 0.85


@_timed
def provenance_check(item) -> ToolResult:
    r = ToolResult("provenance_check", "provenance")
    f = r.features
    m = item.c2pa
    f.update(c2pa_present=0.0, c2pa_valid=0.0, c2pa_ai_declared=0.0, c2pa_mismatch=0.0)
    media = item.image if item.image is not None else None
    if m is not None:
        f["c2pa_present"] = 1.0
        key = TRUSTED_ISSUERS.get(m.get("issuer"))
        body = {k: v for k, v in m.items() if k != "signature"}
        sig_ok = key is not None and verify_manifest(body, key, m.get("signature"))
        digest_ok = media is not None and content_digest(media) == m.get("content_digest")
        if sig_ok and digest_ok:
            f["c2pa_valid"] = 1.0
            ai = bool(m["assertions"].get("ai_generated"))
            f["c2pa_ai_declared"] = float(ai)
            r.facts.append(Fact(
                f"Content Credentials verified: signed by trusted issuer '{m['issuer']}' and the pixels match the "
                f"signed fingerprint. The manifest {'DECLARES this image as AI-generated' if ai else 'records a camera capture'}.",
                "C2PA manifest", suspicious=ai, etype="provenance"))
        elif sig_ok and not digest_ok:
            f["c2pa_mismatch"] = 1.0
            r.facts.append(Fact(
                f"A genuine Content Credentials manifest from '{m['issuer']}' is attached, but the image no longer matches "
                f"its signed fingerprint: the pixels were changed after capture.", "C2PA manifest", etype="provenance"))
        else:
            f["c2pa_mismatch"] = 1.0
            r.facts.append(Fact("Attached provenance manifest has an invalid signature or untrusted issuer.",
                                "C2PA manifest", etype="provenance"))
    ex = item.meta or {}
    f["exif_present"] = float(bool(ex))
    f["exif_camera"] = float("Make" in ex)
    sw = str(ex.get("Software", ""))
    f["exif_gen_software"] = float(bool(_GEN_SW.search(sw)))
    if f["exif_gen_software"]:
        r.facts.append(Fact(f"File metadata names a generation tool: Software = '{sw}'.",
                            "EXIF/XMP Software", etype="provenance"))
    f["iptc_ai"] = float(ex.get("DigitalSourceType") == IPTC_AI)
    if f["iptc_ai"]:
        r.facts.append(Fact("File metadata carries the IPTC label 'trainedAlgorithmicMedia': the creating tool itself "
                            "declared this media as AI-generated.", "IPTC DigitalSourceType", etype="provenance"))
    date = str(ex.get("DateTimeOriginal", ""))
    f["exif_date_old"] = float(bool(date) and date[:4] < "2026")
    if f["exif_date_old"]:
        r.facts.append(Fact(f"Camera metadata says the photo was taken on {date}, years before the event the post "
                            f"describes as happening now.", "EXIF DateTimeOriginal", etype="provenance"))
    return r


# ============================================================================ watermark
@_timed
def watermark_check(item) -> ToolResult:
    """Keyed watermark detection for every published vendor key. A match is near-proof that a given
    generator made the media; NO match proves nothing (many generators do not watermark)."""
    r = ToolResult("watermark_check", "watermark")
    f = r.features
    f.update(img_z=0.0, audio_z=0.0, detected=0.0)
    hits = []
    if item.image is not None:
        zs = dict(zip(IMAGE_WM_KEYS, wm_image_zs(item.image, IMAGE_WM_KEYS.values())))
        v, z = max(zs.items(), key=lambda t: t[1])
        f["img_z"] = z
        if z >= WM_MATCH_Z:
            hits.append(("image", v, z))
    if item.audio is not None:
        zs = {v: wm_audio_z(item.audio, k, SR) for v, k in AUDIO_WM_KEYS.items()}
        v, z = max(zs.items(), key=lambda t: t[1])
        f["audio_z"] = z
        if z >= WM_MATCH_Z:
            hits.append(("audio track" if item.media_kind == "video" else "voice note", v, z))
    f["detected"] = float(bool(hits))
    # visible corner logo (the most obvious disclosure, often cropped out by spreaders)
    still = item.image if item.image is not None else (
        _median_u8(_corners(item.frames)) if item.frames is not None else None)
    f["vis_ncc"], f["vis_mark"] = 0.0, 0.0
    if still is not None:
        c, vendor = visible_mark(still)
        f["vis_ncc"] = c
        if c >= VIS_MATCH:
            f["vis_mark"] = 1.0
            r.facts.append(Fact(f"The visible logo of the AI generator '{vendor}' is in a corner of the "
                                f"{'image' if item.image is not None else 'video'} (match {c:.2f}; unrelated corners stay "
                                f"below 0.7). Logos can be pasted on, so this alone is not proof.",
                                "image corner" if item.image is not None else "video corner, every frame",
                                etype="watermark"))
    for what, v, z in hits:
        r.facts.append(Fact(f"An invisible watermark registered to the AI generator '{v}' was found in the {what} "
                            f"(detection strength z = {z:.1f}; unrelated media stay below about 5). This media was made "
                            f"by that generator.", f"{what}, published {v} detector key", etype="watermark"))
    r.note = (", ".join(f"{v} z={z:.1f}" for _, v, z in hits) or "no registered watermark") + \
        (" + visible logo" if f["vis_mark"] else "")
    return r


@_timed
def watermark_rescaled(item, found: float = 0.0) -> ToolResult:
    """Looks for watermarks that a crop-and-rescale has stretched out of step. Only run on pictures that look
    suspicious, because it is slower. found: strength of the direct match."""
    r = ToolResult("watermark_rescaled", "watermark")
    zs = dict(zip(IMAGE_WM_KEYS, wm_image_rescaled_zs(item.image, IMAGE_WM_KEYS.values(), WM_SIZES)))
    v, (z, size) = max(zs.items(), key=lambda t: t[1][0])
    r.note = f"strongest z={z:.1f} at {size} px"
    if z >= WM_RESCALED_Z:
        r.features.update(img_z=max(z, found), detected=1.0)
        r.facts.append(Fact(f"An invisible watermark registered to the AI generator '{v}' was found after undoing a crop and "
                            f"rescale (original about {size} px wide; detection strength z = {z:.1f}; unrelated media stay "
                            f"below about 5.5). This media was made by that generator.",
                            f"image, published {v} detector key", etype="watermark"))
    return r


# ============================================================================ camera fingerprint
_CREDIT = re.compile(r"(?:via|photo|credit|source)\s*:?\s*@?([a-z_]+)", re.I)


@_timed
def camera_fingerprint(item) -> ToolResult:
    """Newsroom camera-of-origin check: the sensor's PRNU fingerprint is enrolled by verified outlets.
    Confirms genuine newsroom photos and exposes images falsely credited to a newsroom."""
    r = ToolResult("camera_fingerprint", "provenance")
    f = r.features
    zs = dict(zip(CAMERA_REGISTRY, prnu_zs(item.image, CAMERA_REGISTRY.values())))
    best_h, best_z = max(zs.items(), key=lambda t: t[1])
    f["match_z"] = best_z
    f["matched"] = float(best_z >= PRNU_MATCH_Z)
    handles = [h.lower() for h in re.findall(r"@([a-z_]+)", normalize_text(item.text or ""), re.I)]
    claimed = next((h for h in handles if h in CAMERA_REGISTRY), None) if _CREDIT.search(item.text or "") else None
    if item.account.handle in CAMERA_REGISTRY and not claimed:
        claimed = item.account.handle
    f["claims_outlet"] = float(claimed is not None)
    f["claim_mismatch"] = float(claimed is not None and zs[claimed] < 2.5)
    if f["matched"]:
        r.facts.append(Fact(f"The sensor-noise fingerprint matches the registered camera of @{best_h} "
                            f"(z = {best_z:.1f}; other cameras score about 0 to 2): the photo was taken on that "
                            f"newsroom's camera.", f"PRNU registry, @{best_h}", suspicious=False, etype="provenance"))
    if f["claim_mismatch"]:
        r.facts.append(Fact(f"The post credits @{claimed}, but the photo does not carry the sensor fingerprint of "
                            f"@{claimed}'s registered camera (z = {zs[claimed]:.1f}; their photos score above 4.5). "
                            f"The credit is likely false.", f"PRNU registry, @{claimed}", etype="provenance"))
    r.note = f"best camera @{best_h} z={best_z:.1f}" + (f", credited @{claimed}" if claimed else "")
    return r


# ============================================================================ similarity
def _how(m) -> str:
    return "mirrored" + (" and cropped" if m.zoom > 1.04 else "") if m.mirrored else "cropped or re-saved"


_DEBUNKED_SH = [(d, shingles(d["text"], 2)) for d in DEBUNKED]


@_timed
def similarity_lookup(item, index) -> ToolResult:
    r = ToolResult("similarity_lookup", "similarity")
    f = r.features
    f.update(known_fake_match=0.0, archive_match=0.0, debunked_sim=0.0)
    if item.image is not None:
        h = _phash(item.image)
        r.note = f"phash={h:016x}"
        # Two-stage match: the perceptual hash shortlists, then the pixels must agree (thumbnail correlation), so a
        # chance hash collision with an unrelated photo can never trigger the hard "known fake" rule.
        qt = thumb(item.image)
        known = index.known_fake_hashes
        cands = [(d, known[i][1], known[i][2], float((qt * known[i][3]).mean()))
                 for d, i in index.known_fake_scan.within(known, h, 16)]
        best = next((c for c in cands if c[0] <= 12 and c[3] >= 0.9), (64, "", "", 0.0))
        f["known_fake_corr"] = max([c[3] for c in cands], default=0.0)
        m = index.known_fake_crops.search(item.image)
        if m and best[0] <= 12:
            f["known_fake_match"] = 1.0
            r.facts.append(Fact(f"Reverse-image search: near-identical to previously verified fake {best[1]} "
                                f"({best[2]}); perceptual-hash distance {best[0]}/64 bits, i.e. the same picture "
                                f"re-cropped / recompressed (pixel correlation {best[3]:.2f}).", f"case {best[1]}",
                                etype="similarity"))
        elif m:
            cid, note = index.known_fake_crops.cases[m.case][0]
            f["known_fake_match"] = 1.0
            r.facts.append(Fact(f"Reverse-image search: this is a {_how(m)} copy of previously verified fake {cid} "
                                f"({note}). After alignment the pixels agree (correlation {m.corr:.2f}) and no part "
                                f"of the picture differs.", f"case {cid}", etype="similarity"))
        elif best[0] <= 12:
            f["known_fake_near"] = 1.0
            r.facts.append(Fact(f"This picture resembles previously verified fake {best[1]} ({best[2]}), but part of it "
                                f"differs. It may be another edit, or the genuine original.", f"case {best[1]}",
                                etype="similarity"))
        arch = min(((d, *index.archive_hashes[i][1:]) for d, i in index.archive_scan.within(index.archive_hashes, h, 12)),
                   default=(64, "", ""))
        if arch[0] <= 12:
            f["archive_match"] = 1.0
            r.facts.append(Fact(f"Reverse-image search: this photo already appeared on {arch[1]} captioned "
                                f"'{arch[2]}' (hash distance {arch[0]}/64). It is an old image re-used for a new claim.",
                                f"archive {arch[1]}", etype="similarity"))
        elif m := index.archive_crops.search(item.image):
            day, cap = index.archive_crops.cases[m.case][0]
            f["archive_match"] = 1.0
            r.facts.append(Fact(f"Reverse-image search: this is a {_how(m)} copy of a photo that already appeared on "
                                f"{day} captioned '{cap}' (pixel correlation {m.corr:.2f}). It is an old image re-used "
                                f"for a new claim.", f"archive {day}", etype="similarity"))
    if item.audio is not None:
        if hit := index.known_audio.search(item.audio, SR):
            cid, note = index.known_audio.cases[hit[0]][0]
            f["known_fake_match"] = 1.0
            r.facts.append(Fact(f"Audio fingerprint: the {'sound track' if item.frames is not None else 'recording'} is "
                                f"a copy of previously verified fake {cid} ({note}); {1 - hit[1]:.0%} of the fingerprint "
                                f"bits agree (unrelated sound: about 50%).", f"case {cid}", etype="similarity"))
        if item.frames is not None and (hit := index.known_video_audio.search(item.audio, SR)):
            m = index.known_video_frames.search(_median_u8(item.frames))
            if m and m.case == hit[0]:
                cid, note = index.known_video_frames.cases[m.case][0]
                f["known_video_match"] = 1.0
                r.facts.append(Fact(f"Sound and picture both match previously verified fake clip {cid} ({note}). The "
                                    f"genuine original of that clip would match too, so this alone is not proof.",
                                    f"case {cid}", etype="similarity"))
    if item.text:
        sh = shingles(item.text, 2)
        best = max(((jaccard(sh, ds), d) for d, ds in _DEBUNKED_SH), key=lambda x: x[0])
        f["debunked_sim"] = best[0]
        if best[0] >= 0.25:
            r.facts.append(Fact(f"Text closely matches a claim already debunked by fact-checkers ({best[1]['id']}: "
                                f"\"{best[1]['text']}\"); overlap {best[0]:.0%}.", f"fact-check {best[1]['id']}",
                                etype="similarity"))
    return r


# ============================================================================ image forensics
def _peak_ratio(F: np.ndarray, pts, base: float) -> float:
    n = F.shape[0]
    vals = []
    for (y, x) in pts:
        ys = [(y + d) % n for d in (-1, 0, 1)]
        xs = [(x + d) % n for d in (-1, 0, 1)]
        vals.append(F[np.ix_(ys, xs)].max())
    return float(np.log10(max(vals) / base + 1e-9))


@functools.lru_cache(maxsize=8)
def _high_freq(h: int, w: int) -> np.ndarray:
    yy, xx = np.indices((h, w))
    return np.hypot(np.minimum(yy, h - yy), np.minimum(xx, h - xx)) > h / 8


@_timed
def image_forensics(img: np.ndarray, model=None) -> ToolResult:
    r = ToolResult("image_forensics", "artifact")
    f = r.features
    n = img.shape[0]
    res = noise_residual(img)
    if res.std() < 1e-4:
        raise NothingToMeasure("blank picture")
    F = abs_fft2(res)
    base = np.median(F[_high_freq(*F.shape)])
    f["diag_peak"] = _peak_ratio(F, [(n // 2, n // 2), (n // 4, n // 4), (n // 4, 3 * n // 4)], base)
    f["axis_peak"] = _peak_ratio(F, [(0, n // 2), (n // 2, 0), (0, n // 4), (n // 4, 0)], base)
    g = gray(img)
    spec = radial_spectrum(g, 32)
    lf = np.log10(np.arange(4, 30) / 32)
    f["spec_slope"] = float(np.polyfit(lf, spec[4:30], 1)[0])
    f["hf_drop"] = float(spec[26:31].mean() - spec[12:18].mean())
    f["res_autocorr"] = 0.5 * (neighbour_corr(res[:, :-1], res[:, 1:]) + neighbour_corr(res[:-1], res[1:]))
    # noise-vs-brightness physics and block-wise noise consistency
    B = 8
    nb = n // B
    m = g[:nb * B, :nb * B].reshape(nb, B, nb, B).mean((1, 3))
    s = res[:nb * B, :nb * B].reshape(nb, B, nb, B).std((1, 3))
    tex = np.abs(g - box_blur(g, 5))[:nb * B, :nb * B].reshape(nb, B, nb, B).mean((1, 3))
    flat = tex <= np.quantile(tex, 0.5)
    f["noise_level"] = float(np.log10(np.median(s[flat]) + 1e-5))
    f["noise_brightness_corr"] = float(np.corrcoef(m[flat], s[flat] ** 2)[0, 1]) if flat.sum() > 5 else 0.0
    ratio = s / (np.median(s) + 1e-9)
    f["block_min_ratio"] = float(np.quantile(ratio, 0.05))
    low = ratio < 0.35
    f["low_noise_frac"] = float(low.mean())
    if model is not None:
        vec, prof = picture_features(img, f)
        f["synth_score"], f["linear_score"] = model.score(vec)
        s_ = f["synth_score"]
        if s_ > SYNTH_FACT:
            r.facts.append(Fact(f"The picture's fine grain does not behave like camera noise (score {s_:.1f}; authentic "
                                f"pictures are mostly below 0). Camera noise grows with brightness; here the growth "
                                f"exponent is {prof['nlf_slope']:.2f} (about 1 straight from a camera).",
                                "whole picture, flat areas"))
    # facts (where to look) - interpreted against the reference set later
    if f["diag_peak"] > 0.9:
        r.facts.append(Fact(f"The image's noise spectrum has a sharp periodic spike (strength {f['diag_peak']:.2f}) "
                            f"at a 2-4 pixel period: a grid pattern left by an upsampling network, not by a camera.",
                            "noise spectrum (diagonal frequencies)"))
    if low.any() and 0.01 < low.mean() < 0.35:
        ys, xs = np.where(low)
        r.facts.append(Fact(f"A region has almost no sensor noise (~{ratio[low].mean():.0%} of the rest of the image), "
                            f"as if pasted in from another source.",
                            f"region x={xs.min() * B}-{(xs.max() + 1) * B}px, y={ys.min() * B}-{(ys.max() + 1) * B}px"))
    return r


# ============================================================================ audio forensics
def _frames(x, L, H):
    return np.lib.stride_tricks.sliding_window_view(x, L)[::H]


class _Sound:
    """Measurements of one recording."""
    L, H = 640, 160

    def __init__(self, wave):
        self.wave = wave
        self.x = x = wave.astype(np.float64)
        self.fr = _frames(x, self.L, self.H)
        self.rms_db = 20 * np.log10(np.sqrt((self.fr ** 2).mean(1)) + 1e-9)
        self.P = np.abs(np.fft.rfft(x)) ** 2
        self.fq = np.fft.rfftfreq(len(x), 1 / SR)
        self.f0 = np.full(len(self.fr), np.nan)
        self.done = np.zeros(len(self.fr), bool)

    def band(self, lo, hi, closed=False):
        """Power between lo and hi Hz (lo itself included if closed)."""
        a, b = np.searchsorted(self.fq, lo, "left" if closed else "right"), np.searchsorted(self.fq, hi, "left")
        return self.P[a:b]

    def pitch(self, want):
        """F0 by autocorrelation with parabolic refinement; NaN where not measured or not periodic."""
        vi = np.flatnonzero(want & ~self.done)
        if len(vi):
            L, lo, hi = self.L, SR // 400, SR // 70
            AC = np.fft.irfft(np.abs(np.fft.rfft(self.fr[vi] * np.hanning(L), 2 * L)) ** 2)[:, :L]
            k = np.argmax(AC[:, lo:hi], axis=1) + lo
            i = np.arange(len(vi))
            a, b, c = AC[i, k - 1], AC[i, k], AC[i, k + 1]
            ok = ~((b < 0.3 * AC[:, 0]) | (k <= lo) | (k >= hi - 1))
            self.f0[vi[ok]] = (SR / (k + 0.5 * (a - c) / (a - 2 * b + c + 1e-12)))[ok]
            self.done[vi] = True
        return np.where(want, self.f0, np.nan)


_last_sound = None


def _sound(wave) -> _Sound:
    """The latest recording is remembered, so measuring it twice repeats nothing."""
    global _last_sound
    s = _last_sound
    if s is None or s.wave is not wave:
        s = _last_sound = _Sound(wave)
    return s


@_timed
def audio_forensics(wave: np.ndarray, model=None, limit: float | None = None) -> ToolResult:
    """model, limit: the learned section-by-section check and the score genuine recordings stay below."""
    r = ToolResult("audio_forensics", "artifact")
    f = r.features
    if silent(wave):
        raise NothingToMeasure("no sound")
    snd = _sound(wave)
    H, rms_db, band = snd.H, snd.rms_db, snd.band
    top = np.quantile(rms_db, 0.95)
    voiced = rms_db > top - 18
    lf0 = np.log(snd.pitch(voiced))
    rel = lf0[1:-1] - 0.5 * (lf0[:-2] + lf0[2:])   # curvature of the pitch track = micro-variation
    rel = rel[np.abs(rel) < 0.15]                  # also drops NaN: a neighbour without a pitch
    f["pitch_jitter"] = float(np.log10(1.4826 * np.median(np.abs(rel)) + 1e-5)) if len(rel) > 10 else -2.0
    speech = band(300, 4000).sum() + 1e-12
    f["hf_ratio_db"] = float(10 * np.log10(band(5500, 7800).sum() / speech + 1e-12))
    f["band_4k_db"] = float(10 * np.log10(band(4000, 5500).sum() / speech + 1e-12))
    floor = np.quantile(rms_db, 0.05)
    f["pause_floor_db"] = float(floor - top)
    # where the spectrum ends: phone codecs ~3.5 kHz (benign), vocoders 5-7 kHz, live mics ~8 kHz
    edges = np.arange(250, 8000, 250)
    bands = np.array([band(lo, lo + 250, closed=True).mean() for lo in edges])
    ref = bands[(edges >= 300) & (edges < 3000)].mean()
    above = np.where(10 * np.log10(bands / (ref + 1e-12) + 1e-12) > -35)[0]
    f["cutoff_khz"] = float((edges[above.max()] + 250) / 1000) if len(above) else 0.25
    if f["cutoff_khz"] <= 4.25:
        r.facts.append(Fact(f"The spectrum stops at about {f['cutoff_khz']:.1f} kHz with codec-like steps: the "
                            f"signature of a phone call, a harmless reason for the missing high frequencies.",
                            "spectrum 0-8 kHz", suspicious=False))
    f["voiced_frac"] = float(voiced.mean())
    qi = int(np.argmin(rms_db))
    r.note = f"quietest frame t={qi * H / SR:.2f}s"
    if f["pause_floor_db"] < -60:
        r.facts.append(Fact(f"Between words the recording drops to near-digital silence ({f['pause_floor_db']:.0f} dB "
                            f"below speech level): there is no room or microphone noise, which every real recording has.",
                            f"pause at t={qi * H / SR:.2f}s"))
    if len(rel) > 10:
        r.facts.append(Fact(f"Measured pitch micro-variation (jitter) = {10 ** f['pitch_jitter'] * 100:.2f}% between "
                            f"neighbouring 10 ms frames.", "voiced segments", suspicious=False))
    S = np.abs(np.fft.rfft(snd.fr * np.hanning(snd.L), axis=1)) ** 2
    fq = np.fft.rfftfreq(snd.L, 1 / SR)
    e = [10 * np.log10(S[:, (fq >= lo) & (fq < hi)].sum(1) + 1e-9) for lo, hi in ((300, 4000), (4000, 5500), (5500, 7800))]
    r.signals = dict(f0=snd.f0, rms_db=rms_db, bands=np.stack(e, 1))
    if model is not None:
        _judge_sections(r, voice_windows, model, limit, H / SR, "voice", "The voice in this stretch is too regular for a "
                        "live speaker: its pitch and loudness lack the small irregularities of real vocal cords")
    return r


def _judge_sections(r, measure, model, limit, unit, what, why):
    """Score every window; the most suspicious one speaks for the file, and the stretches over the limit are located."""
    W, X = measure(**r.signals) if what == "voice" else measure(r.signals)
    s = model.judge(W, X)
    r.features["section_score"] = float(s.max())
    r.features["section_share"] = 0.0
    if limit is not None and s.max() > limit:
        cut = max(limit, float(s.max()) - 3)                         # leave out windows that only touch the edited part
        total = W[0][1]
        short = [w for w, v in zip(W[1:], s[1:]) if v > cut] or [W[int(np.argmax(s))]]
        found = ranges(short, total)
        share = sum(b - a for a, b in found) / total
        r.features["section_share"] = float(share)
        where = ", ".join(f"{a * unit:.1f}-{b * unit:.1f} s" for a, b in found[:4])
        r.signals["found"] = [(a * unit, b * unit) for a, b in found]
        r.facts.insert(0, Fact(f"{why} (score {s.max():.1f}; the most suspicious stretch of a genuine file stays below "
                               f"{limit:.1f}). About {share:.0%} of the {'recording' if what == 'voice' else 'video'} is "
                               f"affected.", where))


# ============================================================================ video forensics
def _skin(fr):
    r, g, b = fr[..., 0], fr[..., 1], fr[..., 2]
    return (r > 0.55) & (r - b > 0.2) & (g > 0.35) & (r > g)


def _face_component(sk: np.ndarray) -> np.ndarray:
    """Keep only the skin region connected to the frame centre: the background can hold skin-like colours,
    which would otherwise stretch the face box and misplace the eye, mouth and cheek regions."""
    if sk.sum() == 0:
        return sk
    n = sk.shape[0]
    ys, xs = np.where(sk)
    j = int(np.argmin((ys - n // 2) ** 2 + (xs - n // 2) ** 2))
    comp = np.zeros_like(sk)
    comp[ys[j], xs[j]] = True
    free = sk.ravel().tolist()                # flood fill that visits each skin pixel once (edges wrap around)
    out = comp.ravel()
    m = sk.shape[1]
    start = int(ys[j]) * m + int(xs[j])
    free[start] = False
    edge = [start]
    for _ in range(2 * n):
        nxt = []
        for q in edge:
            y, x = divmod(q, m)
            for z in ((y - 1) % n * m + x, (y + 1) % n * m + x, y * m + (x - 1) % m, y * m + (x + 1) % m):
                if free[z]:
                    free[z] = False
                    nxt.append(z)
        if not nxt:
            break
        out[nxt] = True
        edge = nxt
    return comp


def _find_face(med: np.ndarray) -> np.ndarray:
    """The skin area in the middle of the picture. A skin-coloured background must not count as face, so after a first
    look by general skin colour the area is limited to the colour this particular face has."""
    n = med.shape[0]
    sk = _skin(med)
    c = slice(n // 2 - n // 7, n // 2 + n // 7)
    mid = med[c, c][sk[c, c]]
    if len(mid) >= 40:
        own = np.abs(med - np.median(mid, 0)).max(2) < 0.1
        comp = _face_component(own)
        if comp.sum() >= 60:
            return comp
    return _face_component(sk)


class _Clip:
    """Grey frames and their noise."""

    def __init__(self, frames_u8):
        self.frames, self.G, self.R = frames_u8, None, None

    def measure(self):
        if self.G is None:
            T, n = self.frames.shape[:2]
            self.G, self.R = np.empty((T, n, n), np.float32), np.empty((T, n, n))
            for i in range(0, T, 16):                  # 16 frames at a time: few calls, still inside the CPU cache
                a = self.frames[i:i + 16]
                g = (a[..., 0].astype(np.uint16) + a[..., 1] + a[..., 2]) / np.float32(765)
                self.G[i:i + 16] = g
                g = g.astype(np.float64)
                self.R[i:i + 16] = g - box_blur(g, 3)
        return self.G, self.R


_last_clip = None


def _clip(frames_u8) -> _Clip:
    global _last_clip
    c = _last_clip
    if c is None or c.frames is not frames_u8:
        c = _last_clip = _Clip(frames_u8)
    return c


# A dubbed deepfake moves its lips WITH the voice, only shifted in time (match about 0.95). A narrator's voice matches at
# no shift (about 0.3).
LIP_MATCH = 0.6


@_timed
def video_forensics(frames_u8: np.ndarray, audio: np.ndarray | None, model=None,
                    limit: float | None = None) -> ToolResult:
    """Every frame is measured, because a manipulation may show in a short stretch or in one or two frames only.
    model, limit: the learned section-by-section check and the score genuine clips stay below."""
    r = ToolResult("video_forensics", "artifact")
    f = r.features
    T, n = frames_u8.shape[:2]
    med = _median_u8(frames_u8)
    sk = _find_face(med)
    face = sk.sum() >= 30
    if not face:
        sk = np.zeros((n, n), bool)
        sk[n // 4:3 * n // 4, n // 4:3 * n // 4] = True
    ys, xs = np.where(sk)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    bgmask = np.ones((n, n), bool)
    bgmask[max(0, y0 - 3):y1 + 4, max(0, x0 - 3):x1 + 4] = False
    if bgmask.sum() < 60:                              # a face that fills the frame: use whatever is not face
        bgmask = ~sk
        if bgmask.sum() < 60:
            bgmask[:] = False
            bgmask[:4] = bgmask[-4:] = True
    G, R = _clip(frames_u8).measure()
    res_med = noise_residual(med)
    Gb, Rb = G[:, bgmask], R[:, bgmask]
    noise_t = (Rb - res_med[bgmask]).std(1)
    # temporal noise: is the "sensor noise" alive (changes every frame) or frozen?
    tdiff = np.median((Gb[1:] - Gb[:-1]).std(1)) / np.sqrt(2)
    spatial = np.median(Rb.std(1))
    f["temporal_noise_ratio"] = float(np.log10(tdiff / (spatial + 1e-6) + 1e-4))
    # face vs background noise, measured on two flat cheek patches (below the eyes, beside the mouth) and
    # compared at equal brightness (sensor noise sd grows like sqrt(brightness))
    hy, hx = (y1 - y0 + 1) / 2, (x1 - x0 + 1) / 2
    yy_, xx_ = np.indices((n, n))
    er = sk & np.roll(sk, 1, 0) & np.roll(sk, -1, 0) & np.roll(sk, 1, 1) & np.roll(sk, -1, 1)
    cheek = np.zeros((n, n), bool)
    for s_ in (-1, 1):
        cheek |= ((yy_ - (cy + 0.08 * hy)) / (0.14 * hy)) ** 2 + ((xx_ - (cx + s_ * 0.62 * hx)) / (0.16 * hx)) ** 2 < 1
    cheek &= er
    if cheek.sum() < 8:
        cheek = er if er.sum() >= 8 else sk
    cheeks = (R[:, cheek] - res_med[cheek]).std(1)
    bright = max(float(G[:, cheek].mean()), 1e-3) / max(float(Gb.mean()), 1e-3)
    f["face_bg_noise_ratio"] = float(np.log10(np.median(cheeks) / (np.median(noise_t) * np.sqrt(bright) + 1e-6) + 1e-4))
    # ghost frames: isolated drops in per-frame noise (two frames averaged together)
    ratio = np.ones(T)
    if T > 6:                # frames with three neighbours on both sides, all at once
        w = np.lib.stride_tricks.sliding_window_view(noise_t, 7)
        ratio[3:-3] = noise_t[3:-3] / (np.median(w[:, [0, 1, 2, 4, 5, 6]], axis=1) + 1e-9)
    for t in [t for t in range(T) if t < 3 or t >= T - 3 or T <= 6]:
        nb = np.r_[noise_t[max(0, t - 3):t], noise_t[t + 1:t + 4]]
        ratio[t] = noise_t[t] / (np.median(nb) + 1e-9)
    dips = (ratio < 0.8) & (noise_t > 0.004)          # need measurable noise to call a dip
    ghosts, transitions = [], []
    t = 0
    while t < T:
        if dips[t]:
            u = t
            while u + 1 < T and dips[u + 1]:
                u += 1
            if u - t + 1 <= 2:
                ghosts.append(t)
            else:
                transitions.append((t, u))
            t = u + 1
        else:
            t += 1
    # Ghost frames, exact test: a blended frame is (almost) the average of its two neighbours, so its
    # interpolation residual collapses. Independent real frames, cross-fades (each frame has its own noise)
    # and heavy compression do not produce this.
    e = np.abs(G[1:-1] - 0.5 * (G[:-2] + G[2:])).mean((1, 2))
    ir = e / (np.median(e) + 1e-9)
    ghosts = [int(t + 1) for t in np.where(ir < 0.65)[0]]
    f["ghost_frames"] = float(len(ghosts))
    f["interp_min_ratio"] = float(ir.min())
    f["transition_runs"] = float(len(transitions))
    if ghosts:
        r.facts.append(Fact(f"{len(ghosts)} frame(s) are almost exactly the average of their two neighbours "
                            f"(interpolation residual {ir[np.array(ghosts) - 1].mean():.0%} of a normal frame): two frames "
                            f"were blended mid-shot, a face-swap artefact. Real frames each carry fresh sensor noise.",
                            "frames " + ", ".join(f"{g} ({g / FPS:.2f}s)" for g in ghosts[:5])))
    for a, b in transitions:
        r.facts.append(Fact(f"Frames {a}-{b} are a gradual blend between two shots: consistent with an ordinary "
                            f"editing cross-fade, so not counted as manipulation.", f"{a / FPS:.2f}-{b / FPS:.2f}s",
                            suspicious=False))
    # identity drift: face colour / width wobble over time
    col = frames_u8[:, sk].mean(1) / 255
    widths = _skin(frames_u8[:, int(cy)].astype(np.float32) / 255).sum(1).astype(float)
    f["identity_drift"] = float(np.log10(col.std(0).mean() + widths.std() / (widths.mean() + 1e-6) * 0.05 + 1e-4))
    # blinks from eye-region darkness
    eye = (G[:, int(cy - 8):int(cy - 2), int(cx - 9):int(cx + 10)] < 0.25).mean((1, 2))
    closed = eye < 0.45 * np.median(eye) if np.median(eye) > 0 else np.zeros(T, bool)
    blinks = int(np.sum(closed[1:] & ~closed[:-1]))
    f["blink_rate"] = float(blinks / (T / FPS) * 60)
    # lip-sync: mouth opening vs audio loudness
    mouth = (G[:, int(cy + 4):int(cy + 15), int(cx - 6):int(cx + 7)] < 0.3).mean((1, 2))
    aenv = np.zeros(T)
    if audio is not None:
        hop = SR // FPS
        if len(audio) >= T * hop:
            aenv = np.sqrt((audio[:T * hop].astype(np.float64).reshape(T, hop) ** 2).mean(1) + 1e-12)
        else:
            aenv = np.array([np.sqrt((audio[t * hop:(t + 1) * hop].astype(np.float64) ** 2).mean() + 1e-12)
                             if len(audio) > t * hop else 0.0 for t in range(T)])
    if audio is not None and mouth.std() > 1e-4:
        a = (aenv - aenv.mean()) / (aenv.std() + 1e-9)
        m = (mouth - mouth.mean()) / (mouth.std() + 1e-9)
        lags = np.arange(-12, 13)
        cc = np.array([np.mean(m[max(0, k):T + min(0, k)] * a[max(0, -k):T - max(0, k)]) for k in lags])
        i = int(np.argmax(cc))
        off = 0.0
        if 0 < i < len(cc) - 1:
            off = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1] + 1e-12)
        lag_ms = (lags[i] + off) * 1000 / FPS
        if cc[i] >= LIP_MATCH:
            f["lipsync_offset_ms"], f["lipsync_corr"] = float(abs(lag_ms)), float(cc[i])
        elif aenv.std() > 1e-4:
            r.facts.append(Fact("The voice does not follow the lips at any time shift: it belongs to a narrator or another "
                                "speaker. That is ordinary in reports, so it counts neither way.", "whole clip", suspicious=False))
        if abs(lag_ms) > 120 and cc[i] >= LIP_MATCH:
            r.facts.append(Fact(f"Lip movement is out of step with the voice by {abs(lag_ms):.0f} ms "
                                f"({'lips lag' if lag_ms > 0 else 'lips lead'}); natural speech stays within ~60 ms.",
                                "whole clip, mouth region vs audio loudness"))
    step = (Gb[1:] - Gb[:-1]).std(1) / np.sqrt(2)
    # plain skin only: no eyes, mouth or outline, so what moves here is grain or flicker
    flat = er & ~((np.abs(yy_ - (cy - 5)) < 5) & (np.abs(xx_ - cx) < 11)) & ~((np.abs(yy_ - (cy + 8)) < 7) & (np.abs(xx_ - cx) < 8))
    if flat.sum() < 30:
        flat = er if er.sum() >= 30 else sk
    Gf = G[:, flat]
    fstep = (Gf[1:] - Gf[:-1]).std(1) / np.sqrt(2)
    tone = frames_u8[:, flat].mean(1) / 255                      # mean skin colour of every frame
    rows = _skin(frames_u8[:, max(int(cy) - 3, 0):int(cy) + 4].astype(np.float32) / 255).sum(2).mean(1)
    r.signals = video_signals(cheeks, noise_t, np.r_[step, step[-1]], np.r_[1.0, ir, 1.0], mouth, aenv, col, widths,
                              np.r_[fstep, fstep[-1]], tone, Gb.mean(1), rows)
    if not face:
        # everything below was measured on whatever is in the middle of the picture: without a face it means nothing
        for k in ("face_bg_noise_ratio", "identity_drift", "blink_rate", "lipsync_offset_ms", "lipsync_corr"):
            f.pop(k, None)
        r.facts = [q for q in r.facts if "Lip movement" not in q.text]
        r.facts.append(Fact("No face was found, so the face, lip and blink checks do not apply; only the camera grain was "
                            "checked.", "all frames", suspicious=False))
    elif model is not None:
        _judge_sections(r, video_windows, model, limit, 1 / FPS, "video", "Face, background grain and lip movement do "
                        "not fit together in this stretch the way one camera records them")
    if f["temporal_noise_ratio"] < -0.6:
        r.facts.append(Fact("The background's grain is identical in every frame (frozen noise). A real camera produces "
                            "fresh sensor noise in each frame.", "background, all frames"))
    if face and f["face_bg_noise_ratio"] < -0.35:
        r.facts.append(Fact(f"The face is much smoother than the background ({10 ** f['face_bg_noise_ratio']:.0%} of the "
                            f"background's sensor noise): the face was likely rendered separately and composited in.",
                            f"face region x={x0}-{x1}, y={y0}-{y1}px"))
    if face and blinks == 0:
        r.facts.append(Fact(f"No eye blinks in {T / FPS:.0f} s of footage (weak cue on its own: short clips may "
                            f"contain no blink).", "eye region", suspicious=False))
    return r


# ============================================================================ context
LLM_LEFT = re.compile(r"^(sure!|certainly!|as an ai language model|here(?:'s| is) (?:a|an|the) [\w ,-]*post|"
                      r"\(version \d+ of \d+\))", re.I)
URGENCY = {"forward", "share", "urgent", "urgently", "breaking", "immediately", "delete", "everyone", "tell",
           "now", "before", "pls", "evacuate", "today"}
SAME_PICTURE_BITS = 10


def coordinated(item, dup, serious: bool) -> list:
    """Which near-identical posts are signs of coordination? Many people independently post "Good morning!", so equal
    wording only counts if the text makes a serious claim or both accounts are brand new. An equal picture counts."""
    if serious or not dup:
        return dup
    new = item.account.age_days < 30
    h = _phash(item.image) if item.image is not None else None
    return [d for d in dup if (new and d.account.age_days < 30) or
            (h is not None and d.image is not None and (h ^ _phash(d.image)).bit_count() <= SAME_PICTURE_BITS)]


@_timed
def context_check(item, memory) -> ToolResult:
    r = ToolResult("context_check", "context")
    f = r.features
    a = item.account
    f["acct_age_log"] = float(np.log10(a.age_days + 1))
    f["acct_followers_log"] = float(np.log10(a.followers + 1))
    f["acct_verified"] = float(a.verified)
    f["acct_prior_flags"] = float(a.prior_flags)
    f["acct_parody"] = float(a.kind == "satire")
    msg = read_message(item.text, VERIFIED_FACTS)
    r.message = msg
    # a denial is not a contradiction, and wording that could be either counts half
    fact = msg.fact if msg.claim in ("asserts", "unclear") else None
    f["fact_contradiction"] = msg.strength * {"asserts": 1.0, "unclear": 0.5}.get(msg.claim, 0.0)
    clean = normalize_text(item.text)
    n_obf = obfuscation_count(item.text)
    f["obfuscation"] = float(np.log1p(n_obf))
    f["counter_speech"] = float(msg.claim == "denies" or msg.frame == "debunk")
    m = LLM_LEFT.search(clean)
    f["llm_leftover"] = float(bool(m))
    if m:
        r.facts.append(Fact(f"The post contains chatbot boilerplate (\"{m.group(0).strip()}\"): the text was generated by "
                            f"an AI assistant and pasted unedited. That says who wrote it, not whether it is true.",
                            "post text", etype="context"))
    if n_obf:
        r.facts.append(Fact(f"The text hides {n_obf} filter-evasion trick(s) (look-alike letters from other "
                            f"alphabets, invisible characters or digits inside words). Read normally it says: "
                            f"\"{clean[:120]}\"", "post text", etype="context"))
    if msg.claim == "denies":
        r.facts.append(Fact(f"The post corrects a rumour rather than spreading it: what it denies is the claim that "
                            f"contradicts the record (\"{msg.fact['text']}\").", "post text", suspicious=False, etype="context"))
        r.note = msg.fact["topic"]
    elif msg.frame != "none":
        r.facts.append(Fact({"debunk": "The post tells readers that the media or claim is false.",
                             "disclosed": "The post itself says its media is AI-made.",
                             "showcase": "The post presents AI tools or AI-made examples as such.",
                             "fiction": "The post presents its media as fiction or a creative edit."}[msg.frame],
                            "post text", suspicious=False, etype="context"))
    if msg.alarming:
        r.facts.append(Fact("The post reports a serious event or pushes people to act, and nothing in the verified-source "
                            "store confirms it.", "post text", etype="context"))
    words = clean.split()
    caps = sum(w.isupper() and len(w) > 2 for w in words) / max(len(words), 1)
    f["urgency"] = float(len(tokens(without_chatbot(item.text)) & URGENCY) + clean.count("!") * 0.5 + caps * 5)
    if fact is not None:
        r.facts.append(Fact(f"The post's claim conflicts with an official/verified source: \"{fact['text']}\"",
                            f"fact {fact['id']}", etype="context"))
        r.note = fact["topic"]
    # coordination: near-duplicate text or image posted by several accounts in a short window
    dup = coordinated(item, memory.near_duplicates(item), msg.strength > 0 or msg.alarming or msg.pressure > 0)
    accts = {d.account.id for d in dup} | {a.id}
    young = np.mean([d.account.age_days < 30 for d in dup] + [a.age_days < 30]) if dup else float(a.age_days < 30)
    f["campaign_accounts"] = float(np.log1p(len(accts) - 1))
    f["campaign_young_frac"] = float(young) if dup else 0.0
    if len(accts) >= 3:
        span = item.ts - min(d.ts for d in dup)
        r.facts.append(Fact(f"Coordinated spread: {len(accts)} different accounts posted near-identical content within "
                            f"{span / 60:.0f} min; {young:.0%} of them are less than 30 days old.",
                            "propagation graph", etype="context"))
    if a.age_days < 30 and a.followers < 100:
        r.facts.append(Fact(f"Posting account is {a.age_days} days old with {a.followers} followers.",
                            f"account @{a.handle}", suspicious=False, etype="context"))
    if a.kind == "satire":
        r.facts.append(Fact("Account is publicly labelled as parody/satire.", f"account @{a.handle}",
                            suspicious=False, etype="context"))
    return r


class Memory:
    """Rolling window of recently seen items, for coordination detection.

    Text: an inverted index (word pair -> posts holding it). Two posts can only be similar enough if they share one of
    the rarest word pairs, so the most common pairs are never looked up; candidates are then compared exactly.
    Pictures: one XOR + bit-count scan over packed 64-bit hashes. Both give the same answer as comparing every pair."""
    MIN_JACCARD, MAX_BITS = 0.35, 10

    def __init__(self, window_s: float = 1800):
        self.window = window_s
        self.posts: dict[int, tuple] = {}          # sequence number -> (item, word pairs)
        self.pairs: dict[str, dict] = {}           # word pair -> sequence numbers (a dict keeps arrival order)
        self.by_time: list = []                    # heap of (ts, sequence number), oldest first
        self._h = np.empty(256, np.uint64)         # picture hashes and their sequence numbers
        self._s = np.empty(256, np.int64)
        self._n = self._next = 0
        self._last: tuple = (None, None)

    def __len__(self):
        return len(self.posts)

    def near_duplicates(self, item):
        if self._last[0] is item:                  # the agent asks twice per post: context check, then triage
            return list(self._last[1])
        sh, found = shingles(item.text, 2), set()
        lists = sorted((self.pairs.get(p, {}) for p in sh), key=len)
        need = math.ceil(self.MIN_JACCARD * len(sh) - 1e-9)       # smallest overlap that can reach the limit
        seen = set()
        for posting in lists[:len(sh) - need + 1]:
            for q in posting:
                if q not in seen:
                    seen.add(q)
                    if jaccard(sh, self.posts[q][1]) >= self.MIN_JACCARD:
                        found.add(q)
        if item.image is not None and self._n:
            d = np.bitwise_count(self._h[:self._n] ^ np.uint64(_phash(item.image)))
            found.update(q for q in self._s[:self._n][d <= self.MAX_BITS].tolist() if q in self.posts)
        out = [self.posts[q][0] for q in sorted(found)]
        out = [o for o in out if item.ts - o.ts <= self.window and o.account.id != item.account.id]
        self._last = (item, out)
        return list(out)

    def add(self, item):
        q, self._next, self._last = self._next, self._next + 1, (None, None)
        sh = shingles(item.text, 2)
        self.posts[q] = (item, sh)
        for p in sh:
            self.pairs.setdefault(p, {})[q] = None
        heapq.heappush(self.by_time, (item.ts, q))
        if item.image is not None:
            if self._n == len(self._h):            # full: drop expired hashes, then grow only if still needed
                keep = np.fromiter((s in self.posts for s in self._s.tolist()), bool, self._n)
                k = int(keep.sum())
                size = max(256, 2 * k)
                h, s = np.empty(size, np.uint64), np.empty(size, np.int64)
                h[:k], s[:k] = self._h[keep], self._s[keep]
                self._h, self._s, self._n = h, s, k
            self._h[self._n], self._s[self._n] = _phash(item.image), q
            self._n += 1
        while item.ts - self.by_time[0][0] > self.window:          # forget posts that left the window
            _, old = heapq.heappop(self.by_time)
            for p in self.posts.pop(old)[1]:
                posting = self.pairs[p]
                del posting[old]
                if not posting:
                    del self.pairs[p]

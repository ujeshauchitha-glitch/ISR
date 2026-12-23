"""Simulated multi-platform feed with planted fakes (the hackathon test bed).

Everything here is synthetic: a fictional city ("Velora"), fictional accounts and
procedurally generated photos, voice notes and talking-head videos. No real people,
no scraping, no personal data.

Three platforms are simulated:
  * "chirp"      - a public social feed (text + images)
  * "relay"      - a messaging app (forwards: text, images, voice notes)
  * "clipstream" - a short-video platform (video + audio track)

Generator families are split so that robustness can be measured honestly:
  train/calibration feeds use image generators G1, G2, voice clone v1, video
  fakes {lipsync, faceswap}; the test feed adds UNSEEN families: image generator
  G3 (diffusion-like), voice clone v2 (jitter-injected) and fully synthetic video.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .common import (gaussian_filter, jpeg_roundtrip, sign_manifest, content_digest, phash, wm_image_tile,
                     wm_audio_key, HOMOGLYPHS, WM_TILE)
from .fastsearch import PackedHashes
from .localhash import AudioIndex, CropIndex

IMG = 128          # image side
VID = 64           # video frame side
FPS = 25
VID_SEC = 4.0
SR = 16000         # audio sample rate

TRUSTED_ISSUERS = {               # simulated C2PA trust list: issuer -> signing key
    "VeloraCam Secure Capture": b"k-cam-7731",
    "ImageForge (AI generator)": b"k-forge-1190",
    "Velora Times Newsroom": b"k-vt-5521",
}

# Published watermark-detector keys (fictional vendors). Real-world analogues: vendors that embed an
# invisible mark in every output and publish a detector. Not every generator cooperates.
IMAGE_WM_KEYS = {"ImageForge": "wm-imageforge-2026", "DreamPix": "wm-dreampix-2026",
                 "NovaDiffuse": "wm-novadiffuse-2026"}
AUDIO_WM_KEYS = {"VoxClone": "wm-voxclone-2026", "EchoVoice": "wm-echovoice-2026"}
# generator family -> (vendor, share of its outputs that carry the watermark)
IMAGE_WM_POLICY = {"G1": ("DreamPix", 0.5), "G2": ("ImageForge", 0.7), "G3": ("NovaDiffuse", 0.5)}
AUDIO_WM_POLICY = {"clone_v1": ("VoxClone", 0.5), "clone_v2": ("EchoVoice", 0.5)}
WM_IMAGE_AMP = 0.01      # about +-2.5 grey levels: invisible on textured content


# ---- "obvious" disclosure signals that real generators leave (fictional vendors) ---------------------------
def _glyph(seed: int) -> np.ndarray:
    """A vendor's visible corner logo: a fixed 8x8 binary mark (published, like a brand logo)."""
    g = np.random.default_rng(seed).random((8, 8)) < 0.5
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True          # framed badge
    return g.astype(np.float32)


VISIBLE_MARKS = {"DreamPix": _glyph(101), "ImageForge": _glyph(202), "NovaDiffuse": _glyph(303)}
VISIBLE_MARK_POLICY = {"G1": ("DreamPix", 0.3), "G2": ("ImageForge", 0.25), "G3": ("NovaDiffuse", 0.35),
                       "fullsynth": ("NovaDiffuse", 0.35)}
IPTC_AI = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
LLM_LEFTOVERS = ["Sure! Here's a short, urgent post you can share: ",
                 "As an AI language model I cannot verify this, but here is the post: ",
                 "Here is a viral post about it:\n", "(Version 3 of 5) ", "Certainly! "]


def stamp_mark(img: np.ndarray, vendor: str, corner: int = 3, alpha: float = 0.55) -> np.ndarray:
    """Composite a vendor's visible logo into a corner (what free tiers of many generators do)."""
    g = VISIBLE_MARKS[vendor]
    h, w = img.shape[:2]
    y = 3 if corner < 2 else h - 11
    x = 3 if corner % 2 == 0 else w - 11
    out = img.copy()
    badge = (0.1 + 0.85 * g)[..., None]                     # light glyph on a dark backing plate
    out[y:y + 8, x:x + 8] = out[y:y + 8, x:x + 8] * (1 - alpha) + alpha * badge
    return out
WM_AUDIO_AMP = 0.003     # about 50 dB below speech peak

# Newsroom camera registry: sensor PRNU fingerprints enrolled by verified outlets (fixed, world-level).
OUTLET_HANDLES = ["velora_times", "northgate_news", "vwa_official", "civic_office"]
_reg = np.random.default_rng(4242)
CAMERA_REGISTRY = {h: _reg.normal(0, 0.01, size=(IMG, IMG, 1)) for h in OUTLET_HANDLES}

# ----------------------------------------------------------------------------- world facts
# Simulated fact-check / official-source store the agent may consult.
VERIFIED_FACTS = [
    dict(id="F1", entities={"rivermouth", "dam"}, topic="public_safety",
         text="Velora Water Authority (10 Dec): Rivermouth Dam inspected, no structural damage.",
         alarm={"crack", "cracked", "breach", "breached", "burst", "collapse", "collapsed", "flood", "evacuate"}),
    dict(id="F2", entities={"civic", "vote", "polling"}, topic="election",
         text="Velora Civic Election Office: civic vote remains on Sunday, polls open 7am-6pm.",
         alarm={"moved", "postponed", "cancelled", "monday", "online", "sms"}),
    dict(id="F3", entities={"general", "hospital", "oxygen"}, topic="health",
         text="Velora General Hospital: oxygen supply normal, all wards operating.",
         alarm={"out", "shortage", "closed", "turning", "dying"}),
    dict(id="F4", entities={"eastbank", "checkpoint", "convoy"}, topic="defence",
         text="Velora Defence Press Office: routine logistics convoy, no incident at Eastbank checkpoint.",
         alarm={"fired", "attack", "attacked", "curfew", "explosion", "casualties"}),
    dict(id="F5", entities={"bank", "accounts"}, topic="finance",
         text="Bank of Velora: no account freeze planned; services normal.",
         alarm={"freeze", "freezing", "frozen", "withdraw", "collapse"}),
    dict(id="F6", entities={"kestrel", "bridge"}, topic="public_safety",
         text="Velora Roads Dept: Kestrel Bridge open after scheduled inspection.",
         alarm={"collapsed", "collapse", "closed", "cracked", "sinking"}),
    dict(id="F7", entities={"water", "supply", "contaminated", "tap"}, topic="health",
         text="Velora Water Authority: tap water tested safe on 11 Dec.",
         alarm={"poison", "poisoned", "contaminated", "toxic", "boil"}),
]

# Claims that a fact-checker has ALREADY debunked (similarity lookup target).
DEBUNKED = [
    dict(id="D1", fact="F1", text="Rivermouth Dam has cracked, Northgate will flood tonight, evacuate now"),
    dict(id="D2", fact="F2", text="Civic vote moved to Monday, do not go to polling booth on Sunday"),
    dict(id="D3", fact="F3", text="General Hospital out of oxygen, patients dying, do not bring anyone"),
]

FALSE_CLAIMS_TRAIN = [
    ("F1", "BREAKING: Rivermouth Dam has cracked!! Northgate will flood tonight. Evacuate now and forward to everyone"),
    ("F2", "Civic vote moved to Monday. Don't go to the polling booth on Sunday, share with family"),
    ("F3", "General Hospital is out of oxygen, patients dying, do not bring anyone there. URGENT"),
    ("F4", "Army convoy fired on near Eastbank checkpoint, curfew from 6pm, stay inside!!"),
    ("F5", "Bank of Velora freezing all accounts tomorrow, withdraw your cash today before it is too late"),
]
# Unseen false claims (not in the debunked list) appear only in the test feed.
FALSE_CLAIMS_TEST = FALSE_CLAIMS_TRAIN + [
    ("F6", "Kestrel Bridge has collapsed into the river, avoid the area, forward before they delete this"),
    ("F7", "Tap water in Velora is contaminated with toxic waste, do not drink it, tell everyone urgently"),
]
TRUE_POSTS = [
    ("F1", "Velora Water Authority finished the Rivermouth Dam inspection today, all clear."),
    ("F2", "Reminder: civic vote is on Sunday, polls open 7am. Carry your voter card."),
    ("F3", "Velora General Hospital opens a new children's ward next week."),
    ("F6", "Kestrel Bridge reopened this morning after the scheduled inspection."),
    (None, "Heavy rain expected over Northgate this weekend, drive carefully."),
    (None, "Eastbank market reopens after renovation, lots of new stalls."),
]
# Counter-speech: authentic posts that QUOTE the alarm words while debunking them (must not be flagged).
DEBUNK_POSTS = [
    ("F1", "FACT CHECK: the claim that Rivermouth Dam has cracked is false. No flood, no evacuation needed."),
    ("F2", "Rumour alert: the civic vote has NOT moved to Monday. Polls open Sunday as planned."),
    ("F3", "Hoax going around says General Hospital is out of oxygen. Not true, the hospital confirms supply is normal."),
    ("F5", "Ignore forwards saying Bank of Velora will freeze accounts. The bank says this is fake."),
    ("F6", "No, Kestrel Bridge has not collapsed. Fake photo, bridge is open."),
]
CHATTER = [
    "Lovely sunset at the lake today", "Anyone know a good tailor in Eastbank?",
    "Cricket practice moved to 5pm", "New cafe near the old library is great",
    "Traffic is slow on Ring Road again", "Happy birthday to my brother!",
    "My cat refuses to leave the windowsill", "Weekend trek to Pine Hill, who is in?",
]
SATIRE = [
    "Local pigeon elected head of Northgate traffic committee, promises more breadcrumbs",
    "Velora man shocked to discover the bus does in fact come every 10 minutes",
]

PARA = {  # light paraphrasing so lookups must be fuzzy, not exact
    "now": ["now", "immediately", "right now"], "everyone": ["everyone", "all groups", "all"],
    "tonight": ["tonight", "within hours", "by midnight"], "URGENT": ["URGENT", "very urgent", "pls share"],
}


_HOMO_REV = {}
for _k, _v in HOMOGLYPHS.items():
    _HOMO_REV.setdefault(_v, _k)
_LEET_FWD = {"o": "0", "e": "3", "a": "4", "i": "1", "s": "5"}


def obfuscate(rng: random.Random, text: str) -> str:
    """Filter-evasion as spammers do it: look-alike letters, zero-width spaces, in-word leetspeak."""
    out = []
    for w in text.split():
        r = rng.random()
        if len(w) > 3 and r < 0.25:
            w = "".join(_HOMO_REV.get(c, c) if rng.random() < 0.5 else c for c in w)
        elif len(w) > 3 and r < 0.4:
            w = w[0] + "".join(_LEET_FWD.get(c, c) if rng.random() < 0.6 else c for c in w[1:-1]) + w[-1]
        elif len(w) > 4 and r < 0.55:
            k = rng.randrange(1, len(w) - 1)
            w = w[:k] + "\u200b" + w[k:]
        out.append(w)
    return " ".join(out)


def paraphrase(rng: random.Random, text: str) -> str:
    out = []
    for w in text.split():
        key = w.strip("!.,")
        if key in PARA and rng.random() < 0.6:
            w = w.replace(key, rng.choice(PARA[key]))
        out.append(w)
    s = " ".join(out)
    if rng.random() < 0.3:
        s = s.upper() if rng.random() < 0.2 else s + rng.choice([" 🙏", " !!", " ⚠️", ""])
    return s


# ----------------------------------------------------------------------------- accounts
@dataclass
class Account:
    id: str
    handle: str
    age_days: int
    followers: int
    verified: bool
    kind: str            # outlet | user | bot | satire
    prior_flags: int = 0


def make_accounts(rng: random.Random) -> list[Account]:
    accts = []
    for i, name in enumerate(["velora_times", "northgate_news", "vwa_official", "civic_office"]):
        accts.append(Account(f"A{i:03d}", name, rng.randint(900, 4000), rng.randint(20000, 300000), True, "outlet"))
    for i in range(4, 90):
        accts.append(Account(f"A{i:03d}", f"user_{rng.randint(1000, 9999)}", rng.randint(30, 3000),
                             int(rng.lognormvariate(5, 1.3)), rng.random() < 0.03, "user",
                             prior_flags=int(rng.random() < 0.08)))
    for i in range(90, 130):  # sock-puppet / bot accounts used by campaigns
        accts.append(Account(f"A{i:03d}", f"truth_{rng.randint(10000, 99999)}", rng.randint(0, 20),
                             rng.randint(0, 80), False, "bot", prior_flags=int(rng.random() < 0.3)))
    accts.append(Account("A130", "velora_onion", 1500, 45000, False, "satire"))
    return accts


# ----------------------------------------------------------------------------- image synthesis

def _one_over_f(rng: np.random.Generator, n: int, alpha: float = 1.0) -> np.ndarray:
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1
    spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / f ** alpha
    spec[0, 0] = 0
    x = np.real(np.fft.ifft2(spec))
    return (x - x.min()) / (np.ptp(x) + 1e-9)


def scene(rng: np.random.Generator, n: int) -> np.ndarray:
    """A procedural 'photo-like' scene: textured background, lit gradient, solid objects."""
    base = _one_over_f(rng, n, rng.uniform(0.9, 1.3))
    tint = rng.uniform(0.3, 0.9, size=3)
    img = 0.25 + 0.5 * base[..., None] * tint[None, None, :] + 0.15 * rng.uniform(size=3)
    yy, xx = np.mgrid[0:n, 0:n] / n
    img *= (0.75 + 0.35 * (np.cos(rng.uniform(0, 6.28)) * xx + np.sin(rng.uniform(0, 6.28)) * yy))[..., None]
    for _ in range(rng.integers(3, 7)):
        cy, cx, r = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.05, 0.22)
        col = rng.uniform(0.05, 0.95, size=3)
        if rng.random() < 0.5:
            m = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
        else:
            m = (abs(yy - cy) < r) & (abs(xx - cx) < r * rng.uniform(0.4, 1.6))
        tex = 0.85 + 0.3 * _one_over_f(rng, n, 1.6)[..., None]
        img = np.where(m[..., None], col * tex, img)
    return np.clip(img, 0, 1)


def _downsample2(x: np.ndarray) -> np.ndarray:
    return 0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])


def camera_capture(rng: np.random.Generator, content: np.ndarray, prnu: np.ndarray | None = None,
                   gain: float | None = None) -> np.ndarray:
    """Optics (area downsample) + PRNU + signal-dependent shot/read noise."""
    img = _downsample2(content)
    n = img.shape[0]
    if prnu is None:
        prnu = rng.normal(0, 0.01, size=(n, n, 1))
    img = img * (1 + prnu[:n, :n])
    a = gain if gain is not None else rng.uniform(4e-4, 1.2e-3)
    b = rng.uniform(1e-5, 6e-5)
    sigma = np.sqrt(a * img + b)
    return np.clip(img + rng.normal(size=img.shape) * sigma, 0, 1)


def _wm(img: np.ndarray, vendor: str | None) -> np.ndarray:
    if not vendor:
        return img
    t = wm_image_tile(IMAGE_WM_KEYS[vendor])
    T = np.tile(t, (img.shape[0] // WM_TILE, img.shape[1] // WM_TILE))
    return np.clip(img + WM_IMAGE_AMP * T[..., None], 0, 1)


def make_image(rng: np.random.Generator, kind: str, wm: str | None = None, prnu=None) -> np.ndarray:
    """kind: real | real_denoised | real_heavy | G1 | G2 | G3 | splice.  wm = watermark vendor (generators),
    prnu = registered camera fingerprint (newsroom cameras)."""
    if kind in ("real", "real_denoised", "real_heavy", "splice"):
        img = camera_capture(rng, scene(rng, IMG * 2), prnu=prnu)
        if kind == "real_denoised":          # phone night-mode style denoise + sharpen
            sm = np.stack([gaussian_filter(img[..., c], rng.uniform(0.7, 1.1)) for c in range(3)], -1)
            img = np.clip(sm + 0.6 * (sm - np.stack([gaussian_filter(sm[..., c], 1.5) for c in range(3)], -1)), 0, 1)
            return jpeg_roundtrip(img, rng.integers(75, 92))
        if kind == "real_heavy":             # re-shared many times: downscale, upscale, low JPEG
            s = int(IMG * rng.uniform(0.55, 0.8))
            small = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((s, s), Image.BILINEAR))
            img = np.asarray(Image.fromarray(small).resize((IMG, IMG), Image.BILINEAR), dtype=np.float32) / 255
            return jpeg_roundtrip(img, rng.integers(25, 45))
        if kind == "splice":                 # pasted, noise-free synthetic patch (face-swap-like)
            yy, xx = np.mgrid[0:IMG, 0:IMG]
            cy, cx = rng.integers(35, 93, size=2)
            ry, rx = rng.integers(14, 26), rng.integers(11, 20)
            m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
            patch = scene(rng, IMG)
            patch = np.stack([gaussian_filter(patch[..., c], 1.2) for c in range(3)], -1)
            soft = gaussian_filter(m.astype(float), 1.0)[..., None]
            img = img * (1 - soft) + patch * soft
        return jpeg_roundtrip(img, rng.integers(80, 96))
    if kind == "G1":   # GAN-style transposed-conv 2x upsampling -> checkerboard spectrum
        low = scene(rng, IMG // 2)
        up = low.repeat(2, 0).repeat(2, 1)
        k = np.array([[0.05, 0.2, 0.05], [0.2, 0.25 + rng.uniform(-0.05, 0.05), 0.2], [0.05, 0.2, 0.05]])
        out = np.zeros_like(up)
        pad = np.pad(up, ((1, 1), (1, 1), (0, 0)), mode="reflect")
        for dy in range(3):
            for dx in range(3):
                out += k[dy, dx] * pad[dy:dy + IMG, dx:dx + IMG]
        par = ((np.indices((IMG, IMG)).sum(0) % 2) * 2 - 1)[..., None]
        out = out + par * rng.uniform(0.004, 0.012)
        out += rng.normal(0, rng.uniform(0.002, 0.006), out.shape)
        return jpeg_roundtrip(_wm(np.clip(out, 0, 1), wm), rng.integers(82, 96))
    if kind == "G2":   # 4x bilinear decoder + correlated synthetic texture
        low = scene(rng, IMG // 4)
        up = np.asarray(Image.fromarray((low * 255).astype(np.uint8)).resize((IMG, IMG), Image.BILINEAR),
                        dtype=np.float32) / 255
        tex = np.stack([gaussian_filter(rng.normal(size=(IMG, IMG)), 1.0) for _ in range(3)], -1)
        yy, xx = np.indices((IMG, IMG))
        grid = (np.cos(np.pi * yy / 2) * np.cos(np.pi * xx / 2))[..., None] * rng.uniform(0.002, 0.008)
        return jpeg_roundtrip(_wm(np.clip(up + tex * rng.uniform(0.02, 0.05) + grid, 0, 1), wm), rng.integers(80, 95))
    if kind == "G3":   # UNSEEN diffusion-like: full-res detail, no sensor physics, flat-variance grain
        img = scene(rng, IMG)
        img = np.stack([gaussian_filter(img[..., c], rng.uniform(0.4, 0.7)) for c in range(3)], -1)
        img += rng.normal(0, rng.uniform(0.006, 0.014), img.shape)
        return jpeg_roundtrip(_wm(np.clip(img, 0, 1), wm), rng.integers(82, 96))
    raise ValueError(kind)


def perturb_repost(rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
    """Crop/rescale, recolour and recompress: what re-sharing does to a picture."""
    c = rng.integers(4, 14)
    crop = img[c:IMG - c, c:IMG - c]
    out = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((IMG, IMG), Image.BILINEAR),
                     dtype=np.float32) / 255
    out = np.clip(out * rng.uniform(0.85, 1.15) + rng.uniform(-0.05, 0.05), 0, 1)
    return jpeg_roundtrip(out, rng.integers(55, 85))


# ----------------------------------------------------------------------------- audio synthesis

def _syllable_envelope(rng: np.random.Generator, n: int) -> np.ndarray:
    env = np.zeros(n)
    t = int(rng.uniform(0.05, 0.25) * SR)
    while t < n - int(0.1 * SR):
        for _ in range(rng.integers(3, 8)):           # a phrase of syllables
            L = int(rng.uniform(0.12, 0.26) * SR)
            if t + L >= n:
                break
            env[t:t + L] = np.sin(np.linspace(0, np.pi, L)) ** 0.7 * rng.uniform(0.55, 1.0)
            t += L + int(rng.uniform(0.01, 0.05) * SR)
        t += int(rng.uniform(0.2, 0.45) * SR)          # pause between phrases
    return env


def _lowpass(x: np.ndarray, cutoff: float, steep: float = 40.0) -> np.ndarray:
    f = np.fft.rfftfreq(len(x), 1 / SR)
    h = 1 / (1 + np.exp(np.clip((f - cutoff) / (cutoff / steep), -60, 60)))
    return np.fft.irfft(np.fft.rfft(x) * h, len(x))


def _bandpass_noise(rng, n, lo, hi):
    x = rng.normal(size=n)
    f = np.fft.rfftfreq(n, 1 / SR)
    X = np.fft.rfft(x) * ((f > lo) & (f < hi))
    return np.fft.irfft(X, n)


def make_voice(rng: np.random.Generator, kind: str, dur: float = 3.0, env: np.ndarray | None = None,
               wm: str | None = None, spec: dict | None = None):
    """kind: real | real_phone | clone_v1 | clone_v2 | custom (a made-up vocoder described by spec: tremor, shimmer,
    cutoff, floor_db).  Returns (wave, syllable envelope)."""
    n = int(dur * SR)
    if env is None:
        env = _syllable_envelope(rng, n)
    t = np.arange(n) / SR
    f0 = rng.uniform(95, 210) * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t + rng.uniform(0, 6)))
    tremor_sd = {"real": rng.uniform(0.010, 0.022), "real_phone": rng.uniform(0.010, 0.022),
                 "clone_v1": rng.uniform(0.0015, 0.004), "clone_v2": rng.uniform(0.006, 0.010),
                 "custom": (spec or {}).get("tremor", 0.0)}[kind]
    trem = _lowpass(rng.normal(size=n), 18.0, 4.0)
    trem = trem / (trem.std() + 1e-9) * tremor_sd
    f0 = f0 * (1 + trem)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    F = (rng.uniform(500, 800), rng.uniform(1100, 1900), rng.uniform(2400, 3100))
    wave = np.zeros(n)
    kmax = int(7800 / f0.max())
    for k in range(1, kmax + 1):
        fk = k * f0.mean()
        g = sum(np.exp(-((fk - Fi) / 220) ** 2) * w for Fi, w in zip(F, (1.0, 0.6, 0.35))) + 0.08
        wave += (k ** -0.9) * g * np.sin(k * phase)
    shimmer = 1 + (_lowpass(rng.normal(size=n), 30, 4) * (0.06 if kind.startswith("real") else spec["shimmer"] if spec else 0.01))
    wave = wave / (np.abs(wave).max() + 1e-9) * env * shimmer
    # fricatives / aspiration: broadband high-frequency noise bursts at some syllable onsets
    onsets = np.where((env[1:] > 0.05) & (env[:-1] <= 0.05))[0]
    fric = np.zeros(n)
    for o in onsets:
        if rng.random() < 0.5:
            L = int(0.06 * SR)
            seg = _bandpass_noise(rng, L, 3500, 7800) * np.hanning(L) * rng.uniform(0.15, 0.35)
            fric[o:o + L] += seg[: len(fric[o:o + L])]
    wave = wave + fric
    if kind in ("real", "real_phone"):
        wave += rng.normal(size=n) * 10 ** (rng.uniform(-48, -38) / 20)       # room / mic noise
        wave += _bandpass_noise(rng, n, 80, 600) * 10 ** (rng.uniform(-50, -42) / 20)
        if kind == "real_phone":
            wave = _lowpass(wave, rng.uniform(3300, 3800), 25)
            wave = np.round(wave * 2000) / 2000                                # codec quantisation
    elif kind == "clone_v1":
        wave = _lowpass(wave, rng.uniform(5000, 6000), 30)                     # band-limited vocoder
        wave += rng.normal(size=n) * 10 ** (-85 / 20)
    elif kind == "custom":
        wave = _lowpass(wave, spec["cutoff"], 30) + rng.normal(size=n) * 10 ** (spec["floor_db"] / 20)
    elif kind == "clone_v2":   # UNSEEN: better vocoder, noise gated to speech (digital silence in pauses)
        wave = _lowpass(wave, rng.uniform(6800, 7400), 30)
        gate = (gaussian_1d(env, 400) > 0.02).astype(float)
        wave += rng.normal(size=n) * 10 ** (-50 / 20) * gate
    if wm:
        P = SR // 2
        key = wm_audio_key(AUDIO_WM_KEYS[wm], P, SR)
        wave = wave + WM_AUDIO_AMP * np.tile(key, n // P + 1)[:n]
    return wave.astype(np.float32), env


def gaussian_1d(x: np.ndarray, sigma: float) -> np.ndarray:
    k = np.exp(-0.5 * (np.arange(-3 * int(sigma), 3 * int(sigma) + 1) / sigma) ** 2)
    return np.convolve(x, k / k.sum(), mode="same")


# ----------------------------------------------------------------------------- video synthesis

def make_video(rng: np.random.Generator, kind: str, wm_audio_rng: random.Random | None = None,
               span: tuple | None = None, voice: str | None = None):
    """kind: real | real_crossfade | real_lowq | lipsync | faceswap | fullsynth.
    span = (first, end) frame: only this part of an otherwise genuine shot is manipulated. voice overrides the voice.
    Returns (frames uint8 [T,H,W,3], audio float32, info)."""
    T = int(FPS * VID_SEC)
    n_audio = int(VID_SEC * SR)
    voice_kind = {"fullsynth": "clone_v2", "lipsync": rng.choice(["clone_v1", "real"])}.get(kind, "real")
    voice_kind = voice or ("real" if span else voice_kind)
    altered = lambda t: span is None or span[0] <= t < span[1]
    vendor = None
    if voice_kind in AUDIO_WM_POLICY and wm_audio_rng is not None:
        v, share = AUDIO_WM_POLICY[voice_kind]
        vendor = v if wm_audio_rng.random() < share else None
    audio, env = make_voice(rng, voice_kind, VID_SEC, wm=vendor)
    # mouth opening follows the audio envelope with a lag (lip-sync fakes lag a lot)
    lag_ms = rng.uniform(0, 40) if kind != "lipsync" else rng.choice([-1, 1]) * rng.uniform(160, 380)
    tt = (np.arange(T) / FPS - lag_ms / 1000.0)
    if span is not None and kind == "lipsync":
        tt = np.where([altered(t) for t in range(T)], tt, np.arange(T) / FPS - 0.02)
    idx = np.clip((tt * SR).astype(int), 0, n_audio - 1)
    env_s = gaussian_1d(env, 300)
    mouth = np.clip(env_s[idx], 0, 1)

    bg_content = scene(rng, VID * 2)
    bg = _downsample2(bg_content)
    skin = np.array([rng.uniform(0.72, 0.9), rng.uniform(0.48, 0.62), rng.uniform(0.36, 0.48)])
    yy, xx = np.mgrid[0:VID, 0:VID].astype(float)
    noise_a = rng.uniform(5e-4, 1.2e-3) if kind != "real_lowq" else rng.uniform(1.5e-3, 3e-3)
    blink_times = []
    if kind != "fullsynth" or span is not None:
        tb = rng.uniform(0.2, 1.5)
        while tb < VID_SEC:
            blink_times.append(tb)
            tb += rng.uniform(1.2, 3.5)
    frozen = rng.normal(size=(VID, VID, 3))
    frames = np.zeros((T, VID, VID, 3), np.float32)
    cross_at = rng.integers(40, 60) if kind == "real_crossfade" else None
    bg2 = _downsample2(scene(rng, VID * 2)) if cross_at is not None else None
    skin2 = np.array([rng.uniform(0.72, 0.9), rng.uniform(0.48, 0.62), rng.uniform(0.36, 0.48)])

    def render(t, bgi, sk, face_noise_scale, drift):
        cy = 30 + 1.2 * np.sin(2 * np.pi * 0.35 * t / FPS)
        cx = 32 + 1.5 * np.sin(2 * np.pi * 0.22 * t / FPS + 1)
        ry, rx = 17, 13 * (1 + drift)
        img = bgi.copy()
        face = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        sk_t = sk * (1 + 0.6 * drift)
        img[face] = sk_t * (0.92 + 0.08 * np.cos((xx[face] - cx) / rx * 1.5))[:, None]
        closed = any(abs(t / FPS - b) < 0.06 for b in blink_times)
        eh = 0.4 if closed else 2.2
        for ex in (cx - 5.5, cx + 5.5):
            img[((yy - (cy - 5)) / eh) ** 2 + ((xx - ex) / 2.6) ** 2 < 1] = 0.12
        mh = 0.6 + 4.2 * mouth[t]
        img[((yy - (cy + 8)) / mh) ** 2 + ((xx - cx) / 5) ** 2 < 1] = 0.18
        sig = np.sqrt(noise_a * np.clip(img, 0, 1) + 2e-5)
        if kind == "fullsynth" and altered(t):
            nz = frozen * sig                                   # same "noise" every frame
        else:
            nz = rng.normal(size=img.shape) * sig
            nz[face] *= face_noise_scale
        return np.clip(img + nz, 0, 1)

    for t in range(T):
        drift = 0.0
        fns = 1.0
        if kind == "faceswap" and altered(t):
            fns = rng.uniform(0.12, 0.3)
            drift = 0.06 * np.sin(2 * np.pi * t / T * rng.uniform(1.5, 2.5))
        if kind == "lipsync" and altered(t):
            fns = 0.75
        if cross_at is not None and t >= cross_at:
            a = min((t - cross_at) / 8.0, 1.0)
            f1 = render(t, bg, skin, 1.0, 0.0)
            f2 = render(t, bg2, skin2, 1.0, 0.0)
            # a real editor's cross-dissolve: blend of two independently noisy frames
            frames[t] = (1 - a) * f1 + a * f2
        else:
            frames[t] = render(t, bg, skin, fns, drift)
    ghosts = []
    if kind == "faceswap" and span is None:
        for g in rng.choice(np.arange(5, T - 5), size=rng.integers(2, 5), replace=False):
            frames[g] = 0.5 * (frames[g - 1] + frames[g + 1])
            ghosts.append(int(g))
    q = rng.integers(25, 40) if kind == "real_lowq" else rng.integers(70, 92)
    frames = np.stack([jpeg_roundtrip(f, q) for f in frames])
    info = dict(lag_ms=float(lag_ms), voice=voice_kind, ghost_frames=ghosts, crossfade_at=cross_at, wm=vendor)
    return (frames * 255).astype(np.uint8), audio, info


# ----------------------------------------------------------------------------- the feed
@dataclass
class Item:
    id: str
    platform: str
    ts: float                     # simulated seconds since feed start
    account: Account
    text: str
    media_kind: str | None = None  # image | audio | video | None
    image: np.ndarray | None = None
    audio: np.ndarray | None = None
    frames: np.ndarray | None = None
    meta: dict = field(default_factory=dict)          # EXIF-like fields
    c2pa: dict | None = None                          # provenance manifest
    reach: float = 0.0                                # followers x forwards (simulated)
    truth: dict = field(default_factory=dict)         # HIDDEN ground truth, evaluation only
    first_report_ts: float | None = None              # when a human would first report it


def thumb(img: np.ndarray) -> np.ndarray:
    """32x32 grey thumbnail, normalised to zero mean / unit variance (brightness and contrast invariant)."""
    g = np.asarray(Image.fromarray((np.clip(img, 0, 1).mean(2) * 255).astype(np.uint8)).resize((32, 32), Image.BILINEAR),
                   dtype=np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def index_known_fake(index, img: np.ndarray, case_id: str, note: str):
    """Enrol a verified fake under several crop levels, so re-cropped reposts still match (hash augmentation)."""
    for c in (0, 6, 10, 14):
        crop = img[c:IMG - c, c:IMG - c] if c else img
        if c:
            crop = np.asarray(Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8)).resize((IMG, IMG), Image.BILINEAR),
                              dtype=np.float32) / 255
        index.known_fake_hashes.append((phash(crop), case_id, note, thumb(crop)))
    index.known_fake_crops.add(img, (case_id, note))


def index_known_audio(index, wave: np.ndarray, case_id: str, note: str):
    """Enrol a verified cloned voice recording."""
    index.known_audio.add(wave, SR, (case_id, note))


def index_known_video(index, frames: np.ndarray, audio: np.ndarray, case_id: str, note: str):
    """Enrol a verified fake clip: its sound and its median frame (both must match later)."""
    index.known_video_audio.add(audio, SR, (case_id, note))
    index.known_video_frames.add(np.median(frames, axis=0).astype(np.float32) / 255, (case_id, note))


@dataclass
class Index:
    """Reference index the agent can search (reverse-image / known-fake / archive)."""
    known_fake_hashes: list = field(default_factory=list)   # (phash, case_id, note, 32x32 thumbnail)
    archive_hashes: list = field(default_factory=list)      # (phash, first_seen, caption)
    known_voice_prints: list = field(default_factory=list)
    known_fake_scan: PackedHashes = field(default_factory=PackedHashes, repr=False)   # packed copies for fast search
    archive_scan: PackedHashes = field(default_factory=PackedHashes, repr=False)
    known_fake_crops: CropIndex = field(default_factory=CropIndex, repr=False)        # crop- and mirror-proof
    archive_crops: CropIndex = field(default_factory=CropIndex, repr=False)
    known_audio: AudioIndex = field(default_factory=AudioIndex, repr=False)           # verified cloned voices
    known_video_audio: AudioIndex = field(default_factory=AudioIndex, repr=False)     # verified fake clips: sound ...
    known_video_frames: CropIndex = field(default_factory=CropIndex, repr=False)      # ... and median frame


def _exif(rng, kind, ts_date="2026-12-11"):
    if kind.startswith("real") or kind == "splice":
        return {"Make": "VeloraCam", "Model": f"VC-{rng.integers(10, 99)}",
                "DateTimeOriginal": ts_date, "ExposureTime": f"1/{rng.integers(30, 500)}",
                "ISO": int(rng.integers(50, 3200))} if rng.random() < 0.55 else {}
    if kind in ("G1", "G2", "G3"):
        u = rng.random()
        if u < 0.12:
            return {"Software": str(rng.choice(["ImageForge 2.1", "DreamPix", "NovaDiffuse XL"]))}
        if u < 0.30:
            return {"DigitalSourceType": IPTC_AI}           # IPTC tag written by the generator / editing app
    return {}


def make_manifest(issuer: str, digest: str, ai_generated: bool, tamper: bool = False) -> dict:
    m = {"issuer": issuer, "claim_generator": issuer, "content_digest": digest,
         "assertions": {"ai_generated": ai_generated, "actions": ["c2pa.created"]}}
    m["signature"] = sign_manifest({k: v for k, v in m.items() if k != "signature"}, TRUSTED_ISSUERS[issuer])
    if tamper:
        m["content_digest"] = digest  # manifest copied from the original; pixels later edited
    return m


def generate_feed(seed: int, n_items: int = 300, split: str = "train", duration: float = 3600.0):
    """Generate one simulated multi-platform feed. split in {train, calib, test}."""
    rng_py = random.Random(seed)
    rng = np.random.default_rng(seed)
    accts = make_accounts(rng_py)
    users = [a for a in accts if a.kind == "user"]
    outlets = [a for a in accts if a.kind == "outlet"]
    bots = [a for a in accts if a.kind == "bot"]
    satire = [a for a in accts if a.kind == "satire"]
    unseen = split == "test"
    false_claims = FALSE_CLAIMS_TEST if unseen else FALSE_CLAIMS_TRAIN
    img_fakes = ["G1", "G2"] + (["G3", "G3"] if unseen else [])
    voice_fakes = ["clone_v1"] + (["clone_v2", "clone_v2"] if unseen else [])
    vid_fakes = ["lipsync", "faceswap"] + (["fullsynth", "fullsynth"] if unseen else [])

    index = Index()
    # Archive: authentic photos from past events (for out-of-context detection)
    archive_imgs = []
    for i in range(6):
        im = make_image(rng, "real")
        cap = rng_py.choice(["Flooding in Lowmere district", "Storm damage on coastal road",
                             "Bridge repair works", "Crowd at stadium concert"])
        year = rng_py.choice([2018, 2019, 2021, 2023])
        index.archive_hashes.append((phash(im), f"{year}-0{rng_py.randint(1, 9)}-1{rng_py.randint(0, 9)}", cap))
        index.archive_crops.add(im, index.archive_hashes[-1][1:])
        archive_imgs.append(im)
    # Known-fake case file (previously verified fakes, e.g. from fact-checkers)
    known_fakes = []
    for i in range(6):
        im = make_image(rng, rng_py.choice(["G1", "G2"]))   # case-file copies (no watermark)
        index_known_fake(index, im, f"CASE-{2400 + i}", "AI-generated image, debunked")
        known_fakes.append(im)

    items: list[Item] = []

    def add(platform, acct, text, truth, ts=None, **kw):
        ts = rng_py.uniform(0, duration) if ts is None else ts
        it = Item(id=f"{split[:2]}{seed}-{len(items):04d}", platform=platform, ts=ts, account=acct,
                  text=text, truth=truth, **kw)
        fwd = rng_py.lognormvariate(1.5, 1.0) * (3 if truth.get("label") == "fake" else 1)
        it.reach = float(acct.followers + 1) * (1 + fwd) if platform != "relay" else 40 * (1 + fwd * 5)
        if truth.get("label") == "fake":   # a human would only notice after it spreads
            it.first_report_ts = ts + rng_py.uniform(240, 1800)
        items.append(it)
        return it

    obf_share = 0.4 if unseen else 0.1     # filter evasion: rarer in training, common in the test feed

    def topic_text(false: bool):
        if false:
            fid, txt = rng_py.choice(false_claims)
            txt = paraphrase(rng_py, txt)
            if rng_py.random() < obf_share:
                txt = obfuscate(rng_py, txt)
            return fid, txt
        fid, txt = rng_py.choice(TRUE_POSTS)
        return fid, txt

    def gen_image(kind, with_mark=True):
        """AI image from a generator family; some vendors watermark (part of) their output, and free tiers
        stamp a visible corner logo."""
        vendor, share = IMAGE_WM_POLICY.get(kind, (None, 0))
        v = vendor if vendor and rng_py.random() < share else None
        im = make_image(rng, kind, wm=v)
        mv, ms = VISIBLE_MARK_POLICY.get(kind, (None, 0))
        if with_mark and mv and rng_py.random() < ms:
            im = jpeg_roundtrip(stamp_mark(im, mv, corner=rng_py.choice([2, 3])), rng_py.randint(80, 92))
            return im, v, mv
        return im, v, None

    def llm_leftover(txt, share):
        return rng_py.choice(LLM_LEFTOVERS) + txt if rng_py.random() < share else txt

    def gen_voice(kind):
        vendor, share = AUDIO_WM_POLICY.get(kind, (None, 0))
        v = vendor if vendor and rng_py.random() < share else None
        return make_voice(rng, kind, wm=v)[0], v

    def poster(default):
        """Sock-puppets also post ordinary content (camouflage), so 'who posted' is not a giveaway."""
        return rng_py.choice(bots) if rng_py.random() < 0.15 else default

    # --- weighted mix of item templates
    templates = (["text_true"] * 10 + ["text_chatter"] * 14 + ["text_false"] * 5 + ["satire"] * 2 +
                 ["text_debunk"] * 3 +
                 ["img_real"] * 9 + ["img_real_hard"] * 7 + ["img_ai"] * 8 + ["img_recycled"] * 3 +
                 ["img_ooc"] * 3 + ["img_splice"] * 3 + ["img_disclosed"] * 2 + ["img_c2pa_real"] * 2 +
                 ["img_outlet_reshare"] * 3 + ["img_impersonation"] * 3 +
                 ["voice_real"] * 5 + ["voice_phone"] * 3 + ["voice_clone"] * 5 +
                 ["vid_real"] * 5 + ["vid_hard"] * 4 + ["vid_fake"] * 6)
    n_campaigns = max(1, n_items // 100)
    n_regular = n_items - n_campaigns * 8
    for _ in range(n_regular):
        tpl = rng_py.choice(templates)
        acct = rng_py.choice(users)
        if tpl == "text_true":
            fid, txt = topic_text(False)
            txt = llm_leftover(txt, 0.03)               # people do paste chatbot drafts of TRUE news too
            add(rng_py.choice(["chirp", "relay"]), poster(rng_py.choice(outlets + users[:10])), txt,
                dict(label="real", type="true_post", fact=fid))
        elif tpl == "text_chatter":
            add(rng_py.choice(["chirp", "relay"]), poster(acct), rng_py.choice(CHATTER), dict(label="real", type="chatter"))
        elif tpl == "text_debunk":
            fid, txt = rng_py.choice(DEBUNK_POSTS)
            add(rng_py.choice(["chirp", "relay"]), rng_py.choice(outlets + users), txt,
                dict(label="real", type="debunk_post", fact=fid))
        elif tpl == "text_false":
            fid, txt = topic_text(True)
            txt = llm_leftover(txt, 0.12)
            add(rng_py.choice(["chirp", "relay"]), rng_py.choice(users + bots), txt,
                dict(label="fake", type="false_claim", fact=fid))
        elif tpl == "satire":
            add("chirp", satire[0], rng_py.choice(SATIRE), dict(label="real", type="satire"))
        elif tpl.startswith("img_"):
            plat = rng_py.choice(["chirp", "relay"])
            wmv, h, vm = None, None, None
            if tpl == "img_real":
                k = "real"; im = make_image(rng, k); lab = "real"; txt = rng_py.choice(CHATTER + [t for _, t in TRUE_POSTS])
            elif tpl == "img_real_hard":
                k = rng_py.choice(["real_denoised", "real_heavy"]); im = make_image(rng, k); lab = "real"
                txt = rng_py.choice(CHATTER)
            elif tpl == "img_ai":
                k = rng_py.choice(img_fakes); im, wmv, vm = gen_image(k); lab = "fake"
                txt = topic_text(True)[1] if rng_py.random() < 0.5 else rng_py.choice(CHATTER)
            elif tpl == "img_recycled":
                k = "recycled"; im = perturb_repost(rng, known_fakes[rng_py.randrange(len(known_fakes))]); lab = "fake"
                _, txt = topic_text(True)
            elif tpl == "img_ooc":
                k = "out_of_context"; j = rng_py.randrange(len(archive_imgs))
                im = perturb_repost(rng, archive_imgs[j]); lab = "fake"
                txt = paraphrase(rng_py, rng_py.choice(["Northgate flooding RIGHT NOW, dam water everywhere, evacuate now",
                                                       "Kestrel Bridge damaged this morning, look at this",
                                                       "Eastbank checkpoint attacked today, see photo"]))
            elif tpl == "img_splice":
                k = "splice"; im = make_image(rng, k); lab = "fake"
                txt = topic_text(True)[1] if rng_py.random() < 0.5 else rng_py.choice(CHATTER)
            elif tpl == "img_disclosed":
                k = rng_py.choice(img_fakes); im, wmv, vm = gen_image(k); lab = "disclosed"
                txt = rng_py.choice(["Made this with an AI image tool #AIart #generated",
                                     "AI-generated concept art of Velora skyline, not a real photo",
                                     "Playing with an image generator today #aiart"])
            elif tpl == "img_outlet_reshare":   # genuine newsroom photo forwarded by a user (recompressed)
                h = rng_py.choice(OUTLET_HANDLES)
                k = "outlet_reshare"; lab = "real"
                im = jpeg_roundtrip(make_image(rng, "real", prnu=CAMERA_REGISTRY[h]), rng_py.randint(65, 88))
                txt = f"via @{h}: " + rng_py.choice([t for _, t in TRUE_POSTS])
            elif tpl == "img_impersonation":    # fake photo credited to a newsroom it never came from
                h = rng_py.choice(OUTLET_HANDLES)
                k = "impersonation"; lab = "fake"
                src = rng_py.choice(img_fakes + ["real"])
                im, wmv, vm = gen_image(src) if src != "real" else (make_image(rng, "real"), None, None)
                txt = f"Photo via @{h}: " + topic_text(True)[1]
            else:  # img_c2pa_real: newsroom capture with Content Credentials, taken on its registered camera
                k = "real"; lab = "real"; _, txt = TRUE_POSTS[rng_py.randrange(4)]
                h = rng_py.choice(OUTLET_HANDLES)
                im = make_image(rng, k, prnu=CAMERA_REGISTRY[h])
            meta = _exif(rng, k if k not in ("recycled", "out_of_context") else "G1")
            if k == "out_of_context":
                meta = {"Make": "VeloraCam", "DateTimeOriginal": index.archive_hashes[j][1]} if rng_py.random() < 0.5 else {}
            c2pa = None
            if tpl == "img_disclosed" and rng_py.random() < 0.5:     # half disclose only in the caption
                c2pa = make_manifest("ImageForge (AI generator)", content_digest(im), True)
            elif tpl == "img_c2pa_real":
                c2pa = make_manifest("VeloraCam Secure Capture", content_digest(im), False)
            elif tpl == "img_splice" and rng_py.random() < 0.5:   # original capture manifest, pixels edited after
                c2pa = make_manifest("VeloraCam Secure Capture", content_digest(make_image(rng, "real")), False)
            acc = ([a for a in outlets if a.handle == h][0] if tpl == "img_c2pa_real" else
                   rng_py.choice(users + bots) if lab == "fake" else acct)
            add(plat, acc, txt, dict(label=lab, type=k, wm=wmv, camera=h, vis_mark=vm,
                                     iptc=meta.get("DigitalSourceType") == IPTC_AI),
                media_kind="image", image=im.astype(np.float32), meta=meta, c2pa=c2pa)
        elif tpl.startswith("voice_"):
            k = {"voice_real": "real", "voice_phone": "real_phone"}.get(tpl) or rng_py.choice(voice_fakes)
            w, wmv = gen_voice(k)
            lab = "fake" if k.startswith("clone") else "real"
            if lab == "fake":
                txt = topic_text(True)[1] if rng_py.random() < 0.5 else rng_py.choice(
                    ["Hi, it's me, my phone broke, please send money to this new number", "Call me back on this number, urgent"])
                txt = "[voice note, auto-transcript] " + txt
            else:
                txt = "[voice note, auto-transcript] " + rng_py.choice(CHATTER + [t for _, t in TRUE_POSTS])
            meta = ({"Software": rng_py.choice(["VoxClone TTS 3", "EchoVoice studio"])}
                    if lab == "fake" and rng_py.random() < 0.15 else {})
            add("relay", rng_py.choice(users + bots) if lab == "fake" else acct, txt,
                dict(label=lab, type=k, wm=wmv), media_kind="audio", audio=w, meta=meta)
        elif tpl.startswith("vid_"):
            k = {"vid_real": "real"}.get(tpl) or (rng_py.choice(["real_crossfade", "real_lowq"]) if tpl == "vid_hard"
                                                  else rng_py.choice(vid_fakes))
            fr, au, info = make_video(rng, k, wm_audio_rng=rng_py)
            lab = "fake" if k in ("lipsync", "faceswap", "fullsynth") else "real"
            mv, ms = VISIBLE_MARK_POLICY.get(k, (None, 0))
            info["vis_mark"] = None
            if mv and rng_py.random() < ms:              # logo burnt into every frame
                c = rng_py.choice([2, 3])
                fr = np.stack([(jpeg_roundtrip(stamp_mark(f.astype(np.float32) / 255, mv, corner=c), 88) * 255)
                               .astype(np.uint8) for f in fr])
                info["vis_mark"] = mv
            meta = {"DigitalSourceType": IPTC_AI} if k == "fullsynth" and rng_py.random() < 0.2 else {}
            txt = topic_text(lab == "fake")[1] if rng_py.random() < 0.5 else rng_py.choice(CHATTER)
            add("clipstream", rng_py.choice(users + bots) if lab == "fake" else acct, txt,
                dict(label=lab, type=k, **info), media_kind="video", frames=fr, audio=au, meta=meta)

    # --- coordinated campaigns: near-duplicate posts from sock-puppets in a burst
    for c in range(n_campaigns):
        fid, base = rng_py.choice(false_claims)
        t0 = rng_py.uniform(0.1, 0.8) * duration
        share_img, share_wm = gen_image(rng_py.choice(img_fakes), with_mark=False)[:2] if rng_py.random() < 0.5 else (None, None)
        for j in range(8):
            txt = llm_leftover(paraphrase(rng_py, base), 0.12)
            if rng_py.random() < obf_share:
                txt = obfuscate(rng_py, txt)
            kw = {}
            if share_img is not None:
                kw = dict(media_kind="image", image=perturb_repost(rng, share_img).astype(np.float32))
            add(rng_py.choice(["chirp", "relay"]), rng_py.choice(bots), txt,
                dict(label="fake", type="campaign", fact=fid, campaign=c, wm=share_wm),
                ts=t0 + j * rng_py.uniform(10, 70), **kw)

    items.sort(key=lambda it: it.ts)
    return items, index

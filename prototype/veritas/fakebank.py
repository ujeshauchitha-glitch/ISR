"""Training material for the media detectors: thousands of randomised, made-up generators instead of a few fixed ones.

A detector trained on two generators learns those two. Here every fake picture comes from its own random pipeline
(working resolution, upsampling kernel, blur, grain type and strength, grid residue, sharpening), so the only thing
the fakes share is what the detector should learn: they were not taken by a camera.

HELD OUT ON PURPOSE. The test feed's unseen generator G3 is "full resolution + light blur + flat white grain".
random_fake() never produces that combination, and G3 itself is never called. The families in HELD_OUT are used for
testing only, never for training or calibration.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .common import gaussian_filter, jpeg_roundtrip
from .feedsim import FPS, IMG, SR, camera_capture, make_image, make_video, make_voice, perturb_repost, scene

_KERNELS = (Image.NEAREST, Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.HAMMING)


def resize(img, side, kernel=Image.BICUBIC):
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(u8).resize((side, side), kernel), np.float32) / 255


def blur(img, sigma):
    return img if sigma <= 0 else np.stack([gaussian_filter(img[..., c], sigma) for c in range(3)], -1)


def _grain(rng, img, kind):
    """Texture a generator lays over its picture. None of these is a camera: the strength, the spatial correlation
    or the link with brightness is off."""
    n = img.shape
    if kind == "none":
        return img
    if kind == "white":
        return img + rng.normal(0, rng.uniform(0.003, 0.02), n)
    if kind == "correlated":
        g = blur(rng.normal(size=n), rng.uniform(0.4, 1.3))
        return img + g / g.std() * rng.uniform(0.004, 0.025)
    if kind == "grey":                                   # the same grain in all three channels
        return img + rng.normal(size=n[:2] + (1,)) * rng.uniform(0.004, 0.018)
    if kind == "inverse":                                # stronger in the dark, the opposite of a sensor
        return img + rng.normal(size=n) * rng.uniform(0.006, 0.02) * (1.1 - np.clip(img, 0, 1))
    if kind == "shot":                                   # imitates sensor noise, then smooths it a little
        g = blur(rng.normal(size=n), rng.uniform(0.35, 0.7))
        return img + g / g.std() * np.sqrt(rng.uniform(2e-4, 1.0e-3) * np.clip(img, 0, 1) + 2e-5)
    raise ValueError(kind)


def random_fake(rng) -> np.ndarray:
    """One picture from one made-up generator."""
    full = rng.random() < 0.3
    if full:
        img = blur(scene(rng, IMG), rng.uniform(0.0, 1.1))
        kind = rng.choice(["none", "correlated", "grey", "inverse", "shot"])        # never "white": that is G3
    else:
        s = int(rng.integers(28, 112))
        img = resize(scene(rng, s), IMG, _KERNELS[rng.integers(len(_KERNELS))])
        if rng.random() < 0.4:
            img = blur(img, rng.uniform(0.3, 0.9))
        kind = rng.choice(["none", "white", "correlated", "grey", "inverse", "shot"], p=[.12, .28, .2, .12, .1, .18])
    img = _grain(rng, img, kind)
    if rng.random() < 0.25:                              # grid residue at a random period and phase
        p, yx = rng.choice([2, 3, 4, 8]), np.indices((IMG, IMG))
        a = np.cos(2 * np.pi * (yx[0] + rng.integers(p)) / p) * np.cos(2 * np.pi * (yx[1] + rng.integers(p)) / p)
        img = img + a[..., None] * rng.uniform(0.002, 0.01)
    if rng.random() < 0.25:
        img = img + rng.uniform(0.3, 0.9) * (img - blur(img, rng.uniform(0.7, 1.4)))
    return jpeg_roundtrip(np.clip(img, 0, 1), rng.integers(72, 97))


def random_mask(rng, lo=9, hi=30) -> np.ndarray:
    yy, xx = np.mgrid[0:IMG, 0:IMG]
    ry, rx = rng.uniform(lo, hi), rng.uniform(lo, hi)
    cy, cx = rng.uniform(ry * .6, IMG - ry * .6), rng.uniform(rx * .6, IMG - rx * .6)
    if rng.random() < 0.6:
        m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
    else:
        m = (abs(yy - cy) < ry * .85) & (abs(xx - cx) < rx * .85)
    return gaussian_filter(m.astype(float), rng.uniform(0.5, 1.6)).clip(0, 1)[..., None]


def random_splice(rng) -> np.ndarray:
    """A camera picture with one region from somewhere else: rendered, generated, over-smoothed or repainted."""
    img = camera_capture(rng, scene(rng, IMG * 2))
    how = rng.choice(["render", "generated", "smoothed", "resized"], p=[.4, .25, .2, .15])
    if how == "render":
        patch = blur(scene(rng, IMG), rng.uniform(0.6, 1.6))
    elif how == "generated":
        patch = _grain(rng, blur(scene(rng, IMG), rng.uniform(0.4, 1.0)), rng.choice(["none", "correlated", "grey"]))
    elif how == "smoothed":
        patch = blur(img, rng.uniform(1.0, 2.0))
    else:
        patch = resize(resize(img, int(rng.integers(40, 80)), Image.BILINEAR), IMG)
    m = random_mask(rng)
    return jpeg_roundtrip(np.clip(img * (1 - m) + patch * m, 0, 1), rng.integers(76, 97))


def random_real(rng) -> np.ndarray:
    """Camera pictures after the harmless things people and apps do to them."""
    img = make_image(rng, rng.choice(["real", "real", "real_denoised", "real_heavy"]))
    how = rng.choice(["screenshot", "filter", "twice", "crop"])
    if how == "screenshot":
        img = resize(resize(img, int(rng.integers(134, 260))), IMG)
    elif how == "filter":                                # contrast, warmth, light sharpening
        img = np.clip(img, 0, 1) ** rng.uniform(0.75, 1.3) * rng.uniform(0.9, 1.1, 3)
        if rng.random() < 0.5:
            img = img + rng.uniform(0.1, 0.5) * (img - blur(img, 1.0))
    elif how == "twice":
        return reshare(rng, reshare(rng, img))
    else:
        c = int(rng.integers(1, 20))
        img = resize(np.asarray(img)[c:IMG - c, c:IMG - c], IMG, _KERNELS[rng.integers(1, 4)])
    return jpeg_roundtrip(np.clip(img, 0, 1), rng.integers(60, 95))


def reshare(rng, img):
    return np.asarray(perturb_repost(rng, np.asarray(img, np.float32)), np.float32)


BANK = {"real": 5, "real_denoised": 3, "real_heavy": 2, "random_real": 6,
        "G1": 2, "G2": 2, "splice": 4, "random_fake": 6, "random_splice": 2}          # shares of the training bank


def bank_picture(rng, kind) -> np.ndarray:
    f = {"random_fake": random_fake, "random_splice": random_splice, "random_real": random_real}.get(kind)
    return np.asarray(f(rng) if f else make_image(rng, kind), np.float32)


# ------------------------------------------------------------------------------------------------ voices
def everyday_sound(rng, a) -> np.ndarray:
    """What happens to a recording on its way to you: volume, room hiss, a phone codec, a trim."""
    a = np.asarray(a, np.float64) * rng.uniform(0.5, 1.2)
    how = rng.choice(["none", "hiss", "phone", "hum"], p=[.4, .3, .2, .1])
    if how == "hiss":
        a = a + rng.normal(size=len(a)) * 10 ** (rng.uniform(-66, -40) / 20)
    elif how == "phone":
        f = np.fft.rfftfreq(len(a), 1 / SR)
        a = np.fft.irfft(np.fft.rfft(a) / (1 + np.exp(np.clip((f - rng.uniform(3300, 3800)) / 60, -50, 50))), len(a))
        a = np.round(a * 2000) / 2000 + rng.normal(size=len(a)) * 10 ** (rng.uniform(-70, -45) / 20)
    elif how == "hum":
        a = a + np.sin(2 * np.pi * 50 * np.arange(len(a)) / SR) * 10 ** (rng.uniform(-52, -40) / 20)
    return a.astype(np.float32)


def random_clone(rng, dur=3.0, env=None) -> np.ndarray:
    """A made-up vocoder. The test feed's unseen clone (background noise switched off in the pauses) is never made."""
    spec = dict(tremor=float(np.exp(rng.uniform(np.log(0.0008), np.log(0.0085)))), shimmer=rng.uniform(0.0, 0.05),
                cutoff=rng.uniform(4600, 7800), floor_db=rng.uniform(-88, -40))
    return make_voice(rng, "custom", dur, env=env, spec=spec)[0]


def insert_clone(rng, real, clone, seconds) -> tuple[np.ndarray, tuple]:
    """A genuine recording with one stretch replaced by a cloned voice (10 ms cross-fades). Returns (wave, (from, to) s)."""
    n = int(seconds * SR)
    a = int(rng.integers(0, len(real) - n + 1))
    w = np.zeros(len(real))
    w[a:a + n] = 1
    w = np.convolve(w, np.ones(160) / 160, "same")
    return (real * (1 - w) + clone[:len(real)] * w).astype(np.float32), (a / SR, (a + n) / SR)


def bank_voice(rng) -> tuple[np.ndarray, str, tuple | None]:
    """(wave, kind, the cloned stretch if only a part is cloned) for training the voice model."""
    k = str(rng.choice(["real", "real_phone", "clone_v1", "clone", "insert"], p=[.32, .18, .1, .25, .15]))
    a, env = make_voice(rng, "real" if k in ("clone", "insert") else k)
    bad = None
    if k == "clone":
        a = random_clone(rng)
    elif k == "insert":
        a, bad = insert_clone(rng, a, random_clone(rng, env=env), rng.uniform(.8, 2.0))
    return everyday_sound(rng, a), k, bad


# ------------------------------------------------------------------------------------------------ videos
def insert_clip(rng, frames, other, length) -> tuple[np.ndarray, tuple]:
    """Another clip cut into this one (a news report, a top-10 list, an ordinary edit)."""
    a = int(rng.integers(0, len(frames) - length + 1))
    out = frames.copy()
    out[a:a + length] = other[a:a + length]
    return out, (a, a + length)


def narrated(rng) -> tuple[np.ndarray, np.ndarray]:
    """Genuine footage under a genuine voice that is not the person on screen (news, documentaries, commentary)."""
    f, _, _ = make_video(rng, rng.choice(["real", "real", "real_lowq", "real_crossfade"]))
    if rng.random() < 0.4:
        f, _ = insert_clip(rng, f, make_video(rng, "real")[0], int(rng.integers(10, 70)))
    return f, make_voice(rng, "real", 4.0)[0]


def bank_video(rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(frames, sound, which frames are manipulated, kind) for training the section model."""
    kind = rng.choice(["real", "real_lowq", "real_crossfade", "real_cut", "real_narrated", "lipsync", "faceswap", "frozen", "insert"],
                      p=[.16, .10, .06, .10, .10, .16, .16, .08, .08])
    bad = np.zeros(100, bool)
    if kind in ("real", "real_lowq", "real_crossfade"):
        f, a, _ = make_video(rng, kind)
    elif kind == "real_narrated":
        f, a = narrated(rng)
    elif kind in ("real_cut", "insert"):
        f, a, _ = make_video(rng, "real")
        L = int(rng.integers(10, 70))
        f, (i, j) = insert_clip(rng, f, make_video(rng, "real" if kind == "real_cut" else rng.choice(["faceswap", "lipsync"]))[0], L)
        bad[i:j] = kind == "insert"
    else:
        L = int(rng.integers(10, 101))
        i = int(rng.integers(0, 101 - L))
        # "frozen" = grain that stops moving. Whole clips made that way are the unseen "fullsynth" family: never used.
        L = min(L, 60) if kind == "frozen" else L
        f, a, _ = make_video(rng, "fullsynth" if kind == "frozen" else kind, span=(i, i + L))
        bad[i:i + L] = True
    if rng.random() < 0.35:                              # re-encoded on the way
        from .common import jpeg_roundtrip_u8
        q = int(rng.integers(45, 85))
        f = np.stack([jpeg_roundtrip_u8(x, q) for x in f])
    return f, a, bad, str(kind)


# ------------------------------------------------------------------------------------------------ testing only
def held_out_fake(rng, family: str) -> np.ndarray:
    """Generator families no detector is trained or calibrated on."""
    if family == "H1_two_stage":                          # upsampled twice, denoised in between
        img = resize(blur(resize(scene(rng, 48), 90, Image.BICUBIC), 0.6), IMG, Image.BILINEAR)
        img = img + rng.normal(0, rng.uniform(0.005, 0.012), img.shape)
    elif family == "H2_camera_mimic":                      # adds textbook sensor noise to a full-resolution render
        img = blur(scene(rng, IMG), rng.uniform(0.4, 0.7))
        img = img + rng.normal(size=img.shape) * np.sqrt(rng.uniform(4e-4, 1.2e-3) * np.clip(img, 0, 1) + 3e-5)
    elif family == "H3_patchwise":                         # decoded in 16-pixel patches with slightly different grain
        img = blur(scene(rng, IMG), 0.5)
        s = np.kron(rng.uniform(0.003, 0.018, (8, 8)), np.ones((16, 16)))[..., None]
        img = img + rng.normal(size=img.shape) * s
    elif family == "H4_median":                            # posterised, median-like smoothing, no grain
        img = resize(np.round(scene(rng, IMG) * 40) / 40, 116, Image.LANCZOS)
        img = resize(img, IMG, Image.LANCZOS)
    else:
        raise ValueError(family)
    return jpeg_roundtrip(np.clip(img, 0, 1), rng.integers(82, 96))


HELD_OUT = ("H1_two_stage", "H2_camera_mimic", "H3_patchwise", "H4_median")

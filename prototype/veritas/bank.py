"""Builds the training banks of the media detectors and fits them. Everything is simulated, with its own random seeds:
nothing here is shared with any feed. Slow (about an hour on six cores), so every part is kept in the cache folder.
"""
from __future__ import annotations

import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .fakebank import BANK, bank_picture, bank_video, bank_voice, everyday_sound, insert_clip, narrated, reshare
from .feedsim import make_video, make_voice
from .imagemodel import BANK_JOBS, BANK_SEED, N_SCAN, ImageModel
from .imagemodel import features as picture_features
from .sections import VideoModel, VoiceModel, training_rows, video_windows, voice_windows
from .tools import audio_forensics, image_forensics, video_forensics

BANK_VERSION = "b1"                                   # change it when a measurement or the bank itself changes
KINDS = [k for k, w in BANK.items() for _ in range(w)]
VOICE_JOBS, VIDEO_JOBS = 150, 220                     # 40 voice notes / 12 clips per part
# extra parts, genuine only and never trained on, to set the limits: about 2,900 pictures, 3,000 voices, 1,000 clips
CHECK_JOBS = dict(image=90, audio=75, video=84)


def _basic(im):
    b = image_forensics(im).features
    v, prof = picture_features(im, b)
    return v.astype(np.float32), len(b) + len(prof) + N_SCAN


def picture_part(job):
    r = np.random.default_rng([BANK_SEED + job, 2])
    X, y = [], []
    for k in KINDS:
        im = bank_picture(r, k)
        for copy in (im, reshare(r, im)):
            v, n = _basic(copy)
            X.append(v)
            y.append("real" not in k)
    return np.stack(X), np.array(y, bool), n


def genuine_part(job):
    """Genuine pictures only, for the limits."""
    r = np.random.default_rng([BANK_SEED + 90000 + job, 3])
    X = []
    for k in ["real"] * 6 + ["real_denoised"] * 3 + ["real_heavy"] * 2 + ["random_real"] * 5:
        im = bank_picture(r, k)
        X += [_basic(im)[0], _basic(reshare(r, im))[0]]
    return np.stack(X)


def genuine_voice_part(job):
    """Half as recorded, half after an ordinary journey (hiss, hum, phone); voice notes and video sound tracks."""
    r = np.random.default_rng([690000, job])
    out = []
    for i in range(40):
        a = make_voice(r, "real_phone" if i % 5 == 4 else "real", 4.0 if i % 4 < 2 else 3.0)[0]
        out.append(voice_windows(**audio_forensics(everyday_sound(r, a) if i % 2 else a).signals))
    return out


def genuine_video_part(job):
    r = np.random.default_rng([590000, job])
    out = []
    for i in range(12):
        if i % 6 == 5:
            f, a = narrated(r)
        else:
            f, a, _ = make_video(r, ("real", "real", "real_lowq", "real_crossfade")[i % 4])
        if i % 6 == 0:                                                # an ordinary cut to another scene
            f, _ = insert_clip(r, f, make_video(r, "real")[0], int(r.integers(10, 70)))
        out.append(video_windows(video_forensics(f, a).signals))
    return out


def voice_part(job):
    r = np.random.default_rng([600000, job])
    out = []
    for _ in range(40):
        a, k, bad = bank_voice(r)
        out.append((k,) + voice_windows(**audio_forensics(a).signals) + (bad,))
    return out


def video_part(job):
    r = np.random.default_rng([500000, job])
    out = []
    for _ in range(12):
        f, a, bad, k = bank_video(r)
        out.append((k,) + video_windows(video_forensics(f, a).signals) + (bad,))
    return out


def _kept(args):
    """Compute one part, or read it back if it was computed before."""
    folder, make, job = args
    warnings.filterwarnings("ignore")
    path = os.path.join(folder, f"{make.__name__}_{job:04d}.{BANK_VERSION}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    part = make(job)
    with open(path + ".part", "wb") as fh:
        pickle.dump(part, fh, protocol=5)
    os.replace(path + ".part", path)
    return part


def _all(cache, make, jobs, workers):
    folder = os.path.join(cache, "bank")
    os.makedirs(folder, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_kept, [(folder, make, j) for j in range(jobs)], chunksize=2))


def _section_model(model, items, genuine, seconds, say, name):
    X, y = training_rows(items, seconds)
    say(f"  {name}: {len(X)} sections, limits from {len(genuine)} genuine files")
    m = model.fit(X, y, X.shape[1]).set_zero(genuine)
    return m, np.sort([float(m.judge(*g).max()) for g in genuine])


def train(cache: str, workers: int = 6, say=print):
    """(picture model, voice model, video model, highest scores of genuine media nobody trained on)"""
    t0 = time.time()
    parts = _all(cache, picture_part, BANK_JOBS, workers)
    X, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]).astype(float)
    k = parts[0][2]
    del parts
    say(f"  picture bank: {len(y)} pictures ({time.time() - t0:.0f}s)")
    image = ImageModel().fit(X, y, k)
    genuine = {"image": np.sort(image.scores(np.concatenate(_all(cache, genuine_part, CHECK_JOBS["image"], workers)))[0])}
    voice, genuine["audio"] = _section_model(VoiceModel(), sum(_all(cache, voice_part, VOICE_JOBS, workers), []),
                                             sum(_all(cache, genuine_voice_part, CHECK_JOBS["audio"], workers), []), 0.01, say, "voice")
    video, genuine["video"] = _section_model(VideoModel(), sum(_all(cache, video_part, VIDEO_JOBS, workers), []),
                                             sum(_all(cache, genuine_video_part, CHECK_JOBS["video"], workers), []), 1, say, "video")
    say(f"  detectors trained in {time.time() - t0:.0f}s")
    return image, voice, video, genuine


if __name__ == "__main__":                            # fill the cache only: python -m veritas.bank <cache folder> [workers]
    import sys
    for make, jobs in ((voice_part, VOICE_JOBS), (video_part, VIDEO_JOBS), (genuine_part, CHECK_JOBS["image"]),
                       (genuine_voice_part, CHECK_JOBS["audio"]), (genuine_video_part, CHECK_JOBS["video"]), (picture_part, BANK_JOBS)):
        t = time.time()
        _all(sys.argv[1], make, jobs, int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        print(make.__name__, f"{time.time() - t:.0f}s", flush=True)

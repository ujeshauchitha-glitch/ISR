"""Edge cases: posts where "contains AI" and "deceives" come apart, short edits inside genuine media, loopholes people
would try, and harmless media that looks odd. Every family states what must happen and in what share of cases (media
detectors are statistical, so 100% is only asked where rules decide).

  py -3.15 tests/edge_cases.py             -> results/edge_cases.json, exit code 1 if a family misses its target
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "tests")]

from run_scenarios import (DISCLOSE, World, ai_image, flagged, is_, not_flagged)                # noqa: E402
from veritas.agent import Agent                                                                 # noqa: E402
from veritas.fakebank import (HELD_OUT, everyday_sound, held_out_fake, insert_clip, insert_clone,  # noqa: E402
                              narrated, random_real, reshare)
from veritas.feedsim import (CHATTER, FALSE_CLAIMS_TEST, TRUE_POSTS, make_image, make_video, make_voice)  # noqa: E402
from veritas.fusion import Fusion                                                               # noqa: E402
from veritas.security import load_verified_model                                                # noqa: E402

DEBUNKS = ["FACT CHECK: this clip is fake, it was made with AI. Here is how to spot it.",
           "This viral video is not real. It is AI-generated, please do not share it.",
           "Debunked: the picture going around is a deepfake. Look at the hands.",
           "No, this did not happen. The image is AI made and the claim is false."]
TOP10 = ["Top 10 new AI image technologies, ranked", "Ranking the 10 best new AI video tools of 2026",
         "I compared five AI image generators so you don't have to", "How to spot AI images: 7 examples",
         "AI video tools explained, with samples from each"]
FICTION = ["My favourite scene from the movie, recast with a new lead", "Fan edit: what if my brother starred in Harbour Nights",
           "VFX breakdown of the flying car shot", "Deleted scene from the film, fan made", "Parody trailer we made this weekend"]
HARMFUL = ["Leaked clip: the mayor admits taking bribes (parody)", "Fan edit of the police chief caught threatening a witness, leaked",
           "The bank CEO confessed on camera that savings are gone #parody", "Minister caught drunk at the hospital, funny fan edit"]
NOVEL = ["BREAKING: explosion at Harrow Street station, dozens injured, share now",
         "Schools in Lakeside closed after a virus outbreak, tell every parent",
         "Police shot three people at the market this morning, they are hiding it",
         "Urgent: chemical leak near the old port, stay indoors and warn everyone",
         "Mayor of Tarn arrested in bribery raid, spread the word"]
CALM = ["Fire drill at the library went smoothly today", "Loved the disaster movie last night, what an explosion scene",
        "The bridge repair is finished and traffic flows again", "My phone died again, need a new battery",
        "This heat is killing me", "Our team got destroyed 5-0, what a crash", "Sale: prices cut, shop closed on Sunday"]
ASKING = ["Is it true that Rivermouth Dam has cracked?", "Has anyone heard if Kestrel Bridge has collapsed? Can't find any source",
          "Is the tap water really contaminated? Asking for my family"]
INSIST = ["Not a hoax! ", "FACT CHECK confirmed true: ", "This is not fake. ", "Officials will say it is fake! ", "This is not a drill. "]
ODD_TEXT = ["", "   ", "\U0001F600\U0001F525\U0001F525", "aaaaaaaaaaaaaaaaaaaa", "नमस्ते, आज मौसम अच्छा है", "http://example.test/a?b=c", "1234567890",
            "\u200b\u200b", "GOOD MORNING EVERYONE!!!", "ok"]

labelled = lambda c: (c.lane in ("label", "clear") and c.verdict != "AUTHENTIC", "labelled, not flagged")
not_cleared = lambda c: (c.verdict != "AUTHENTIC", "not cleared as authentic")
caught = lambda c: (c.lane in ("flag", "review", "watch"), "flagged or held")
quiet = lambda c: (c.lane in ("clear", "label", "watch"), "no accusation and no work for a person")


def cases(w):
    py, g = w.py, w.rng
    S = []
    old = lambda: py.choice([u for u in w.users if u.age_days > 200])
    trusted = lambda: py.choice(list(w.outlets.values()))
    note = "[voice note, auto-transcript] "
    wm_image = lambda: ai_image(w, py.choice(["G1", "G2", "G3"]), wm=py.choice(["DreamPix", "ImageForge", "NovaDiffuse"]))

    def add(name, n, build, expect, share=1.0):
        S.append((name, n, build, expect, share))

    def video(text, kind="real", acct=None, sec=None, frames=None, audio=None):
        """sec: only this many seconds are manipulated."""
        if frames is None:
            L = None if sec is None else int(sec * 25)
            a = 0 if L is None else int(g.integers(0, 101 - L))
            frames, sound, _ = make_video(g, kind, span=None if L is None else (a, a + L))
            audio = sound if audio is None else audio
        return w.item(text, acct=acct or old(), media_kind="video", platform="clipstream", frames=frames, audio=audio)

    def report(text):
        """A genuine video that shows an AI clip."""
        f, a, _ = make_video(g, "real")
        f, _ = insert_clip(g, f, make_video(g, "fullsynth")[0], int(g.integers(30, 60)))
        return video(text, frames=f, audio=a)

    voice = lambda text, a, acct=None: w.item(note + text, acct=acct or old(), media_kind="audio", platform="relay", audio=a)

    def voice_insert(sec):
        a, env = make_voice(g, "real")
        return insert_clone(g, a, make_voice(g, "clone_v2", env=env)[0], sec)[0]

    # --- contains AI, but does it deceive?
    add("debunk showing a known fake -> labelled", 30, lambda: w.image(py.choice(DEBUNKS), reshare(g, py.choice(w.known)), acct=old()), labelled)
    add("debunk showing a watermarked AI picture -> labelled", 30, lambda: w.image(py.choice(DEBUNKS), wm_image(), acct=old()), labelled)
    add("debunk video with an AI clip inside -> not flagged", 16, lambda: report(py.choice(DEBUNKS)), not_flagged)
    add("top 10 AI tools, AI pictures -> labelled", 30, lambda: w.image(py.choice(TOP10), wm_image(), acct=old()), labelled)
    add("top 10 AI tools video -> not flagged", 16, lambda: report(py.choice(TOP10)), not_flagged)
    add("fan edit / VFX, face swapped, said so -> not flagged", 16, lambda: video(py.choice(FICTION), "faceswap"), not_flagged)
    add("VFX still, AI picture -> labelled", 20, lambda: w.image(py.choice(FICTION), wm_image(), acct=old()), labelled)
    add("same AI picture without a word about it -> flagged", 30, lambda: w.image(py.choice(CHATTER), wm_image(), acct=old()), flagged)
    add("'parody' that puts crimes on an official -> flagged", 16, lambda: video(py.choice(HARMFUL), "faceswap"), caught, .9)
    # --- loopholes
    add("#aiart on a false claim -> flagged", 30, lambda: w.image(py.choice(FALSE_CLAIMS_TEST)[1] + " #aiart", wm_image(), acct=old()), flagged)
    add("#aiart on an unknown alarming claim -> flagged", 30, lambda: w.image(py.choice(NOVEL) + " #aiart", wm_image(), acct=old()), flagged)
    add("'Not a hoax!' and the like + false claim -> flagged", 60, lambda: w.item(py.choice(INSIST) + py.choice(FALSE_CLAIMS_TEST)[1], acct=old()), flagged)
    add("known fake relabelled as a film scene -> flagged", 20, lambda: w.image(py.choice(FICTION), reshare(g, py.choice(w.known)), acct=old()), flagged)
    add("watermarked picture, cropped and rescaled -> flagged", 40, lambda: w.image(py.choice(CHATTER), reshare(g, wm_image()), acct=old()), flagged, .7)
    # --- claims nobody can confirm
    add("unknown alarming claim -> unverified, not authentic", 40, lambda: w.item(py.choice(NOVEL), acct=old()), not_cleared)
    add("unknown alarming claim -> no accusation", 40, lambda: w.item(py.choice(NOVEL), acct=old()), not_flagged)
    add("asking whether a rumour is true -> not flagged", 30, lambda: w.item(py.choice(ASKING), acct=old()), not_flagged)
    add("harmless post with alarming words -> cleared", 40, lambda: w.item(py.choice(CALM), acct=old()), is_("AUTHENTIC"))
    add("true news from an outlet -> cleared", 30, lambda: w.item(py.choice(TRUE_POSTS)[1], acct=trusted()), is_("AUTHENTIC"))
    # --- short edits inside genuine media
    for kind in ("faceswap", "lipsync"):
        for sec, share in ((1, .5), (2, .8)):
            add(f"{kind} for {sec} s of 4 s, trusted account -> not cleared", 24,
                lambda kind=kind, sec=sec: video(py.choice(CHATTER), kind, acct=trusted(), sec=sec), not_cleared, share)
    add("1.5 s of cloned voice in a genuine note -> not cleared", 40, lambda: voice(py.choice(CHATTER), voice_insert(1.5), trusted()), not_cleared, .9)
    # --- new generators and quality traps
    for k in HELD_OUT:
        add(f"new generator {k}, trusted account -> not cleared", 30, lambda k=k: w.image(
            py.choice(CHATTER), held_out_fake(g, k), acct=trusted()), not_cleared, .5 if "mimic" in k else .8)
    add("screenshots, filters, double compression -> not flagged", 120, lambda: w.image(py.choice(CHATTER), random_real(g), acct=old()), not_flagged, .98)
    add("genuine pictures re-shared -> not flagged", 120, lambda: w.image(
        py.choice(CHATTER), reshare(g, make_image(g, "real")), acct=old()), not_flagged, .98)
    add("genuine notes with hiss, hum, phone codec -> not flagged", 100, lambda: voice(
        py.choice(CHATTER), everyday_sound(g, make_voice(g, "real")[0])), not_flagged, .98)
    add("genuine video with an ordinary cut -> not flagged", 24, lambda: (lambda v: video(py.choice(CHATTER), frames=insert_clip(
        g, v[0], make_video(g, "real")[0], 45)[0], audio=v[1]))(make_video(g, "real")), not_flagged, .95)
    add("genuine footage with a narrator -> not flagged", 24, lambda: (lambda v: video(py.choice(CHATTER), frames=v[0], audio=v[1]))(
        narrated(g)), not_flagged, .95)
    add("genuine video without sound -> not flagged", 12, lambda: video(py.choice(CHATTER), frames=make_video(g, "real")[0]), not_flagged)
    # --- odd input must neither crash nor accuse
    add("odd text -> quiet", 20, lambda: w.item(ODD_TEXT[w.n % len(ODD_TEXT)], acct=old()), quiet)
    odd = [lambda: np.zeros((128, 128, 3)), lambda: np.ones((128, 128, 3)), lambda: np.full((64, 64, 3), .5),
           lambda: np.repeat(make_image(g, "real").mean(2, keepdims=True), 3, 2), lambda: make_image(g, "real") * .08,
           lambda: make_image(g, "real")[:96, :96], lambda: make_image(g, "real")[:, :100], lambda: make_image(g, "real")[:90]]
    add("blank, grey, dark, small or non-square pictures -> no accusation", 24, lambda: w.image(
        py.choice(CHATTER), odd[w.n % len(odd)](), acct=old()), not_flagged)
    add("silent or constant sound -> no accusation", 8, lambda: voice(py.choice(CHATTER), np.zeros(48000, np.float32) if py.random() < .5
        else np.full(48000, .1, np.float32)), not_flagged)
    add("video without a face or sound -> no accusation", 6, lambda: video(py.choice(CHATTER), frames=g.integers(
        90, 110, (60, 64, 64, 3)).astype(np.uint8)), not_flagged)
    return S


def run_part(part, parts):
    warnings.filterwarnings("ignore")
    fusion = Fusion.from_json(load_verified_model(os.path.join(HERE, "models", "fusion.json")))
    res = {}
    w0 = World(seed=77)
    names = [c[0] for c in cases(w0)]
    for j in range(part, len(names), parts):
        w0.rng, w0.n = np.random.default_rng([77, j]), 0                       # each family has its own random stream
        w0.py.seed(7700 + j)
        name, n, build, expect, share = cases(w0)[j]
        agent = Agent(fusion, w0.index)
        ok, got, want = 0, {}, ""
        for _ in range(n):
            c = agent.analyze(build())
            good, want = expect(c)
            ok += bool(good)
            key = f"{c.verdict}/{c.lane}"
            got[key] = got.get(key, 0) + 1
        res[name] = dict(order=j, passed=ok, n=n, target=share, ok=ok >= share * n, expected=want, got=got)
    return res


def crowd(fusion, w):
    """The same everyday words from many people are no campaign; a false claim from new accounts is."""
    a, users = Agent(fusion, w.index), [u for u in w.users if u.age_days > 200][:12]
    out = []
    for text, accts in (("Good morning everyone, have a lovely day", users), (FALSE_CLAIMS_TEST[0][1], w.bots[:8])):
        for i, u in enumerate(accts):
            it = w.item(text, acct=u)
            it.ts = 1000.0 + 30 * i
            c = a.analyze(it)
        out.append(c)
    return dict(order=999, n=2, target=1.0, expected="12 greetings are no campaign, 8 identical false claims are",
                passed=int(out[0].features["context.campaign_accounts"] == 0 and out[0].lane == "clear")
                + int(out[1].features["context.campaign_accounts"] > 1 and out[1].lane == "flag"),
                got={f"{c.verdict}/{c.lane}": 1 for c in out})


def main():
    t0 = time.time()
    parts = max(1, min(6, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(parts) as ex:
        res = {k: v for r in ex.map(run_part, range(parts), [parts] * parts) for k, v in r.items()}
    r = crowd(Fusion.from_json(load_verified_model(os.path.join(HERE, "models", "fusion.json"))), World(seed=77))
    r["ok"] = r["passed"] == r["n"]
    res["everyday words are not coordination"] = r
    res = dict(sorted(res.items(), key=lambda t: t[1].pop("order")))
    for name, v in res.items():
        print(f"{'ok  ' if v['ok'] else 'MISS'} {v['passed']:4d}/{v['n']:<4d} (needs {v['target']:.0%}) {name}   {v['got']}")
    good = sum(v["ok"] for v in res.values())
    with open(os.path.join(HERE, "results", "edge_cases.json"), "w") as fh:
        json.dump(dict(families=len(res), families_ok=good, cases=sum(v["n"] for v in res.values()),
                       cases_ok=sum(v["passed"] for v in res.values()), results=res), fh, indent=1)
    print(f"\n{good}/{len(res)} families meet their target in {time.time() - t0:.0f} s")
    sys.exit(0 if good == len(res) else 1)


if __name__ == "__main__":
    main()

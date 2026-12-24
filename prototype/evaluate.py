"""Train, calibrate and evaluate VERITAS on simulated feeds.

  train feed  (seed 11): fits the per-modality fusion models
  calib feed  (seed 22): conformal calibration (abstention threshold)
  test feeds  (seeds 401-403): fresh feeds incl. UNSEEN fake families (G3 images,
                         voice clone v2, fully synthetic video, new false claims)

Writes models/fusion.json and results/metrics.json + results/report.md.
Usage:  py -3 evaluate.py [--n-train 1000 --n-calib 1500 --n-test 1000]
"""
from __future__ import annotations

import argparse
import hashlib
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import json
import os
import pickle
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import PIL

from veritas.agent import Agent
from veritas.security import sign_model
from veritas.agent import message_of
from veritas.bank import BANK_VERSION, train
from veritas.feedsim import generate_feed
from veritas.fusion import MODALITY_GROUPS, NOVELTY_P, Fusion, feature_names, modality, unexplained

HERE = os.path.dirname(os.path.abspath(__file__))
UNSEEN = {"G3", "clone_v2", "fullsynth"}
CACHE = os.environ.get("VERITAS_CACHE") or os.path.join(HERE, "cache")
FEATURE_VERSION = "v11"
WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> list[float]:
    """Exact binomial interval (valid at k = 0, unlike a bootstrap). Bisection on the binomial tail."""
    import math
    if n == 0:
        return [0.0, 1.0]
    a = (1 - conf) / 2

    def cdf(kk, p):     # P(X <= kk)
        if p <= 0:
            return 1.0
        if p >= 1:
            return 0.0 if kk < n else 1.0
        return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                            + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(kk + 1))

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: cdf(k - 1, p) > 1 - a)
    upper = 1.0 if k == n else solve(lambda p: cdf(k, p) > a)
    return [lower, upper]


def _sim_key() -> str:
    """Fingerprint of the code that makes the simulated data: saved data is used only while this is unchanged."""
    h = hashlib.sha256(f"{np.__version__} {PIL.__version__}".encode())
    for f in ("feedsim.py", "common.py", "localhash.py", "fastsearch.py"):
        with open(os.path.join(HERE, "veritas", f), "rb") as fh:
            h.update(fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def saved(name: str, make):
    """Simulating media takes far longer than checking it, so the result is kept in the cache folder. Files from an
    older simulator are replaced. (Our own pickles only: never point the cache folder at files from someone else.)"""
    folder = os.path.join(CACHE, "sim")
    path = os.path.join(folder, f"{name}.{_sim_key()}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    data = make()
    os.makedirs(folder, exist_ok=True)
    with open(path + ".part", "wb") as fh:
        pickle.dump(data, fh, protocol=5)
    os.replace(path + ".part", path)
    for f in os.listdir(folder):
        if f.startswith(name + ".") and f != os.path.basename(path):
            os.remove(os.path.join(folder, f))
    return data


def detectors(cache=True):
    """The learned media detectors, trained on the bank in veritas/bank.py (which no feed shares anything with)."""
    path = os.path.join(CACHE, f"detectors_{FEATURE_VERSION}_{BANK_VERSION}.pkl")
    if cache and os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    found = train(CACHE, WORKERS)
    with open(path, "wb") as fh:
        pickle.dump(found, fh)
    return found


def _one(ag, it):
    """Every tool on one post (no early exit)."""
    feats, trace, results = ag.run_tools_all(it)
    return dict(id=it.id, modality=modality(it), features=feats, message=message_of(results), platform=it.platform,
                 label=int(it.truth["label"] == "fake"), truth=it.truth["label"], type=it.truth["type"],
                 wm=it.truth.get("wm"), camera=it.truth.get("camera"), vis_mark=it.truth.get("vis_mark"),
                 iptc=bool(it.truth.get("iptc")) or (it.meta or {}).get("DigitalSourceType", "").endswith("AlgorithmicMedia"),
                 gen_sw=bool((it.meta or {}).get("Software")))


def _make_feed(args):
    seed, n, split = args
    saved(f"feed_{seed}_{n}_{split}", lambda: generate_feed(seed, n, split))


def _rows_part(args):
    """One modality of one feed. The rest of the feed still passes through memory, so coordination is seen the same way."""
    seed, n, split, mods, found = args
    warnings.filterwarnings("ignore")
    items, index = saved(f"feed_{seed}_{n}_{split}", lambda: generate_feed(seed, n, split))
    ag = Agent(Fusion().set_detectors(*found), index)
    rows = []
    for k, it in enumerate(items):
        if modality(it) in mods:
            rows.append((k, _one(ag, it)))
        ag.memory.add(it)
    return rows


def feed_rows(ex, name, seed, n, split, found, cache=True):
    path = os.path.join(CACHE, f"{name}_{seed}_{n}_{FEATURE_VERSION}.pkl")
    if cache and os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    parts = ex.map(_rows_part, [(seed, n, split, m, found) for m in (("video",), ("image",), ("audio", "text"))])
    rows = [r for _, r in sorted((x for p in parts for x in p), key=lambda t: t[0])]
    with open(path, "wb") as fh:
        pickle.dump(rows, fh)
    return rows


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def binary_metrics(y, flag, abstain=None):
    y, flag = np.asarray(y), np.asarray(flag)
    tp = int(((flag == 1) & (y == 1)).sum()); fp = int(((flag == 1) & (y == 0)).sum())
    fn = int(((flag == 0) & (y == 1)).sum()); tn = int(((flag == 0) & (y == 0)).sum())
    out = dict(tp=tp, fp=fp, fn=fn, tn=tn,
               precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
               fpr=fp / max(fp + tn, 1))
    out["f1"] = 2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-9)
    if abstain is not None:
        out["abstain_rate"] = float(np.mean(abstain))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-calib", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--test-seeds", default="401,402,403", help="fresh feeds, not used for any decision while building")
    a = ap.parse_args()
    print("Extracting features (cached after first run)...")
    os.makedirs(CACHE, exist_ok=True)
    found = detectors()
    seeds = [int(s) for s in a.test_seeds.split(",")]
    feeds = [("train", 11, a.n_train, "train"), ("calib", 22, a.n_calib, "calib")] + [("test", s, a.n_test, "test") for s in seeds]
    with ProcessPoolExecutor(WORKERS) as ex:                # feeds and media types are independent
        list(ex.map(_make_feed, [f[1:] for f in feeds]))
        tr, ca, *te = (feed_rows(ex, *f, found) for f in feeds)
    te_rows = sum(te, [])

    fusion = Fusion().set_detectors(*found).fit(tr).calibrate(ca)
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    blob = fusion.to_json()
    with open(os.path.join(HERE, "models", "fusion.json"), "w") as fh:
        fh.write(blob)
    with open(os.path.join(HERE, "models", "fusion.json.sig"), "w") as fh:   # integrity: demo refuses a tampered model
        fh.write(sign_model(blob))

    # ---- full agent pass on the fresh test feed (rules + conformal + explanations)
    final, first, order, rechecks, took = {}, {}, [], 0, defaultdict(list)
    for seed in seeds:
        items, index = saved(f"feed_{seed}_{a.n_test}_test", lambda: generate_feed(seed, a.n_test, "test"))
        agent = Agent(fusion, index)
        for it in items:
            t0 = time.perf_counter()
            c = agent.analyze(it)
            took[modality(it)].append((time.perf_counter() - t0) * 1000)
            final[it.id] = first[it.id] = c
            order.append(it.id)
            for u in agent.updates:             # watched posts re-scored when copies appeared
                final[u.item.id] = u
                rechecks += 1
            agent.updates = []
    cases = [final[i] for i in order]
    y = np.array([int(c.item.truth["label"] == "fake") for c in cases])
    flag = np.array([int(c.lane == "flag") for c in cases])
    review = np.array([int(c.lane == "review") for c in cases])
    watch = np.array([int(c.lane == "watch") for c in cases])
    label = np.array([int(c.lane == "label") for c in cases])
    p = np.array([c.p_fake for c in cases])
    decided = (review == 0) & (np.array([c.lane for c in cases]) != "watch")
    M = dict(n_test=len(cases), n_fake=int(y.sum()), test_seeds=seeds)
    M["milliseconds_per_post"] = {k: dict(median=round(float(np.median(v)), 1), p95=round(float(np.quantile(v, .95)), 1))
                                  for k, v in took.items()}
    M["per_feed"] = {str(s): dict(recall=f"{int(sum(f for f, c in zip(flag, cases) if c.item.truth['label'] == 'fake' and c.item.id.startswith(f'te{s}-')))}/"
                                         f"{sum(c.item.truth['label'] == 'fake' and c.item.id.startswith(f'te{s}-') for c in cases)}",
                                  false_alarms=int(sum(f for f, c in zip(flag, cases) if c.item.truth['label'] != 'fake'
                                                       and c.item.id.startswith(f'te{s}-')))) for s in seeds}
    M["agent"] = binary_metrics(y, flag, review)
    M["agent"]["auroc"] = auroc(y, p)
    M["agent"]["human_review_rate"] = float(review.mean())
    M["agent"]["watch_rate"] = float(watch.mean())
    M["agent"]["automatic_label_rate"] = float(label.mean())
    M["labels"] = dict(Counter(c.verdict for c in cases if c.lane == "label"))
    M["fakes_cleared_or_only_labelled"] = int(sum(c.lane in ("clear", "label") for c in cases if c.item.truth["label"] == "fake"))
    M["agent"]["human_review_rate_on_authentic"] = float(review[y == 0].mean())
    M["exact_ci95"] = dict(fpr=clopper_pearson(M["agent"]["fp"], M["agent"]["fp"] + M["agent"]["tn"]),
                           precision=clopper_pearson(M["agent"]["tp"], M["agent"]["tp"] + M["agent"]["fp"]),
                           recall=clopper_pearson(M["agent"]["tp"], M["agent"]["tp"] + M["agent"]["fn"]),
                           human_review=clopper_pearson(int(review.sum()), len(review)))
    # realistic prevalence: the test feed is ~1/3 fake; real feeds are mostly authentic
    M["human_review_at_2pct_fakes"] = float(0.98 * review[y == 0].mean() + 0.02 * review[y == 1].mean())
    first_lane = Counter(first[i].lane for i in order)
    M["watch_lane"] = dict(
        first_pass=dict(first_lane), rechecks=rechecks,
        left_in_watch=int(watch.sum()), fakes_left_in_watch=int(watch[y == 1].sum()),
        authentic_left_in_watch=int(watch[y == 0].sum()),
        resolved_by_recheck=dict(Counter(final[i].lane for i in order if first[i].lane == "watch")),
        human_review_without_watch_lane=float(np.mean([first[i].lane in ("review", "watch") for i in order])))
    res_empty = [c for c in cases if c.decision.get("resolved")]
    M["empty_set_resolution"] = dict(resolved=len(res_empty),
                                     cleared=int(sum(c.verdict == "AUTHENTIC" for c in res_empty)),
                                     cleared_but_fake=int(sum(c.verdict == "AUTHENTIC" and c.item.truth["label"] == "fake"
                                                              for c in res_empty)),
                                     flagged=int(sum(c.lane == "flag" for c in res_empty)),
                                     flagged_but_authentic=int(sum(c.lane == "flag" and c.item.truth["label"] != "fake"
                                                                   for c in res_empty)))
    M["agent_decided_only"] = binary_metrics(y[decided], flag[decided])
    M["review_lane_fake_share"] = float(y[review == 1].mean()) if review.any() else None
    # forced decision at p>=0.5 without abstention / agreement rule (baseline for false alarms)
    M["no_abstention_p05"] = binary_metrics(y, (p >= 0.5).astype(int))
    disc = [c for c in cases if c.item.truth["label"] == "disclosed"]
    M["disclosed_ai_correct"] = f"{sum(c.verdict == 'DISCLOSED_AI' for c in disc)}/{len(disc)}"
    M["disclosed_ai_flagged"] = int(sum(c.lane == "flag" for c in disc))

    # ---- cascade: where each post stopped, and the trusted-account attack (every fake gets the context an
    #      ordinary authentic post has: aged account, no contradiction, no campaign)
    stages = defaultdict(Counter)
    for c in cases:
        stages[modality(c.item)][c.decision.get("stage", "rejected")] += 1
    M["cascade"] = dict(stopped_at={k: dict(v) for k, v in stages.items()}, media_limits=fusion.media_limit)
    attack = {}
    for mod in ("image", "audio", "video"):
        real = [r for r in tr if r["modality"] == mod and not r["label"]]
        ctx = {n: float(np.median([r["features"].get(n, 0.0) for r in real])) for n in feature_names(mod, ["context"])}
        fk = [r for r in te_rows if r["modality"] == mod and r["label"]]
        full = [fusion.decide(mod, {**r["features"], **ctx})["verdict"] for r in fk]
        attack[mod] = dict(fakes=len(fk), flagged=int(sum(v in ("FAKE", "LIKELY_FAKE") for v in full)),
                           cleared=int(sum(v == "AUTHENTIC" for v in full)))
    M["trusted_account_attack"] = attack

    # ---- bootstrap 95% intervals (posts resampled with replacement)
    rs = np.random.default_rng(0)
    bs = defaultdict(list)
    for _ in range(2000):
        i = rs.integers(0, len(y), len(y))
        bm = binary_metrics(y[i], flag[i])
        for k in ("precision", "recall", "fpr"):
            bs[k].append(bm[k])
        bs["review"].append(review[i].mean())
    M["ci95"] = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in bs.items()}

    # ---- conformal coverage on the test feed, per class (Mondrian guarantee: real 97%, fake 90%)
    cov = defaultdict(list)
    for r in [r for r in te_rows if r["truth"] != "disclosed"]:   # on full-depth features: posts the cascade stopped early have no physics score
        lab = "fake" if r["label"] else "real"
        cov[lab].append(lab in fusion.decide(r["modality"], r["features"], r["message"])["prediction_set"])
    M["conformal_coverage"] = {k: dict(observed=float(np.mean(v)), n=len(v),
                                       target=1 - (fusion.alpha if k == "fake" else fusion.alpha_real))
                               for k, v in cov.items()}

    # ---- obvious signals
    by_id0 = {c.item.id: c for c in cases}
    vis = [r for r in te_rows if r.get("vis_mark")]
    nonvis = [r for r in te_rows if not r.get("vis_mark") and r["modality"] in ("image", "video")]
    tag = [r for r in te_rows if r.get("iptc") or r.get("gen_sw")]
    llm = [c for c in cases if c.features.get("context.llm_leftover")]
    M["obvious_signals"] = dict(
        visible_logos_found=f"{sum(r['features'].get('watermark.vis_mark', 0) for r in vis):.0f}/{len(vis)}",
        visible_logo_false_matches=int(sum(r["features"].get("watermark.vis_mark", 0) for r in nonvis)),
        max_logo_score_unmarked=float(max([r["features"].get("watermark.vis_ncc", 0) for r in nonvis], default=0)),
        logo_items_flagged_or_disclosed=f"{sum(by_id0[r['id']].lane == 'flag' or by_id0[r['id']].verdict == 'DISCLOSED_AI' for r in vis)}/{len(vis)}",
        ai_metadata_tags_found=f"{sum(r['features'].get('provenance.iptc_ai', 0) or r['features'].get('provenance.exif_gen_software', 0) for r in tag):.0f}/{len(tag)}",
        ai_metadata_items_flagged_or_disclosed=f"{sum(by_id0[r['id']].lane == 'flag' or by_id0[r['id']].verdict == 'DISCLOSED_AI' for r in tag)}/{len(tag)}",
        chatbot_leftovers_found=len(llm),
        chatbot_leftover_fakes_flagged=f"{sum(c.lane == 'flag' for c in llm if c.item.truth['label'] == 'fake')}/"
                                       f"{sum(c.item.truth['label'] == 'fake' for c in llm)}",
        chatbot_leftover_true_posts_flagged=f"{sum(c.lane == 'flag' for c in llm if c.item.truth['label'] != 'fake')}/"
                                            f"{sum(c.item.truth['label'] != 'fake' for c in llm)}")
    fs = [r for r in te_rows if r["type"] == "faceswap"]
    rv = [r for r in te_rows if r["modality"] == "video" and r["truth"] != "fake"]
    M["face_swap"] = dict(blended_frames_found=f"{sum(r['features'].get('video.ghost_frames', 0) >= 1 for r in fs)}/{len(fs)}",
                          false_blends_on_authentic_video=int(sum(r["features"].get("video.ghost_frames", 0) >= 1 for r in rv)),
                          flagged=f"{sum(by_id0[r['id']].lane == 'flag' for r in fs)}/{len(fs)}")

    # ---- new mechanisms, one by one
    by_id = {c.item.id: c for c in cases}
    rows_te = {r["id"]: r for r in te_rows}
    wm_items = [r for r in te_rows if r.get("wm")]
    no_wm = [r for r in te_rows if not r.get("wm") and r["modality"] != "text"]
    wz = lambda r: max(r["features"].get("watermark.img_z", 0), r["features"].get("watermark.audio_z", 0))
    M["watermark"] = dict(
        watermarked_items=len(wm_items),
        detected=int(sum(r["features"].get("watermark.detected", 0) for r in wm_items)),
        detected_direct_posts=f"{sum(r['features'].get('watermark.detected', 0) for r in wm_items if r['type'] != 'campaign'):.0f}/"
                              f"{sum(r['type'] != 'campaign' for r in wm_items)}",
        detected_after_crop_rescale_repost=f"{sum(r['features'].get('watermark.detected', 0) for r in wm_items if r['type'] == 'campaign'):.0f}/"
                                           f"{sum(r['type'] == 'campaign' for r in wm_items)}",
        false_matches_on_unwatermarked=int(sum(r["features"].get("watermark.detected", 0) for r in no_wm)),
        max_z_unwatermarked=float(max([wz(r) for r in no_wm], default=0)),
        min_z_detected=float(min([wz(r) for r in wm_items if r["features"].get("watermark.detected")], default=0)))
    cam_true = [r for r in te_rows if r.get("camera") and r["type"] != "impersonation"]
    imp = [r for r in te_rows if r["type"] == "impersonation"]
    other_img = [r for r in te_rows if r["modality"] == "image" and not r.get("camera")]
    M["camera_fingerprint"] = dict(
        newsroom_photos_matched=f"{sum(r['features'].get('camera.matched', 0) for r in cam_true):.0f}/{len(cam_true)}",
        reshared_newsroom_photos_matched=f"{sum(r['features'].get('camera.matched', 0) for r in cam_true if r['type'] == 'outlet_reshare'):.0f}/"
                                         f"{sum(r['type'] == 'outlet_reshare' for r in cam_true)}",
        impersonations_exposed=f"{sum(r['features'].get('camera.claim_mismatch', 0) for r in imp):.0f}/{len(imp)}",
        impersonations_flagged=f"{sum(by_id[r['id']].lane == 'flag' for r in imp)}/{len(imp)}",
        false_camera_matches=int(sum(r["features"].get("camera.matched", 0) for r in other_img)))
    obf = [c for c in cases if c.item.truth["label"] == "fake" and c.features.get("context.obfuscation", 0) > 0]
    clean = [c for c in cases if c.item.truth["label"] == "fake" and c.item.media_kind is None
             and c.features.get("context.obfuscation", 0) == 0]
    M["evasion"] = dict(obfuscated_fakes=len(obf), obfuscated_flagged=int(sum(c.lane == "flag" for c in obf)),
                        obfuscated_flag_or_review=int(sum(c.lane != "clear" for c in obf)),
                        clean_text_fakes_flagged=f"{sum(c.lane == 'flag' for c in clean)}/{len(clean)}")
    deb = [c for c in cases if c.item.truth["type"] == "debunk_post"]
    M["counter_speech"] = dict(debunk_posts=len(deb), flagged=int(sum(c.lane == "flag" for c in deb)),
                               reviewed=int(sum(c.lane == "review" for c in deb)))
    M["unexplained_media"] = int(sum(unexplained(c.decision) for c in cases if c.item.media_kind))
    nov_rule = [c for c in cases if (c.decision.get("rule") or "").startswith("physics unlike")]
    M["reality_model"] = dict(
        routed_to_review=len(nov_rule),
        of_which_fake=int(sum(c.item.truth["label"] == "fake" for c in nov_rule)),
        of_which_unseen_fake=int(sum(c.item.truth["type"] in UNSEEN and c.item.truth["label"] == "fake" for c in nov_rule)),
        authentic_media_marked_novel=f"{sum(c.decision['novelty_p'] < NOVELTY_P for c in cases if c.item.truth['label'] == 'real' and c.item.media_kind)}/"
                                     f"{sum(1 for c in cases if c.item.truth['label'] == 'real' and c.item.media_kind)}",
        unseen_fakes_marked_novel=f"{sum(c.decision['novelty_p'] < NOVELTY_P for c in cases if c.item.truth['type'] in UNSEEN and c.item.truth["label"] == "fake")}/"
                                  f"{sum(1 for c in cases if c.item.truth['type'] in UNSEEN and c.item.truth["label"] == "fake")}")
    st = [c for c in cases if c.decision.get("stress")]
    soft = [c for c in st if not c.decision["stress"]["survived"]]
    M["stress_test"] = dict(tested=len(st), softened=len(soft),
                            softened_real=int(sum(c.item.truth["label"] != "fake" for c in soft)),
                            softened_fake=int(sum(c.item.truth["label"] == "fake" for c in soft)))
    M["drift_monitor"] = agent.drift.status()
    M["drift_monitor"]["expected_from_calibration"] = fusion.expected

    # per modality / platform / fake type
    per = defaultdict(dict)
    for key, fn in (("modality", lambda c: modality(c.item)), ("platform", lambda c: c.item.platform)):
        for k in sorted({fn(c) for c in cases}):
            idx = [i for i, c in enumerate(cases) if fn(c) == k]
            per[key][k] = binary_metrics(y[idx], flag[idx], review[idx])
            per[key][k]["auroc"] = auroc(y[idx], p[idx])
            per[key][k]["n"] = len(idx)
    types = defaultdict(lambda: Counter())
    for c in cases:
        types[c.item.truth["type"]][c.lane] += 1
    review_mix = Counter((c.item.truth["type"], modality(c.item)) for c in cases if c.lane == "review")
    M["review_lane_contents"] = {f"{t} ({m})": n for (t, m), n in review_mix.most_common()}
    M["per"] = per
    M["by_type"] = {k: dict(v) for k, v in sorted(types.items())}
    seen_f = [i for i, c in enumerate(cases) if y[i] == 1 and c.item.truth["type"] not in UNSEEN]
    unseen_f = [i for i, c in enumerate(cases) if c.item.truth["type"] in UNSEEN and c.item.truth["label"] == "fake"]   # not honestly labelled AI art
    M["recall_seen_fake_types"] = float(flag[seen_f].mean())
    M["recall_unseen_fake_types"] = float(flag[unseen_f].mean()) if unseen_f else None
    M["flag_or_review_unseen"] = float((flag[unseen_f] | review[unseen_f]).mean()) if unseen_f else None
    M["flag_review_or_watch_unseen"] = float((flag[unseen_f] | review[unseen_f] | watch[unseen_f]).mean()) if unseen_f else None
    M["auroc_unseen_vs_all_real"] = auroc(np.r_[np.ones(len(unseen_f)), np.zeros((y == 0).sum())],
                                         np.r_[p[unseen_f], p[y == 0]])

    # proactivity: flagged before the first (simulated) human report
    lead = [c.lead_time_s for c in cases if c.lead_time_s is not None]
    M["proactivity"] = dict(fakes_flagged_before_first_report=f"{sum(l > 0 for l in lead)}/{int(y.sum())}",
                            median_lead_time_min=float(np.median(lead) / 60) if lead else None)
    # triage: how clean is the top of the queue?
    q = sorted([c for c in cases if c.lane == "flag"], key=lambda c: -c.priority)
    M["triage"] = {f"precision@{k}": float(np.mean([c.item.truth["label"] == "fake" for c in q[:k]]))
                   for k in (10, 25, 50) if len(q) >= k}
    hi_harm = [c for c in q[:25]]
    M["triage"]["top25_topics"] = dict(Counter(next((t["note"] for t in c.trace if t["tool"] == "context_check"
                                                     and t.get("note")), "general") for c in hi_harm))

    # ---- ablations: each evidence group alone vs the full stack (no rules, same LR)
    abl = {}
    for mod, groups in MODALITY_GROUPS.items():
        trm = [r for r in tr if r["modality"] == mod]
        tem = [r for r in te_rows if r["modality"] == mod]
        if len(trm) < 8 or not tem:
            continue
        yy = np.array([r["label"] for r in tem])
        res = {}
        for name, gs in [(g, [g]) for g in groups] + [("FULL STACK", groups)]:
            f = Fusion().fit(trm, {mod: gs})
            pp = f.proba_rows(tem, mod)
            bm = binary_metrics(yy, (pp >= 0.5).astype(int))
            res[name] = dict(auroc=round(auroc(yy, pp), 3), recall=round(bm["recall"], 3), fpr=round(bm["fpr"], 3))
        abl[mod] = res
    M["ablation"] = abl

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "metrics.json"), "w") as fh:
        json.dump(M, fh, indent=1, default=float)
    # sample explanations for the write-up
    samples = {}
    for c in sorted(q, key=lambda c: -c.priority)[:40]:
        t = c.item.truth["type"]
        if t not in samples:
            samples[t] = dict(id=c.item.id, verdict=c.verdict, platform=c.item.platform, text=c.item.text,
                              explanation=c.explanation, trace=c.trace)
    for c in cases:
        if c.verdict in ("UNCERTAIN", "DISCLOSED_AI", "AUTHENTIC") and f"{c.verdict}:{c.item.truth['type']}" not in samples \
                and len(samples) < 30:
            samples[f"{c.verdict}:{c.item.truth['type']}"] = dict(id=c.item.id, verdict=c.verdict, text=c.item.text,
                                                                 explanation=c.explanation)
    with open(os.path.join(HERE, "results", "sample_explanations.json"), "w", encoding="utf-8") as fh:
        json.dump(samples, fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in M.items() if k not in ("per", "ablation")}, indent=1, default=float))
    print("by_type", json.dumps(M["by_type"]))
    print("ablation", json.dumps(abl, indent=1))


if __name__ == "__main__":
    main()

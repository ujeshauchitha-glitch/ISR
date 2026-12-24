"""VERITAS agent: watch -> plan -> chain tools -> fuse -> explain -> triage.

The agent never waits for a report: a watcher polls every simulated platform and
pushes each new post through a planned, cheap-first tool chain.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .common import hmac_hex, jpeg_roundtrip, jpeg_roundtrip_u8
from .explain import explain
from .feedsim import FPS, SR
from .fusion import FLAGGED, Fusion, modality, unexplained
from .tools import (Memory, NothingToMeasure, silent, audio_forensics, camera_fingerprint, context_check, coordinated, image_forensics,
                    provenance_check, similarity_lookup, video_forensics, watermark_check, watermark_rescaled)

# Input limits: anything outside them is not analysed automatically (resource-exhaustion / malformed input).
LIMITS = dict(text_chars=4000, image_px=2048, audio_s=120, video_frames=1500, video_px=1024)


def _finite(group, features) -> dict:
    """A measurement that came out NaN/inf (e.g. a flat region) carries no evidence: treat it as missing."""
    return {f"{group}.{k}": v for k, v in features.items() if not isinstance(v, float) or math.isfinite(v)}


def squares(img) -> list:
    """The pixel checks work on squares. A wide or tall picture is covered by squares that overlap, none left out."""
    h, w = img.shape[:2]
    n = min(h, w)
    if h == w:
        return [img]
    k = math.ceil(max(h, w) / n)
    at = np.linspace(0, max(h, w) - n, k).astype(int)
    return [np.ascontiguousarray(img[a:a + n] if h > w else img[:, a:a + n]) for a in at]


# for pictures that need several squares: the one that shows most of this decides
SQUARE_BY = {"watermark_check": "img_z", "camera_fingerprint": "match_z", "image_forensics": "synth_score",
             "watermark_rescaled": "img_z"}


def message_of(results):
    return next((r.message for r in results if r.message is not None), None)


def guard(item) -> str | None:
    """Reject malformed or oversized input before any tool touches it."""
    if not isinstance(item.text, str) or len(item.text) > LIMITS["text_chars"]:
        return "text missing or longer than the analysis limit"
    if item.image is not None:
        a = item.image
        if a.ndim != 3 or a.shape[2] != 3 or max(a.shape[:2]) > LIMITS["image_px"] or min(a.shape[:2]) < 32 \
                or not np.isfinite(a).all():
            return "image malformed or outside size limits"
    if item.audio is not None:
        a = item.audio
        if a.ndim != 1 or len(a) > LIMITS["audio_s"] * 16000 or len(a) < 8000 or not np.isfinite(a).all():
            return "audio malformed or outside length limits"
    if item.frames is not None:
        f = item.frames
        if f.ndim != 4 or f.shape[0] > LIMITS["video_frames"] or max(f.shape[1:3]) > LIMITS["video_px"] or f.shape[0] < 10:
            return "video malformed or outside size limits"
    return None


def _binom_sf(k: int, n: int, p: float) -> float:
    """P[X >= k] for X ~ Binomial(n, p)."""
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


class DriftMonitor:
    """Watches the live share of abstentions and 'unlike any real capture' items over the last N posts.
    If either is far above what calibration predicts (one-sided binomial test), the feed no longer looks
    like the calibration data: a new generator, a new campaign style, or a broken input. Raises an alarm
    for the operators instead of silently trusting the old calibration."""

    def __init__(self, expected: dict, window: int = 100, p_alarm: float = 1e-3):
        self.exp = dict(review=max(expected.get("review", 0.1), 0.01), novelty=max(expected.get("novelty", 0.01), 0.005))
        self.buf = deque(maxlen=window)
        self.p_alarm = p_alarm

    def add(self, review: bool, novel: bool):
        self.buf.append((review, novel))

    def status(self) -> dict:
        n = len(self.buf)
        out = dict(n=n, alarm=False, reasons=[])
        if n < 40:
            return out
        for i, key in enumerate(("review", "novelty")):
            k = sum(b[i] for b in self.buf)
            pv = _binom_sf(k, n, self.exp[key])
            out[key] = dict(observed=k / n, expected=self.exp[key], p=pv)
            if pv < self.p_alarm:
                out["alarm"] = True
                out["reasons"].append(f"{key} rate {k / n:.0%} vs {self.exp[key]:.0%} expected (p={pv:.1e})")
        return out

HARM = {"defence": 1.0, "public_safety": 1.0, "election": 0.95, "health": 0.9, "finance": 0.8, "general": 0.35}
# Uncertain posts whose risk (topic harm x reach) is below this are watched instead of sent to a person; they are
# re-scored automatically when copies appear, and escalate to a human as soon as their risk crosses it.
WATCH_RISK = 0.2
GROUP = {"provenance_check": "provenance", "similarity_lookup": "similarity", "watermark_check": "watermark",
         "camera_fingerprint": "camera", "context_check": "context", "image_forensics": "image",
         "audio_forensics": "audio", "video_forensics": "video", "watermark_rescaled": "watermark"}
LABELS = ("DEBUNK", "DISCLOSED_AI", "ALTERED", "UNVERIFIED")      # published with a label; nobody has to look at them
STRESS_FRAMES = 40                                               # the video stress test re-measures only this many


@dataclass
class Case:
    item: object
    verdict: str
    p_fake: float
    priority: float
    lane: str                      # flag | review | watch | label | clear
    explanation: dict
    trace: list
    decision: dict
    features: dict
    processed_at: float            # simulated time the verdict was ready
    campaign_key: str | None = None
    lead_time_s: float | None = None


class Agent:
    def __init__(self, fusion: Fusion, index, audit_path: str | None = None, llm: bool = False,
                 audit_key: bytes | None = None, stress_test: bool = True, watch_lane: bool = True):
        self.fusion = fusion
        self.index = index
        self.memory = Memory()
        self.audit_path = audit_path
        self.audit_key = audit_key or os.environ.get("VERITAS_AUDIT_KEY", "").encode() or secrets.token_bytes(32)
        self._prev = "0" * 64
        self.llm = llm
        self.stress_test = stress_test
        self.groups: dict[str, str] = {}
        self.drift = DriftMonitor(fusion.expected)
        self._lock = threading.Lock()
        self.watch_lane = watch_lane
        self.watched: dict[str, object] = {}   # id -> item, uncertain but low-risk
        self.updates: list[Case] = []         # re-scored cases, for the caller to pick up

    # ------------------------------------------------------------------ planning
    FACT_STEPS = {"text": ["provenance_check", "similarity_lookup", "context_check"],
                  "image": ["provenance_check", "similarity_lookup", "context_check", "watermark_check",
                            "camera_fingerprint"],
                  "audio": ["provenance_check", "similarity_lookup", "context_check", "watermark_check"],
                  "video": ["provenance_check", "similarity_lookup", "context_check", "watermark_check"]}
    DEEP_STEPS = {"text": [], "image": ["image_forensics"], "audio": ["audio_forensics"],
                  "video": ["video_forensics", "audio_forensics"]}
    def _run(self, step, item, feats, trace, results):
        """Run one tool. A tool that fails must neither stop the agent nor help a post: see _examine."""
        t0 = time.perf_counter()
        try:
            if step in SQUARE_BY and item.image is not None and item.image.shape[0] != item.image.shape[1]:
                rs = [self._measure(step, replace(item, image=q), feats) for q in squares(item.image)]
                r = max(rs, key=lambda r: (r.features.get("vis_mark", 0), r.features.get(SQUARE_BY[step], -99)))
            else:
                r = self._measure(step, item, feats)
        except Exception as e:                                  # odd input: note it and go on without this evidence
            trace.append(dict(tool=step, status="failed", why=str(e) if isinstance(e, NothingToMeasure) else type(e).__name__, ms=round((time.perf_counter() - t0) * 1000, 1)))
            return
        group = GROUP[step]
        feats.update(_finite(group, r.features))
        results.append(r)
        trace.append(dict(tool=step, status="ran", ms=round((time.perf_counter() - t0) * 1000, 1), n_facts=len(r.facts), note=r.note))

    def _measure(self, step, item, feats):
        fu = self.fusion
        limit = lambda k: fu.media_limit.get(k, {}).get("hold")
        if step == "provenance_check":
            r = provenance_check(item)
        elif step == "watermark_check":
            r = watermark_check(item)
        elif step == "camera_fingerprint":
            r = camera_fingerprint(item)
        elif step == "similarity_lookup":
            r = similarity_lookup(item, self.index)
        elif step == "context_check":
            r = context_check(item, self.memory)
        elif step == "image_forensics":
            r = image_forensics(item.image, fu.image_model)
        elif step == "watermark_rescaled":
            r = watermark_rescaled(item, feats.get("watermark.img_z", 0.0))
        elif step == "audio_forensics":
            r = audio_forensics(item.audio, fu.voice_model, limit("audio"))
        else:
            r = video_forensics(item.frames, item.audio, fu.video_model, limit("video"))
        return r

    def run_tools_all(self, item):
        """Training/evaluation path: every full-depth tool, no early exit."""
        feats, trace, results = {}, [], []
        mod = modality(item)
        for step in self.FACT_STEPS[mod]:
            self._run(step, item, feats, trace, results)
        self._deep(mod, item, feats, trace, results)
        return feats, trace, results

    def _deep(self, mod, item, feats, trace, results):
        for step in self.DEEP_STEPS[mod]:
            if mod == "video" and step == "audio_forensics" and silent(item.audio):
                trace.append(dict(tool=step, status="skipped", why="the clip has no sound", ms=0))
            else:
                self._run(step, item, feats, trace, results)
        if self._look_for_stretched_mark(mod, feats):
            self._run("watermark_rescaled", item, feats, trace, results)

    def _look_for_stretched_mark(self, mod, feats):
        return mod == "image" and not feats.get("watermark.detected") and \
            feats.get("image.synth_score", -99) > self.fusion.media_limit.get("image", {}).get("mark", 99)

    def _examine(self, item, mod):
        """Hard facts first; the forensics only run if those do not settle the case.
        Returns (features, trace, results, decision)."""
        feats, trace, results = {}, [], []
        for step in self.FACT_STEPS[mod]:
            self._run(step, item, feats, trace, results)
        msg = message_of(results)
        if mod != "text":
            dec = self.fusion.decide(mod, self._fill_missing(mod, dict(feats)), msg)
            if dec["hard"]:
                trace.extend(dict(tool=s, status="skipped", why=f"not needed: {dec['rule']}", ms=0) for s in self.DEEP_STEPS[mod])
                dec["stage"] = "facts"
                return self._fill_missing(mod, feats), trace, results, dec
        self._deep(mod, item, feats, trace, results)
        feats = self._fill_missing(mod, feats)
        dec = self.fusion.decide(mod, feats, msg)
        dec["stage"] = "deep"
        failed = [t["tool"] for t in trace if t["status"] == "failed"]
        if failed and dec["verdict"] == "AUTHENTIC":
            dec["verdict"], dec["rule"] = "UNCERTAIN", f"a check could not be completed ({', '.join(failed)}): not cleared"
        dec["found"] = {r.tool.split("_")[0]: r.signals["found"] for r in results if "found" in r.signals}   # where, in seconds
        if (self.stress_test and item.media_kind and not dec["hard"] and dec["verdict"] in FLAGGED
                and not feats.get("watermark.vis_mark")
                and ("artifact" in dec["agreeing_types"] or (dec["rule"] or "").startswith(("the media alone", "two separate media")))):
            self._stress(item, mod, feats, dec, trace, results)
        return feats, trace, results, dec

    def _fill_missing(self, mod, feats):
        ref = self.fusion.ref.get(mod, {})
        for n in self.fusion.names.get(mod, []):
            if n not in feats:
                feats[n] = ref.get(n, [0, 0, 0])[1]
        return feats

    # ------------------------------------------------------------------ anti-harshness: stress test
    def _stress(self, item, mod, feats, dec, trace, results):
        """Re-measure the media after a harmless re-save. If it no longer points to fake, the evidence is too fragile to
        accuse anyone on: the verdict is softened, never hardened."""
        t0 = time.perf_counter()
        f2, fu = dict(feats), self.fusion
        if item.media_kind == "image":
            self._run("image_forensics", replace(item, image=jpeg_roundtrip(item.image, 80)), f2, [], [])
            how = "re-saved as JPEG quality 80"
        elif item.media_kind == "audio":
            rng = np.random.default_rng(0)
            a = item.audio.astype(np.float64) * 0.7 + rng.normal(size=len(item.audio)) * 10 ** (-65 / 20)
            self._run("audio_forensics", replace(item, audio=a.astype(np.float32)), f2, [], [])
            how = "volume lowered 3 dB with faint background hiss added"
        else:
            # only the suspicious stretch: that is where the accusation comes from
            T, n = len(item.frames), STRESS_FRAMES
            found = next((r.signals["found"] for r in results if r.tool == "video_forensics" and "found" in r.signals), None)
            mid = (found[0][0] + found[0][1]) / 2 * FPS if found else T / 2
            a = int(np.clip(mid - n / 2, 0, max(T - n, 0)))
            hop = SR // FPS
            cut = replace(item, audio=item.audio[a * hop:(a + n) * hop] if item.audio is not None else None,
                          frames=np.stack([jpeg_roundtrip_u8(f, 80) for f in item.frames[a:a + n]]))
            blinks = f2.get("video.blink_rate")
            self._run("video_forensics", cut, f2, [], [])
            if blinks is not None:
                f2["video.blink_rate"] = blinks                    # too short a cut to count blinks
            how = f"{min(n, T)} frames re-encoded at JPEG quality 80"
        d2 = fu.decide(mod, f2, message_of(results))
        survived = d2["p_fake"] >= 0.5 or bool(fu.media_over(mod, f2, "hold"))
        dec["stress"] = dict(how=how, p_before=dec["p_fake"], p_after=d2["p_fake"], survived=bool(survived))
        trace.append(dict(tool="stress_test", status="ran", ms=round((time.perf_counter() - t0) * 1000, 1),
                          note=f"{how}: p_fake {dec['p_fake']:.2f} -> {d2['p_fake']:.2f}"
                               f"{'' if survived else ' (evidence fragile: verdict softened)'}"))
        if not survived:
            dec["verdict"] = "LIKELY_FAKE" if dec["verdict"] == "FAKE" else "UNCERTAIN"

    # ------------------------------------------------------------------ one item
    def analyze(self, item, now: float | None = None) -> Case:
        t0 = time.perf_counter()
        mod = modality(item)
        bad = guard(item)
        if bad:
            return self._rejected(item, mod, bad, now)
        feats, trace, results, dec = self._examine(item, mod)
        trace.append(dict(tool="calibrated_fusion", status="ran", ms=round((time.perf_counter() - t0) * 1000, 1),
                          note=f"p_fake={dec['p_fake']:.2f}, conformal set={dec['prediction_set']}, "
                               f"reality p={dec['novelty_p']:.3f} (ms = whole pipeline so far)"))
        exp = explain(item, dec, results, self.fusion, mod, use_llm=self.llm)
        dups = self._copies(item, results)
        lane, priority, risk = self._lane(item, dec, feats, results, dups)
        group = min((self.groups.get(d.id, d.id) for d in dups), default=item.id)
        self.groups[item.id] = group
        self.memory.add(item)
        self.drift.add(dec["verdict"] == "UNCERTAIN", item.media_kind is not None and unexplained(dec))
        case = Case(item=item, verdict=dec["verdict"], p_fake=dec["p_fake"], priority=round(float(priority), 4),
                    lane=lane, explanation=exp, trace=trace, decision=dec, features=feats,
                    processed_at=(now if now is not None else item.ts) + 2.0, campaign_key=group)
        if lane == "watch":
            self.watched[item.id] = item
        for d in dups:                         # a new copy of a watched post: re-score the watched post
            if d.id in self.watched:
                self.updates.append(self._recheck(d, now if now is not None else item.ts))
        if item.first_report_ts is not None and lane == "flag":
            case.lead_time_s = item.first_report_ts - case.processed_at
        self._audit(case)
        return case

    def _copies(self, item, results):
        m = message_of(results)
        return coordinated(item, self.memory.near_duplicates(item), m is not None and (m.strength > 0 or m.alarming or m.pressure > 0))

    def _lane(self, item, dec, feats, results, dups):
        topic = next((r.note for r in results if r.tool == "context_check" and r.note), "general")
        harm = HARM.get(topic, 0.35)
        reach = item.reach + sum(d.reach for d in dups)          # the reach of every copy seen so far
        reach_f = min(1.0, math.log10(reach + 10) / 6)
        camp = feats.get("context.campaign_accounts", 0.0)
        p, v = dec["p_fake"], dec["verdict"]
        risk = harm * reach_f * (1 + 0.5 * camp)
        if dec.get("harmful"):                                   # puts words or deeds on a person in authority
            risk = min(1.5, risk * 1.5)
        if v in FLAGGED:
            if dec["hard"]:                                      # direct proof, whatever the statistical score says
                p = 1.0
            return "flag", max(p, 0.5) * risk * (1.0 if v == "FAKE" else 0.8), risk
        if v in LABELS:
            # the label goes out by itself; only a coordinated push of an unconfirmed claim needs a person
            if v == "UNVERIFIED" and camp >= math.log1p(2) and risk >= WATCH_RISK:
                return "review", 0.6 * max(p, 0.5) * risk, risk
            return "label", 0.0, risk
        if v == "UNCERTAIN":
            hard = (dec.get("rule") or "").startswith(("conflicting", "input rejected"))
            if self.watch_lane and not hard and risk < WATCH_RISK:
                return "watch", 0.3 * p * risk, risk
            return "review", 0.6 * p * risk, risk
        return "clear", 0.0, risk

    def _recheck(self, item, now) -> Case:
        """Re-run the chain on a watched post now that copies of it have appeared (coordination and reach grow)."""
        mod = modality(item)
        feats, trace, results, dec = self._examine(item, mod)
        dups = self._copies(item, results)
        lane, priority, risk = self._lane(item, dec, feats, results, dups)
        trace.append(dict(tool="watch_recheck", status="ran", ms=0,
                          note=f"re-scored after {len(dups)} copies appeared: {dec['verdict']} (lane {lane}, risk {risk:.2f})"))
        if lane != "watch":
            self.watched.pop(item.id, None)
        exp = explain(item, dec, results, self.fusion, mod, use_llm=self.llm)
        case = Case(item=item, verdict=dec["verdict"], p_fake=dec["p_fake"], priority=round(float(priority), 4),
                    lane=lane, explanation=exp, trace=trace, decision=dec, features=feats,
                    processed_at=now + 2.0, campaign_key=self.groups.get(item.id, item.id))
        if item.first_report_ts is not None and lane == "flag":
            case.lead_time_s = item.first_report_ts - case.processed_at
        self._audit(case)
        return case

    def _rejected(self, item, mod, why, now):
        dec = dict(p_fake=0.5, prediction_set=[], qhat={}, verdict="UNCERTAIN", rule=f"input rejected: {why}",
                   group_contrib={}, agreeing_types=[], novelty_p=1.0, novelty_d=0.0, top_features=[])
        exp = dict(headline="Not analysed automatically - sent to a human", verdict="UNCERTAIN",
                   confidence="none - input failed validation", summary=f"Input rejected before analysis: {why}.",
                   evidence=[], limits="", source="guard")
        case = Case(item=item, verdict="UNCERTAIN", p_fake=0.5, priority=0.05, lane="review", explanation=exp,
                    trace=[dict(tool="input_guard", status="ran", ms=0, note=why)], decision=dec, features={},
                    processed_at=(now if now is not None else item.ts) + 2.0, campaign_key=item.id)
        self._audit(case)
        return case

    def _audit(self, case: Case):
        """Tamper-evident log: every record carries the hash of the previous one and an HMAC, so deleting,
        reordering or editing any decision breaks the chain (verify_audit.py)."""
        if not self.audit_path:
            return
        rec = dict(id=case.item.id, platform=case.item.platform, ts=case.item.ts, verdict=case.verdict,
                   p_fake=round(case.p_fake, 4), lane=case.lane, priority=case.priority,
                   prediction_set=case.decision["prediction_set"], rule=case.decision["rule"],
                   agreeing_types=case.decision["agreeing_types"], trace=case.trace,
                   evidence=[e["id"] + ": " + e["text"] for e in case.explanation["evidence"]],
                   logged_at=time.time())
        with self._lock:
            rec["prev"] = self._prev
            body = json.dumps(rec, sort_keys=True, default=str)
            rec["mac"] = hmac_hex(self.audit_key, body.encode())
            line = json.dumps(rec, sort_keys=True, default=str)
            self._prev = hashlib.sha256(line.encode()).hexdigest()
            with open(self.audit_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class Platform:
    """A simulated platform API: posts become visible once the simulated clock passes them."""

    def __init__(self, name, items):
        self.name = name
        self.queue = sorted([i for i in items if i.platform == name], key=lambda i: i.ts)
        self.cursor = 0

    def poll(self, now):
        out = []
        while self.cursor < len(self.queue) and self.queue[self.cursor].ts <= now:
            out.append(self.queue[self.cursor])
            self.cursor += 1
        return out


class Watcher(threading.Thread):
    """Continuously polls all platforms; nobody has to submit anything."""

    def __init__(self, agent: Agent, items, speed: float = 30.0, on_case=None):
        super().__init__(daemon=True)
        self.agent = agent
        self.platforms = [Platform(n, items) for n in ("chirp", "relay", "clipstream")]
        self.speed = speed
        self.cases: list[Case] = []
        self.seen = {p.name: 0 for p in self.platforms}
        self.on_case = on_case
        self.sim_now = 0.0
        self.total = len(items)
        self.stop_flag = False

    def run(self):
        start = time.time()
        while not self.stop_flag:
            self.sim_now = (time.time() - start) * self.speed
            new = []
            for p in self.platforms:
                got = p.poll(self.sim_now)
                self.seen[p.name] += len(got)
                new += got
            for it in sorted(new, key=lambda i: i.ts):
                case = self.agent.analyze(it, now=self.sim_now)
                done = [case] + self.agent.updates
                self.agent.updates = []
                for c in done:
                    self.cases.append(c)
                    if self.on_case:
                        self.on_case(c)
            if sum(self.seen.values()) >= self.total:
                break
            time.sleep(0.2)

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
from dataclasses import dataclass, field

import numpy as np

from .common import hmac_hex, jpeg_roundtrip
from .explain import explain
from .fusion import FEATURE_GROUPS, NOVELTY_P, Fusion, modality
from .tools import (Memory, audio_forensics, camera_fingerprint, context_check, image_forensics,
                    provenance_check, similarity_lookup, video_forensics, watermark_check)

# Input limits: anything outside them is not analysed automatically (resource-exhaustion / malformed input).
LIMITS = dict(text_chars=4000, image_px=2048, audio_s=120, video_frames=1500, video_px=1024)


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


@dataclass
class Case:
    item: object
    verdict: str
    p_fake: float
    priority: float
    lane: str                      # flag | review | watch | clear
    explanation: dict
    trace: list
    decision: dict
    features: dict
    processed_at: float            # simulated time the verdict was ready
    campaign_key: str | None = None
    lead_time_s: float | None = None


class Agent:
    def __init__(self, fusion: Fusion, index, audit_path: str | None = None, llm: bool = False,
                 audit_key: bytes | None = None, stress_test: bool = True, watch_lane: bool = True,
                 cascade: bool = True):
        self.fusion = fusion
        self.index = index
        self.memory = Memory()
        self.audit_path = audit_path
        self.audit_key = audit_key or os.environ.get("VERITAS_AUDIT_KEY", "").encode() or secrets.token_bytes(32)
        self._prev = "0" * 64
        self.llm = llm
        self.stress_test = stress_test
        self.cascade = cascade                 # False: every post gets the full-depth checks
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
    QUICK_STEPS = {"audio": ["quick_audio"], "video": ["quick_video", "quick_audio"]}
    DEEP_STEPS = {"text": [], "image": ["image_forensics"], "audio": ["audio_forensics"],
                  "video": ["video_forensics", "audio_forensics"]}
    # rules in Fusion.decide that rest on hard facts alone: physics cannot change them
    HARD_RULES = ("valid C2PA", "AI-generator marks found", "reverse-image match", "registered AI-generator watermark",
                  "file metadata written", "valid camera Content Credentials", "sensor fingerprint matches")

    def _run(self, step, item, feats, trace, results):
        quick = step.startswith("quick_")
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
            r = image_forensics(item.image, self.fusion.image_model)
        elif step in ("audio_forensics", "quick_audio"):
            r = audio_forensics(item.audio, quick)
        else:
            r = video_forensics(item.frames, item.audio, quick)
        group = {"provenance_check": "provenance", "similarity_lookup": "similarity",
                 "watermark_check": "watermark", "camera_fingerprint": "camera",
                 "context_check": "context", "image_forensics": "image", "audio_forensics": "audio",
                 "video_forensics": "video", "quick_audio": "audio", "quick_video": "video"}[step]
        # a measurement that came out NaN/inf (e.g. a flat region) carries no evidence: treat it as missing
        feats.update({f"{group}.{k}": v for k, v in r.features.items()
                      if not isinstance(v, float) or math.isfinite(v)})
        results.append(r)
        trace.append(dict(tool=step, status="ran", ms=round(r.ms, 1), n_facts=len(r.facts), note=r.note))

    def run_tools_all(self, item):
        """Training/evaluation path: every full-depth tool, no early exit."""
        feats, trace, results = {}, [], []
        mod = modality(item)
        for step in self.FACT_STEPS[mod] + self.DEEP_STEPS[mod]:
            self._run(step, item, feats, trace, results)
        return feats, trace, results

    def quick_features(self, item, feats):
        """Training path for the quick stage: the same facts, with quick instead of full-depth measurements."""
        mod = modality(item)
        if mod not in self.QUICK_STEPS:
            return None
        out = {k: v for k, v in feats.items() if k.split(".")[0] not in ("audio", "video")}
        for step in self.QUICK_STEPS[mod]:
            self._run(step, item, out, [], [])
        return out

    def _examine(self, item, mod):
        """The cascade: hard facts -> quick physics -> deep forensics. Stops as soon as the answer is safe.
        Returns (features, trace, results, decision, model that decided)."""
        feats, trace, results = {}, [], []

        def skip(why):
            trace.extend(dict(tool=s, status="skipped", why=why, ms=0) for s in self.DEEP_STEPS[mod])

        for step in self.FACT_STEPS[mod]:
            self._run(step, item, feats, trace, results)
        if mod != "text":
            dec = self.fusion.decide(mod, self._fill_missing(mod, dict(feats)))
            if self.cascade and (dec["rule"] or "").startswith(self.HARD_RULES):
                skip(f"not needed: {dec['rule']}")
                dec["stage"] = "facts"
                return self._fill_missing(mod, feats), trace, results, dec, self.fusion
        if self.cascade and mod in self.QUICK_STEPS and self.fusion.quick:
            qf, qr = dict(feats), list(results)
            for step in self.QUICK_STEPS[mod]:
                self._run(step, item, qf, trace, qr)
            qf = self._fill_missing(mod, qf)
            dec, ph, why = self.fusion.quick_clear(mod, qf)
            if why is None:
                skip(f"not needed: quick physics is clearly authentic (score {ph:.3f}, "
                     f"limit {self.fusion.exit[mod]['physics']:.3f})")
                dec["stage"] = "quick"
                return qf, trace, qr, dec, self.fusion.quick
            trace[-1]["note"] = (trace[-1].get("note") or "") + f" -> deep checks: {why}"
        for step in self.DEEP_STEPS[mod]:
            self._run(step, item, feats, trace, results)
        feats = self._fill_missing(mod, feats)
        dec = self.fusion.decide(mod, feats)
        dec["stage"] = "deep"
        return feats, trace, results, dec, self.fusion

    def _fill_missing(self, mod, feats):
        ref = self.fusion.ref.get(mod, {})
        for n in self.fusion.names.get(mod, []):
            if n not in feats:
                feats[n] = ref.get(n, [0, 0, 0])[1]
        return feats

    # ------------------------------------------------------------------ anti-harshness: stress test
    def _stress(self, item, mod, feats, dec, trace):
        """Re-measure the media after a harmless re-save. Evidence that vanishes under an everyday
        transformation is too fragile to accuse anyone on: the verdict is softened, never hardened."""
        t0 = time.perf_counter()
        f2 = dict(feats)
        if item.media_kind == "image":
            r = image_forensics(jpeg_roundtrip(item.image, 80), self.fusion.image_model)
            f2.update({f"image.{k}": v for k, v in r.features.items()})
            how = "re-saved as JPEG quality 80"
        elif item.media_kind == "audio":
            rng = np.random.default_rng(0)
            a = item.audio.astype(np.float64) * 0.7 + rng.normal(size=len(item.audio)) * 10 ** (-65 / 20)
            r = audio_forensics(a.astype(np.float32))
            f2.update({f"audio.{k}": v for k, v in r.features.items()})
            how = "volume lowered 3 dB with faint background hiss added"
        else:
            fr = np.stack([jpeg_roundtrip(f.astype(np.float32) / 255, 80) for f in item.frames])
            r = video_forensics((fr * 255).astype(np.uint8), item.audio)
            f2.update({f"video.{k}": v for k, v in r.features.items()})
            how = "frames re-encoded at JPEG quality 80"
        d2 = self.fusion.decide(mod, f2)
        q = dec["qhat"]["fake"] if isinstance(dec["qhat"], dict) else dec["qhat"]
        survived = (1 - d2["p_fake"]) <= q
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
        feats, trace, results, dec, model = self._examine(item, mod)
        trace.append(dict(tool="calibrated_fusion", status="ran", ms=round((time.perf_counter() - t0) * 1000, 1),
                          note=f"p_fake={dec['p_fake']:.2f}, conformal set={dec['prediction_set']}, "
                               f"reality p={dec['novelty_p']:.3f} (ms = whole pipeline so far)"))
        if (self.stress_test and item.media_kind and dec["rule"] is None
                and dec["verdict"] in ("FAKE", "LIKELY_FAKE") and "artifact" in dec["agreeing_types"]):
            self._stress(item, mod, feats, dec, trace)
        exp = explain(item, dec, results, model, mod, use_llm=self.llm)
        dups = self.memory.near_duplicates(item)
        lane, priority, risk = self._lane(item, dec, feats, results, dups)
        group = min((self.groups.get(d.id, d.id) for d in dups), default=item.id)
        self.groups[item.id] = group
        self.memory.add(item)
        self.drift.add(dec["verdict"] == "UNCERTAIN", item.media_kind is not None and dec["novelty_p"] < NOVELTY_P)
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

    def _lane(self, item, dec, feats, results, dups):
        topic = next((r.note for r in results if r.tool == "context_check" and r.note), "general")
        harm = HARM.get(topic, 0.35)
        reach = item.reach + sum(d.reach for d in dups)          # the reach of every copy seen so far
        reach_f = min(1.0, math.log10(reach + 10) / 6)
        camp = feats.get("context.campaign_accounts", 0.0)
        p, v = dec["p_fake"], dec["verdict"]
        risk = harm * reach_f * (1 + 0.5 * camp)
        if v in ("FAKE", "LIKELY_FAKE"):
            return "flag", p * risk * (1.0 if v == "FAKE" else 0.8), risk
        if v == "UNCERTAIN":
            hard = (dec.get("rule") or "").startswith(("conflicting", "input rejected"))
            if self.watch_lane and not hard and risk < WATCH_RISK:
                return "watch", 0.3 * p * risk, risk
            return "review", 0.6 * p * risk, risk
        return "clear", 0.0, risk

    def _recheck(self, item, now) -> Case:
        """Re-run the chain on a watched post now that copies of it have appeared (coordination and reach grow)."""
        mod = modality(item)
        feats, trace, results, dec, model = self._examine(item, mod)
        if (self.stress_test and item.media_kind and dec["rule"] is None
                and dec["verdict"] in ("FAKE", "LIKELY_FAKE") and "artifact" in dec["agreeing_types"]):
            self._stress(item, mod, feats, dec, trace)
        dups = self.memory.near_duplicates(item)
        lane, priority, risk = self._lane(item, dec, feats, results, dups)
        trace.append(dict(tool="watch_recheck", status="ran", ms=0,
                          note=f"re-scored after {len(dups)} copies appeared: {dec['verdict']} (lane {lane}, risk {risk:.2f})"))
        if lane != "watch":
            self.watched.pop(item.id, None)
        exp = explain(item, dec, results, model, mod, use_llm=self.llm)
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

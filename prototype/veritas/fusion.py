"""Deterministic, calibrated verdicts.

* One L2-regularised logistic regression per modality (text / image / audio / video)
  over the tools' measured features. Small, inspectable, cheap to re-train.
* Class-conditional (Mondrian) split-conformal prediction on a held-out calibration
  feed, with an ASYMMETRIC error budget: authentic posts are covered at 97%, fakes at
  90%. The agent outputs a prediction SET; if both labels (or none) survive it ABSTAINS
  and routes the item to a human instead of guessing.
* A one-class "reality model" (robust Mahalanobis distance to AUTHENTIC captures only,
  conformal p-value) stops anything whose physics are unlike real cameras/voices from
  being cleared as AUTHENTIC, even from generator families never seen in training.
* Independent-agreement rule: "FAKE" (not just "LIKELY FAKE") needs at least two
  different evidence types (provenance / similarity / artifact / context) pushing
  towards fake. Repeated signals of one type never count twice.
* Hard provenance rules come first (valid C2PA, known-fake match): these are facts.
* The media-only route: the learned media scores have their own strict limits, set on thousands of genuine files nobody
  trained on. Media over its limit is flagged even if the account and the caption look perfectly normal.
* "Contains AI" is not "deceives": what the post says about its media (message.py) turns a fake into a debunk, a
  disclosed AI picture or an altered film scene - unless it carries a false claim or could harm someone.
No LLM is involved in scoring.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .imagemodel import ImageModel
from .message import Message
from .sections import VideoModel, VoiceModel

FEATURE_GROUPS = {
    "provenance": ["c2pa_present", "c2pa_valid", "c2pa_ai_declared", "c2pa_mismatch", "exif_present",
                   "exif_camera", "exif_gen_software", "exif_date_old", "iptc_ai"],
    "camera": ["match_z", "matched", "claims_outlet", "claim_mismatch"],
    "watermark": ["img_z", "audio_z", "detected", "vis_ncc", "vis_mark"],
    "similarity": ["known_fake_match", "archive_match", "debunked_sim"],
    "context": ["acct_age_log", "acct_followers_log", "acct_verified", "acct_prior_flags", "acct_parody",
                "fact_contradiction", "urgency", "campaign_accounts", "campaign_young_frac",
                "obfuscation", "counter_speech"],
    "image": ["diag_peak", "axis_peak", "spec_slope", "hf_drop", "res_autocorr", "noise_level",
              "noise_brightness_corr", "block_min_ratio", "low_noise_frac", "synth_score",
                        "linear_score"],
    "audio": ["pitch_jitter", "hf_ratio_db", "band_4k_db", "pause_floor_db", "voiced_frac", "cutoff_khz",
              "section_score"],
    "video": ["temporal_noise_ratio", "face_bg_noise_ratio", "ghost_frames", "interp_min_ratio", "transition_runs",
              "identity_drift", "blink_rate", "lipsync_offset_ms", "lipsync_corr", "section_score"],
}
EVIDENCE_TYPE = {"provenance": "provenance", "camera": "provenance", "watermark": "watermark",
                 "similarity": "similarity", "context": "context",
                 "image": "artifact", "audio": "artifact", "video": "artifact"}
MODALITY_GROUPS = {
    "text": ["similarity", "context"],
    "image": ["provenance", "camera", "watermark", "similarity", "context", "image"],
    "audio": ["provenance", "watermark", "similarity", "context", "audio"],
    "video": ["provenance", "watermark", "similarity", "context", "video", "audio"],
}
# physics-only feature groups used by the one-class reality model
REALITY_GROUPS = {"image": ["image"], "audio": ["audio"], "video": ["video", "audio"]}
ALPHA_FAKE, ALPHA_REAL = 0.10, 0.03      # asymmetric: wrongly accusing a real post is the costlier error
HOLD_REAL = 0.05                          # share of authentic media the media-must-vouch rule may hold back
STRICT_REAL = 0.0005                      # share of authentic media that may pass the media-only limit
MEDIA_SCORES = {"image": {"image.synth_score": "image"}, "audio": {"audio.section_score": "audio"},
                "video": {"video.section_score": "video", "audio.section_score": "audio"}}
NOVELTY_P = 0.01                          # "unlike 99% of authentic captures"


FLAGGED = ("FAKE", "LIKELY_FAKE")


def modality(item) -> str:
    return item.media_kind or "text"


def feature_names(mod: str, groups: list[str] | None = None) -> list[str]:
    gs = groups or MODALITY_GROUPS[mod]
    return [f"{g}.{n}" for g in gs for n in FEATURE_GROUPS[g]]


def unexplained(dec: dict) -> bool:
    """Media unlike any authentic capture that was NOT caught as fake: the sign of a generator we do not know yet."""
    return dec["novelty_p"] < NOVELTY_P and dec["verdict"] in ("AUTHENTIC", "UNCERTAIN", "UNVERIFIED")


class LogReg:
    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def fit(self, X, y, iters=3000, lr=0.1):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        w = np.zeros(d)
        b = math.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3))
        pos_w = 0.5 / max(y.mean(), 1e-3)
        neg_w = 0.5 / max(1 - y.mean(), 1e-3)
        sw = np.where(y == 1, pos_w, neg_w)            # class-balanced
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = (p - y) * sw
            w -= lr * (Z.T @ g / n + self.l2 * w / n)
            b -= lr * g.mean()
        self.w, self.b = w, b
        return self

    def contrib(self, x):
        return ((x - self.mu) / self.sd) * self.w

    def predict(self, X):
        Z = (np.atleast_2d(X) - self.mu) / self.sd
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))


class RealityModel:
    """One-class model of AUTHENTIC captures: robust-standardised features, shrunk covariance,
    Mahalanobis distance; calibrated into a conformal p-value on held-out authentic items."""

    def fit(self, X):
        self.med = np.median(X, 0)
        self.scale = 1.4826 * np.median(np.abs(X - self.med), 0) + 1e-3
        Z = np.clip((X - self.med) / self.scale, -50, 50)
        C = np.cov(Z, rowvar=False) if len(Z) > 2 else np.eye(Z.shape[1])
        C = np.atleast_2d(C)
        C = 0.7 * C + 0.3 * np.diag(np.diag(C)) + 1e-3 * np.eye(len(C))   # shrinkage
        self.inv = np.linalg.inv(C)
        self.mu = Z.mean(0)
        self.calib = np.array([])
        return self

    def dist(self, X):
        Z = np.clip((np.atleast_2d(X) - self.med) / self.scale, -50, 50) - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", Z, self.inv, Z))

    def set_calibration(self, d_authentic):
        """Held-out AUTHENTIC distances. A small rank-based p-value cannot go below 1/(n+1), so the tail is
        modelled as log-normal (fitted on the held-out distances) to resolve the 1% level with n ~ 60."""
        self.calib = np.sort(np.asarray(d_authentic, float))
        ld = np.log(self.calib + 1e-6)
        self.lmu, self.lsd = float(ld.mean()), float(ld.std() + 1e-6)

    def pvalue(self, d):
        if not len(self.calib):
            return 1.0
        z = (math.log(d + 1e-6) - self.lmu) / self.lsd
        return float(0.5 * math.erfc(z / math.sqrt(2)))


class Fusion:
    def __init__(self, alpha: float = ALPHA_FAKE, alpha_real: float = ALPHA_REAL):
        self.alpha = alpha
        self.alpha_real = alpha_real
        self.models: dict[str, LogReg] = {}
        self.names: dict[str, list[str]] = {}
        self.qhat: dict[str, dict] = {}     # per modality: {"fake": q, "real": q} (Mondrian)
        self.ref: dict[str, dict] = {}      # authentic reference percentiles per feature
        self.reality: dict[str, RealityModel] = {}
        self.reality_names: dict[str, list[str]] = {}
        self.expected: dict[str, float] = {}  # expected review / novelty rates (drift monitor)
        self.image_model = self.voice_model = self.video_model = None      # learned media detectors (bank.py)
        self.media_limit: dict[str, dict] = {}  # per detector: "hold" = context may not clear above it, "flag" = strict
        self.cal_scores: dict[str, dict] = {}  # per modality: sorted calibration nonconformity scores per class

    # ---------------------------------------------------------------- training
    def set_detectors(self, image, voice, video, genuine: dict):
        """genuine: scores the detectors gave to authentic files that were not used in training."""
        self.image_model, self.voice_model, self.video_model = image, voice, video
        for k, s in genuine.items():
            s = np.sort(s)
            # 1 in 2,000 lies beyond most of the files we have, so the limit follows the exponential tail of the top 2%
            u = float(np.quantile(s, 0.98))
            tail = float((s[s > u] - u).mean())
            self.media_limit[k] = dict(mark=float(np.quantile(s, 0.8)), hold=float(np.quantile(s, 1 - HOLD_REAL)),
                                       flag=u + tail * math.log(0.02 / STRICT_REAL), n=len(s))
        return self

    def fit(self, rows: list[dict], groups_override: dict | None = None):
        for mod in MODALITY_GROUPS:
            # openly labelled AI media is neither a fake nor a real capture: it would only blur the line between them
            rs = [r for r in rows if r["modality"] == mod and r.get("truth") != "disclosed"]
            if len(rs) < 8:
                continue
            names = feature_names(mod, (groups_override or {}).get(mod))
            X = np.array([[r["features"].get(n, 0.0) for n in names] for r in rs])
            y = np.array([r["label"] for r in rs], float)
            self.models[mod] = LogReg(l2=2.0).fit(X, y)
            self.names[mod] = names
            real = X[y == 0]
            self.ref[mod] = {n: np.quantile(real[:, i], [0.02, 0.5, 0.98]).tolist() for i, n in enumerate(names)}
            if mod in REALITY_GROUPS and not groups_override:
                rn = feature_names(mod, REALITY_GROUPS[mod])
                authentic = [r for r in rs if r.get("truth") == "real"]
                Xr = np.array([[r["features"].get(n, 0.0) for n in rn] for r in authentic])
                if len(Xr) >= 8:
                    self.reality[mod] = RealityModel().fit(Xr)
                    self.reality_names[mod] = rn
        return self

    @staticmethod
    def _q(scores, alpha):
        s = np.sort(np.asarray(scores))
        if len(s) == 0:
            return 1.0
        k = int(math.ceil((len(s) + 1) * (1 - alpha)))
        return float(s[k - 1]) if k <= len(s) else 1.0        # too few points: never exclude the label

    def calibrate(self, rows: list[dict]):
        """Mondrian split conformal: a separate threshold per class, so the coverage guarantee holds for
        authentic posts and for fakes separately (97% / 90%), not just on average."""
        for mod, m in self.models.items():
            rs = [r for r in rows if r["modality"] == mod and r.get("truth") != "disclosed"]
            p = self.proba_rows(rs, mod) if rs else np.array([])
            y = np.array([r["label"] for r in rs])
            self.qhat[mod] = {"fake": self._q(1 - p[y == 1], self.alpha),
                              "real": self._q(p[y == 0], self.alpha_real)}
            self.cal_scores[mod] = {"fake": np.sort(1 - p[y == 1]).tolist(), "real": np.sort(p[y == 0]).tolist()}
            if mod in self.reality:
                rn = self.reality_names[mod]
                authentic = [r for r in rs if r.get("truth") == "real"]
                Xr = np.array([[r["features"].get(n, 0.0) for n in rn] for r in authentic])
                if len(Xr):
                    self.reality[mod].set_calibration(self.reality[mod].dist(Xr))
        # Expected rates for the drift monitor: from authentic posts, on the same decision path as live. Fakes must not
        # count here, or a flood of a new kind of fake would look normal.
        dec = [self.decide(r["modality"], r["features"], r.get("message")) for r in rows
               if r["modality"] in self.models and r.get("truth") == "real"]
        self.expected = dict(review=float(np.mean([d["verdict"] == "UNCERTAIN" for d in dec])) if dec else 0.1,
                             novelty=float(np.mean([unexplained(d) for d in dec])) if dec else 0.01)
        return self

    def conformal_p(self, mod, label, score):
        """Conformal p-value: share of calibration items of this class that looked at least as atypical."""
        c = np.asarray(self.cal_scores.get(mod, {}).get(label, []))
        return float((1 + (c >= score).sum()) / (len(c) + 1))

    def proba_rows(self, rs, mod):
        names = self.names[mod]
        X = np.array([[r["features"].get(n, 0.0) for n in names] for r in rs])
        return self.models[mod].predict(X)

    # ---------------------------------------------------------------- inference
    def media_over(self, mod, feats, which: str) -> list[str]:
        """Media scores above their limit ("hold" or "flag")."""
        return [n for n, k in MEDIA_SCORES.get(mod, {}).items()
                if k in self.media_limit and feats.get(n, -99) > self.media_limit[k][which]]

    def decide(self, mod: str, feats: dict, msg: Message | None = None) -> dict:
        """First: is the media or claim false? Then _in_context: what does the post do with it?"""
        msg = msg or Message()
        names = self.names[mod]
        x = np.array([feats.get(n, 0.0) for n in names])
        p = float(self.models[mod].predict(x)[0])
        c = self.models[mod].contrib(x)
        by_group: dict[str, float] = {}
        for n, v in zip(names, c):
            g = n.split(".")[0]
            by_group[g] = by_group.get(g, 0.0) + float(v)
        by_type: dict[str, float] = {}
        for g, v in by_group.items():
            t = EVIDENCE_TYPE[g]
            by_type[t] = max(by_type.get(t, -9), v)
        agreeing = sorted(t for t, v in by_type.items() if v > 0.75)
        q = self.qhat.get(mod, {"fake": 0.5, "real": 0.5})
        if not isinstance(q, dict):
            q = {"fake": q, "real": q}
        pset = [lab for lab, s in (("fake", 1 - p), ("real", p)) if s <= q[lab]]
        # one-class reality check on the physics features
        novelty_p, novelty_d = 1.0, 0.0
        if mod in self.reality:
            xr = np.array([feats.get(n, 0.0) for n in self.reality_names[mod]])
            novelty_d = float(self.reality[mod].dist(xr)[0])
            novelty_p = self.reality[mod].pvalue(novelty_d)
        # --- hard provenance / similarity facts first (ordered; conflicts go to a human)
        g = feats.get
        contra = msg.claim in ("asserts", "unclear") and msg.strength > 0
        wm = bool(g("watermark.detected"))
        cam_ok = bool(g("camera.matched")) and not g("provenance.c2pa_mismatch")
        c2pa_cam = bool(g("provenance.c2pa_valid")) and not g("provenance.c2pa_ai_declared")
        vis = bool(g("watermark.vis_mark"))
        tagged = bool(g("provenance.iptc_ai")) or bool(g("provenance.exif_gen_software"))
        gen_signal = wm or vis or tagged
        c2pa_ai = bool(g("provenance.c2pa_valid")) and bool(g("provenance.c2pa_ai_declared"))
        rule, resolved, hard = None, None, False
        loud = self.media_over(mod, feats, "flag")
        # the post credits a newsroom and its camera fingerprint is present above chance (but below a full match)
        cam_partial = bool(g("camera.claims_outlet")) and g("camera.match_z", 0) >= 2.0
        if (gen_signal and (c2pa_cam or cam_ok)) or (vis and not (wm or tagged) and cam_partial):
            verdict, rule = "UNCERTAIN", "conflicting provenance: AI-generator marks AND camera credentials"
        elif g("similarity.known_fake_match"):
            verdict, rule, hard = "FAKE", "reverse-image match to a verified fake", True
        elif c2pa_ai:
            verdict, rule, hard = "FAKE", "valid C2PA manifest declares AI generation", True
        elif wm:
            verdict, rule, hard = "FAKE", "registered AI-generator watermark found, not disclosed as AI", True
        elif tagged:
            verdict, rule, hard = "FAKE", "file metadata written by the generating tool declares AI generation, not disclosed", True
        elif vis:
            # a logo can be pasted onto anything: on its own it caps at LIKELY FAKE
            verdict = "FAKE" if pset == ["fake"] and len(agreeing) >= 2 else "LIKELY_FAKE"
            rule = "visible AI-generator logo, not disclosed as AI"
        elif c2pa_cam and not contra:
            verdict, rule, hard = "AUTHENTIC", "valid camera Content Credentials, pixels unaltered", True
        elif cam_ok and not contra and not g("camera.claim_mismatch"):
            verdict, rule, hard = "AUTHENTIC", "sensor fingerprint matches a registered newsroom camera", True
        elif pset == ["fake"]:
            verdict = "FAKE" if len(agreeing) >= 2 else "LIKELY_FAKE"
        elif loud:
            verdict = "FAKE" if set(agreeing) - {"artifact"} else "LIKELY_FAKE"
            rule = f"the media alone is beyond what {1 - STRICT_REAL:.2%} of genuine files show, whoever posted it"
        elif pset != ["real"] and p >= 0.5 and (novelty_p < NOVELTY_P or self.media_over(mod, feats, "hold")):
            # the combined score alone would be too weak here, but a second, separately trained media check agrees
            verdict = "FAKE" if len(agreeing) >= 2 else "LIKELY_FAKE"
            rule = "two separate media checks agree: the combined score, and " + (
                "physics unlike any genuine capture" if novelty_p < NOVELTY_P else "the learned media detector")
        elif pset == ["real"]:
            verdict = "AUTHENTIC"
            if novelty_p < NOVELTY_P:
                verdict = "UNCERTAIN"
                rule = f"physics unlike {1 - NOVELTY_P:.0%} of authentic captures: not cleared without a human"
        elif not pset and mod in self.cal_scores:
            # Empty set: both labels look atypical at the chosen error rates. Take the label the calibration data
            # supports more (higher conformal p-value), but only with safeguards: clearing needs normal physics,
            # accusing needs p >= 0.5 and a non-pixel evidence type, and is capped at LIKELY FAKE.
            pv_f, pv_r = self.conformal_p(mod, "fake", 1 - p), self.conformal_p(mod, "real", p)
            resolved = (f"no label fit at the target error rates; calibration supports "
                        f"{'authentic' if pv_r > pv_f else 'fake'} (p-values {pv_r:.3f} vs {pv_f:.3f})")
            if pv_r > 2 * pv_f and novelty_p >= NOVELTY_P and not contra:
                verdict = "AUTHENTIC"
            elif pv_f > 2 * pv_r and p >= 0.5 and set(agreeing) - {"artifact"}:
                # capped at LIKELY FAKE, and pixel physics alone (the most fragile cue) can never accuse here
                verdict = "LIKELY_FAKE"
            else:
                verdict, resolved = "UNCERTAIN", None
        else:
            verdict = "UNCERTAIN"
        if verdict == "AUTHENTIC" and rule is None and self.media_over(mod, feats, "hold"):
            verdict, resolved = "UNCERTAIN", None
            rule = "the media itself looks suspicious: a trusted account or harmless text cannot vouch for it"
        if verdict == "AUTHENTIC" and not c2pa_cam and g("camera.claim_mismatch"):
            verdict, resolved = "UNCERTAIN", None
            rule = "credited to a newsroom whose registered camera did not take the picture: not cleared without a human"
        if verdict == "AUTHENTIC" and not c2pa_cam and (
                g("similarity.known_video_match") or g("similarity.known_fake_near")):
            verdict, rule = "UNCERTAIN", "resembles a verified fake, but its genuine original would match too"
        if (verdict == "LIKELY_FAKE" and rule is None and agreeing == ["provenance"] and g("camera.claim_mismatch")
                and not contra and not self.media_over(mod, feats, "hold")):
            # re-sharing also wipes out a camera fingerprint: a missing match alone is a doubt, not an accusation
            verdict, rule = "UNCERTAIN", "credited to a newsroom, but its camera fingerprint was not found; the picture itself looks normal"
        conflict = rule is not None and rule.startswith("conflicting")
        if not conflict:
            verdict, rule = self._in_context(mod, verdict, rule, msg, g, made_by_ai=gen_signal or c2pa_ai or bool(loud) or (
                verdict in FLAGGED and "artifact" in agreeing), c2pa_ai=c2pa_ai, vouched=c2pa_cam or cam_ok)
        top = sorted(zip(names, c, x), key=lambda t: -t[1])[:5]
        return dict(p_fake=p, prediction_set=pset, qhat=q, verdict=verdict, rule=rule, resolved=resolved, hard=hard,
                    harmful=msg.harmful, message=dict(claim=msg.claim, frame=msg.frame, alarming=msg.alarming),
                    group_contrib=by_group, agreeing_types=agreeing, novelty_p=novelty_p, novelty_d=novelty_d,
                    top_features=[(n, float(v), float(val)) for n, v, val in top])

    @staticmethod
    def _in_context(mod, verdict, rule, msg, g, made_by_ai, c2pa_ai, vouched):
        """What the post does with its media. Media found to be fake stays a fake if it is presented as real."""
        media = mod != "text"
        frame = "disclosed" if c2pa_ai and msg.frame == "none" else msg.frame
        false_claim = msg.claim == "asserts" and msg.strength >= 1
        pushes = msg.alarming and msg.pressure > 0
        if false_claim:                                    # no label excuses a claim the record contradicts
            if verdict in FLAGGED or (media and made_by_ai):
                return ("FAKE" if made_by_ai or verdict == "FAKE" else verdict), rule
            if not vouched:
                return ("UNCERTAIN" if g("context.acct_verified") else "LIKELY_FAKE"), "the claim contradicts a verified source on record"
            return verdict, rule
        suspect = verdict != "AUTHENTIC" or made_by_ai or bool(g("similarity.known_fake_match"))
        if frame == "debunk" and suspect:
            if media:
                return "DEBUNK", "the media is or may be fake, and the post itself says so: a correction, not deception"
            return ("AUTHENTIC" if verdict in FLAGGED or msg.claim == "denies" else verdict), "the post denies a false claim"
        if media and frame in ("disclosed", "showcase", "fiction") and (suspect or frame == "disclosed"):
            if g("similarity.known_fake_match") and frame != "showcase":
                return verdict, rule                       # a verified deception does not become art by a new caption
            if made_by_ai and (pushes or (msg.harmful and frame != "showcase")):
                return "FAKE" if verdict == "FAKE" else "LIKELY_FAKE", \
                    "AI-made or altered media used to push people to act or to discredit someone: a label does not excuse that"
            if msg.alarming:
                return "UNVERIFIED", "the media is labelled, but the serious claim beside it is not confirmed anywhere"
            if frame == "fiction":
                return "ALTERED", "altered or computer-made, and presented as fiction or a creative edit"
            return "DISCLOSED_AI", ("valid C2PA manifest declares AI generation" if c2pa_ai else
                                    "AI-generator marks found and the post itself says it is AI-made" if made_by_ai else
                                    "the post itself labels this media as AI-generated")
        newsroom = g("context.acct_verified") and g("context.acct_followers_log", 0) >= 4.3
        if (verdict == "AUTHENTIC" or (verdict == "UNCERTAIN" and not media)) and msg.alarming and not (
                vouched or newsroom or g("context.acct_parody") or msg.claim == "unclear"):
            return "UNVERIFIED", "no sign of manipulation, but nothing on record confirms this serious claim"
        return verdict, rule

    def outlier_notes(self, mod, feats, top_features):
        """Plain-language comparisons of the strongest features against AUTHENTIC reference content."""
        out = []
        for n, contrib, val in top_features:
            if contrib < 0.4 or n not in self.ref.get(mod, {}):
                continue
            lo, mid, hi = self.ref[mod][n]
            side = "above" if val > hi else ("below" if val < lo else None)
            if side:
                out.append((n, val, lo, mid, hi, side))
        return out

    # ---------------------------------------------------------------- persistence
    def to_json(self):
        rm = {k: dict(names=self.reality_names[k], med=m.med.tolist(), scale=m.scale.tolist(), mu=m.mu.tolist(),
                      inv=m.inv.tolist(), calib=m.calib.tolist()) for k, m in self.reality.items()}
        lr = lambda ms: {k: dict(mu=m.mu.tolist(), sd=m.sd.tolist(), w=m.w.tolist(), b=m.b) for k, m in ms.items()}
        return json.dumps(dict(media_limit=self.media_limit, detectors={
                                   k: m.to_dict() for k, m in (("image", self.image_model), ("voice", self.voice_model),
                                                               ("video", self.video_model)) if m}, alpha=self.alpha, alpha_real=self.alpha_real, names=self.names, qhat=self.qhat,
                               ref=self.ref, expected=self.expected, reality=rm, cal_scores=self.cal_scores,
                               models=lr(self.models)), indent=1)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        f = cls(d["alpha"], d.get("alpha_real", ALPHA_REAL))
        f.names, f.qhat, f.ref, f.expected = d["names"], d["qhat"], d["ref"], d.get("expected", {})
        f.cal_scores = d.get("cal_scores", {})
        for k, m in d["models"].items():
            lr = LogReg()
            lr.mu, lr.sd, lr.w, lr.b = (np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"]), m["b"])
            f.models[k] = lr
        f.media_limit = d.get("media_limit", {})
        for k, m in d.get("detectors", {}).items():
            setattr(f, f"{k}_model", {"image": ImageModel, "voice": VoiceModel, "video": VideoModel}[k].from_dict(m))
        for k, m in d.get("reality", {}).items():
            r = RealityModel()
            r.med, r.scale, r.mu, r.inv = (np.array(m["med"]), np.array(m["scale"]), np.array(m["mu"]),
                                           np.array(m["inv"]))
            r.set_calibration(m["calib"])
            f.reality[k] = r
            f.reality_names[k] = m["names"]
        return f

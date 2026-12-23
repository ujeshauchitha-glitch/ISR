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
No LLM is involved in scoring.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .imagemodel import ImageModel

FEATURE_GROUPS = {
    "provenance": ["c2pa_present", "c2pa_valid", "c2pa_ai_declared", "c2pa_mismatch", "exif_present",
                   "exif_camera", "exif_gen_software", "exif_date_old", "iptc_ai"],
    "camera": ["match_z", "matched", "claims_outlet", "claim_mismatch"],
    "watermark": ["img_z", "audio_z", "detected", "vis_ncc", "vis_mark"],
    "similarity": ["known_fake_match", "archive_match", "debunked_sim"],
    "context": ["acct_age_log", "acct_followers_log", "acct_verified", "acct_prior_flags", "acct_parody",
                "fact_contradiction", "urgency", "campaign_accounts", "campaign_young_frac",
                "obfuscation", "counter_speech", "ai_disclosed", "llm_leftover"],
    "image": ["diag_peak", "axis_peak", "spec_slope", "hf_drop", "res_autocorr", "noise_level",
              "noise_brightness_corr", "block_min_ratio", "low_noise_frac", "synth_score",
                        "linear_score"],
    "audio": ["pitch_jitter", "hf_ratio_db", "band_4k_db", "pause_floor_db", "voiced_frac", "cutoff_khz"],
    "video": ["temporal_noise_ratio", "face_bg_noise_ratio", "ghost_frames", "interp_min_ratio", "transition_runs",
              "identity_drift", "blink_rate", "lipsync_offset_ms", "lipsync_corr"],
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
HOLD_REAL = 0.05                          # share of authentic pictures the picture-must-vouch rule may hold back
NOVELTY_P = 0.01                          # "unlike 99% of authentic captures"


def modality(item) -> str:
    return item.media_kind or "text"


def feature_names(mod: str, groups: list[str] | None = None) -> list[str]:
    gs = groups or MODALITY_GROUPS[mod]
    return [f"{g}.{n}" for g in gs for n in FEATURE_GROUPS[g]]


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
        self.quick: Fusion | None = None      # same model type, trained on the quick measurements
        self.phys: dict[str, LogReg] = {}     # quick physics only: no account, text or context
        self.image_model = None               # learned picture score (imagemodel.py)
        self.image_limit = None               # score above which context alone may not clear a picture
        self.exit: dict[str, dict] = {}       # per modality: scores below which the quick stage may clear a post
        self.cal_scores: dict[str, dict] = {}  # per modality: sorted calibration nonconformity scores per class

    # ---------------------------------------------------------------- training
    def fit(self, rows: list[dict], groups_override: dict | None = None):
        for mod in MODALITY_GROUPS:
            rs = [r for r in rows if r["modality"] == mod]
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
            rs = [r for r in rows if r["modality"] == mod]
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
        # The picture must vouch for itself: limit = 95th percentile of authentic calibration pictures.
        s = [r["features"]["image.synth_score"] for r in rows if r["modality"] == "image" and r.get("truth") == "real"
             and "image.synth_score" in r["features"]]
        self.image_limit = float(np.quantile(s, 1 - HOLD_REAL)) if len(s) >= 20 else None
        # expected rates for the drift monitor (same decision path as live)
        dec = [self.decide(r["modality"], r["features"]) for r in rows if r["modality"] in self.models]
        self.expected = dict(review=float(np.mean([d["verdict"] == "UNCERTAIN" for d in dec])) if dec else 0.1,
                             novelty=float(np.mean([d["novelty_p"] < NOVELTY_P for d in dec])) if dec else 0.01)
        return self

    # ---------------------------------------------------------------- quick stage of the cascade
    def fit_quick(self, train: list[dict], calib: list[dict]):
        """The quick stage may only CLEAR a post, never accuse one. Both limits sit at half the lowest score any
        fake reached on the calibration feed. The physics-only score must pass as well, so a trusted or hijacked
        account can never talk a fake past the media checks."""
        tr, ca = ([dict(r, features=r["quick"]) for r in rows if r.get("quick")] for rows in (train, calib))
        self.quick = Fusion(self.alpha, self.alpha_real).fit(tr).calibrate(ca)
        for mod, names in self.quick.reality_names.items():
            X, y = (np.array([[r["features"].get(n, 0.0) for n in names] for r in tr if r["modality"] == mod]),
                    np.array([r["label"] for r in tr if r["modality"] == mod], float))
            self.phys[mod] = LogReg(l2=2.0).fit(X, y)
            fakes = [r for r in ca if r["modality"] == mod and r["label"]]
            Xf = np.array([[r["features"].get(n, 0.0) for n in names] for r in fakes])
            self.exit[mod] = dict(p=0.5 * float(self.quick.proba_rows(fakes, mod).min()),
                                  physics=0.5 * float(self.phys[mod].predict(Xf).min()))
        return self

    def quick_clear(self, mod: str, feats: dict) -> tuple[dict, float, str | None]:
        """(decision, physics-only score, reason to look deeper or None if the post can be cleared now)."""
        d = self.quick.decide(mod, feats)
        x = np.array([feats.get(n, 0.0) for n in self.quick.reality_names[mod]])
        ph = float(self.phys[mod].predict(x)[0])
        lim, g = self.exit[mod], feats.get
        why = ("the quick result is not clearly authentic" if d["verdict"] != "AUTHENTIC" or d["p_fake"] > lim["p"] else
               "the media physics alone is not clearly authentic" if ph > lim["physics"] else
               "the physics is unusual for real captures" if d["novelty_p"] < 0.05 else
               "another check found something suspicious" if d["agreeing_types"] or g("context.fact_contradiction")
               or g("similarity.archive_match") or g("similarity.known_video_match") or g("provenance.c2pa_mismatch")
               or g("video.ghost_frames") else None)
        return d, ph, why

    def conformal_p(self, mod, label, score):
        """Conformal p-value: share of calibration items of this class that looked at least as atypical."""
        c = np.asarray(self.cal_scores.get(mod, {}).get(label, []))
        return float((1 + (c >= score).sum()) / (len(c) + 1))

    def proba_rows(self, rs, mod):
        names = self.names[mod]
        X = np.array([[r["features"].get(n, 0.0) for n in names] for r in rs])
        return self.models[mod].predict(X)

    # ---------------------------------------------------------------- inference
    def decide(self, mod: str, feats: dict) -> dict:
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
        contra = g("context.fact_contradiction", 0) > 0 and not g("context.counter_speech", 0)
        wm = bool(g("watermark.detected"))
        cam_ok = bool(g("camera.matched")) and not g("provenance.c2pa_mismatch")
        c2pa_cam = bool(g("provenance.c2pa_valid")) and not g("provenance.c2pa_ai_declared")
        vis = bool(g("watermark.vis_mark"))
        tagged = bool(g("provenance.iptc_ai")) or bool(g("provenance.exif_gen_software"))
        gen_signal = wm or vis or tagged
        disclosed = (g("provenance.c2pa_valid") and g("provenance.c2pa_ai_declared")) or \
                    (gen_signal and g("context.ai_disclosed"))
        rule, resolved = None, None
        # the post credits a newsroom and its camera fingerprint is present above chance (but below a full match)
        cam_partial = bool(g("camera.claims_outlet")) and g("camera.match_z", 0) >= 2.0
        if (gen_signal and (c2pa_cam or cam_ok)) or (vis and not (wm or tagged) and cam_partial):
            verdict, rule = "UNCERTAIN", "conflicting provenance: AI-generator marks AND camera credentials"
        elif disclosed and not contra:
            verdict, rule = "DISCLOSED_AI", ("valid C2PA manifest declares AI generation" if g("provenance.c2pa_valid")
                                             else "AI-generator marks found and the post itself says it is AI-made")
        elif g("similarity.known_fake_match"):
            verdict, rule = "FAKE", "reverse-image match to a verified fake"
        elif wm:
            verdict, rule = "FAKE", "registered AI-generator watermark found, not disclosed as AI"
        elif tagged:
            verdict, rule = "FAKE", "file metadata written by the generating tool declares AI generation, not disclosed"
        elif vis:
            # a logo can be pasted onto anything: on its own it caps at LIKELY FAKE
            verdict = "FAKE" if pset == ["fake"] and len(agreeing) >= 2 else "LIKELY_FAKE"
            rule = "visible AI-generator logo, not disclosed as AI"
        elif c2pa_cam and not contra:
            verdict, rule = "AUTHENTIC", "valid camera Content Credentials, pixels unaltered"
        elif cam_ok and not contra and not g("camera.claim_mismatch"):
            verdict, rule = "AUTHENTIC", "sensor fingerprint matches a registered newsroom camera"
        elif pset == ["fake"]:
            verdict = "FAKE" if len(agreeing) >= 2 else "LIKELY_FAKE"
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
        if (verdict == "AUTHENTIC" and rule is None and mod == "image" and self.image_limit is not None
                and g("image.synth_score", -99) > self.image_limit):
            verdict, resolved = "UNCERTAIN", None
            rule = "the picture itself looks suspicious: a trusted account or harmless text cannot vouch for it"
        if verdict == "AUTHENTIC" and not c2pa_cam and g("camera.claim_mismatch"):
            verdict, resolved = "UNCERTAIN", None
            rule = "credited to a newsroom whose registered camera did not take the picture: not cleared without a human"
        if verdict == "AUTHENTIC" and not c2pa_cam and (
                g("similarity.known_video_match") or g("similarity.known_fake_near")):
            verdict, rule = "UNCERTAIN", "resembles a verified fake, but its genuine original would match too"
        if (verdict in ("AUTHENTIC", "UNCERTAIN") and mod != "text" and g("context.ai_disclosed") and not contra
                and (rule is None or rule.startswith(("physics unlike", "the picture itself")))):
            # Self-declared AI media is not deception. It is never cleared as a real capture either.
            verdict, rule = "DISCLOSED_AI", "the post itself labels this media as AI-generated"
        top = sorted(zip(names, c, x), key=lambda t: -t[1])[:5]
        return dict(p_fake=p, prediction_set=pset, qhat=q, verdict=verdict, rule=rule, resolved=resolved,
                    group_contrib=by_group, agreeing_types=agreeing, novelty_p=novelty_p, novelty_d=novelty_d,
                    top_features=[(n, float(v), float(val)) for n, v, val in top])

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
        return json.dumps(dict(quick=json.loads(self.quick.to_json()) if self.quick else None, phys=lr(self.phys),
                               exit=self.exit, image_limit=self.image_limit,
                               image_model=self.image_model.to_dict() if self.image_model else None, alpha=self.alpha, alpha_real=self.alpha_real, names=self.names, qhat=self.qhat,
                               ref=self.ref, expected=self.expected, reality=rm, cal_scores=self.cal_scores,
                               models=lr(self.models)), indent=1)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        f = cls(d["alpha"], d.get("alpha_real", ALPHA_REAL))
        f.names, f.qhat, f.ref, f.expected = d["names"], d["qhat"], d["ref"], d.get("expected", {})
        f.cal_scores = d.get("cal_scores", {})
        for src, dst in ((d["models"], f.models), (d.get("phys", {}), f.phys)):
            for k, m in src.items():
                lr = LogReg()
                lr.mu, lr.sd, lr.w, lr.b = (np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"]), m["b"])
                dst[k] = lr
        f.exit = d.get("exit", {})
        f.image_limit = d.get("image_limit")
        if d.get("image_model"):
            f.image_model = ImageModel.from_dict(d["image_model"])
        if d.get("quick"):
            f.quick = cls.from_json(json.dumps(d["quick"]))
        for k, m in d.get("reality", {}).items():
            r = RealityModel()
            r.med, r.scale, r.mu, r.inv = (np.array(m["med"]), np.array(m["scale"]), np.array(m["mu"]),
                                           np.array(m["inv"]))
            r.set_calibration(m["calib"])
            f.reality[k] = r
            f.reality_names[k] = m["names"]
        return f

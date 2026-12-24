"""Live demo: the agent watches a FRESH simulated multi-platform feed and fills a
triage dashboard at http://localhost:8765 .

  py -3.15 run_demo.py [--seed 77] [--n 250] [--speed 25] [--llm]

Requires models/fusion.json (created by evaluate.py).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw

from veritas.agent import Agent, Watcher
from veritas.feedsim import FPS, SR, generate_feed
from veritas.fusion import Fusion
from veritas.security import audit_key, load_verified_model

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = dict(cases={}, order=[], watcher=None, feedback=[], agent=None)
TOKEN = secrets.token_urlsafe(24)          # per-run token: only the page we served can post reviewer decisions
ID_RE = re.compile(r"^[a-z]{2}\d+-\d{4}$")
DECISIONS = {"confirm_fake", "mark_authentic"}
SEC_HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
               "Cross-Origin-Resource-Policy": "same-origin",
               "Content-Security-Policy": "default-src 'self'; img-src 'self'; style-src 'self' 'unsafe-inline'; "
                                          "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"}


# ------------------------------------------------------------------ media rendering
def _cmap(v):
    stops = np.array([[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]], float)
    x = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    t = (x - i)[..., None]
    return (stops[i] * (1 - t) + stops[i + 1] * t).astype(np.uint8)


def spectrogram_png(audio, w=520, h=150):
    x = audio.astype(np.float64)
    L, H = 512, 128
    n = 1 + (len(x) - L) // H
    S = np.abs(np.fft.rfft(np.stack([x[i * H:i * H + L] * np.hanning(L) for i in range(n)]), axis=1)).T
    S = 20 * np.log10(S + 1e-7)
    S = np.clip((S - (S.max() - 90)) / 90, 0, 1)[::-1]
    img = Image.fromarray(_cmap(S)).resize((w, h))
    d = ImageDraw.Draw(img)
    for khz in (2, 4, 6):
        y = int(h - h * khz * 1000 / (SR / 2))
        d.line([(0, y), (8, y)], fill="white")
        d.text((10, y - 6), f"{khz}k", fill="white")
    return img


def render_media(case):
    it = case.item
    if it.media_kind == "image":
        return Image.fromarray((np.clip(it.image, 0, 1) * 255).astype(np.uint8)).resize((300, 300), Image.NEAREST)
    if it.media_kind == "audio":
        return spectrogram_png(it.audio)
    if it.media_kind == "video":
        fr = it.frames
        idx = np.linspace(0, len(fr) - 1, 6).astype(int)
        ghosts = set()
        for e in case.explanation["evidence"]:
            if "blended" in e["text"]:
                ghosts = {int(s.split(" ")[0]) for s in e["where"].replace("frames ", "").split(", ") if s[:1].isdigit()}
        idx = sorted(set(idx) | set(list(ghosts)[:2]))[:7]
        tile = 96
        canvas = Image.new("RGB", (tile * len(idx), tile + 18 + 150), "white")
        d = ImageDraw.Draw(canvas)
        for j, k in enumerate(idx):
            canvas.paste(Image.fromarray(fr[k]).resize((tile, tile), Image.NEAREST), (j * tile, 0))
            col = "red" if k in ghosts else "black"
            d.text((j * tile + 4, tile + 3), f"f{k} {k / FPS:.2f}s", fill=col)
        canvas.paste(spectrogram_png(it.audio, tile * len(idx), 150), (0, tile + 18))
        return canvas
    return None


# ------------------------------------------------------------------ API
def case_summary(c):
    it = c.item
    return dict(id=it.id, platform=it.platform, ts=round(it.ts), text=it.text[:160], media=it.media_kind,
                account=it.account.handle, verdict=c.verdict, p=round(c.p_fake, 3), proof=bool(c.verdict == "FAKE" and c.decision.get("hard")), priority=c.priority,
                lane=c.lane, group=c.campaign_key, headline=c.explanation["headline"],
                confidence=c.explanation["confidence"], reach=int(it.reach))


def state_json():
    w = STATE["watcher"]
    cases = [STATE["cases"][i] for i in STATE["order"]]
    groups = {}
    for c in cases:
        if c.lane in ("flag", "review"):
            g = groups.setdefault((c.lane, c.campaign_key), [])
            g.append(c)
    cards = []
    for (lane, key), cs in groups.items():
        cs = sorted(cs, key=lambda c: -c.priority)
        top = case_summary(cs[0])
        top.update(n_posts=len(cs), n_accounts=len({c.item.account.id for c in cs}),
                   platforms=sorted({c.item.platform for c in cs}),
                   priority=round(max(c.priority for c in cs) * (1 + 0.1 * (len(cs) - 1)), 4))
        cards.append(top)
    flags = sorted([c for c in cards if c["lane"] == "flag"], key=lambda c: -c["priority"])
    review = sorted([c for c in cards if c["lane"] == "review"], key=lambda c: -c["priority"])
    counts = {}
    for c in cases:
        counts[c.verdict] = counts.get(c.verdict, 0) + 1
    labels = [case_summary(c) for c in cases if c.lane == "label"][-40:][::-1]
    watching = sum(c.lane == "watch" for c in cases)
    ag = STATE["agent"]
    return dict(sim_now=round(w.sim_now if w else 0), total=w.total if w else 0, seen=w.seen if w else {},
                processed=len(cases), counts=counts, flags=flags[:40], review=review[:25], watching=watching, labels=labels,
                ticker=[case_summary(c) for c in cases[-25:]][::-1], feedback=len(STATE["feedback"]),
                drift=ag.drift.status() if ag else {})


def case_json(cid):
    c = STATE["cases"].get(cid)
    if not c:
        return None
    d = case_summary(c)
    it = c.item
    d.update(full_text=it.text, explanation=c.explanation, trace=c.trace,
             decision=dict(p_fake=c.decision["p_fake"], prediction_set=c.decision["prediction_set"],
                           qhat=c.decision["qhat"], rule=c.decision["rule"], agreeing=c.decision["agreeing_types"],
                           novelty_p=c.decision.get("novelty_p", 1.0), stress=c.decision.get("stress"),
                           found=c.decision.get("found", {}), says=c.decision.get("message"),
                           group_contrib={k: round(v, 2) for k, v in c.decision["group_contrib"].items()}),
             seconds=len(it.audio) / SR if it.audio is not None else len(it.frames) / FPS if it.frames is not None else 0,
             account=dict(handle=it.account.handle, age_days=it.account.age_days, followers=it.account.followers,
                          verified=it.account.verified),
             siblings=[s.item.id for s in STATE["cases"].values() if s.campaign_key == c.campaign_key][:20])
    return d


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=str).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        for k, v in SEC_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        """Defeat DNS-rebinding: only answer requests addressed to this machine by name or loopback IP."""
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "bad host"})
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "veritas", "static", "dashboard.html"), encoding="utf-8") as fh:
                return self._send(200, fh.read().replace("__TOKEN__", TOKEN), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._send(200, state_json())
        if path.startswith("/api/case/"):
            cid = path.rsplit("/", 1)[1]
            d = case_json(cid) if ID_RE.match(cid) else None
            return self._send(200 if d else 404, d or {"error": "not found"})
        if path.startswith("/media/") and path.endswith(".png"):
            cid = path[7:-4]
            c = STATE["cases"].get(cid) if ID_RE.match(cid) else None
            img = render_media(c) if c else None
            if img is None:
                return self._send(404, {"error": "no media"})
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return self._send(200, buf.getvalue(), "image/png")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        """Reviewer decisions. Guarded against cross-site requests (token + host check + JSON only), oversized
        bodies and unknown ids. Decisions are logged, never applied to the model automatically: re-calibration
        needs two agreeing reviewers and a signed model release."""
        if not self._host_ok():
            return self._send(403, {"error": "bad host"})
        if urlparse(self.path).path != "/api/feedback":
            return self._send(404, {"error": "not found"})
        if not secrets.compare_digest(self.headers.get("X-Veritas-Token", ""), TOKEN):
            return self._send(403, {"error": "missing or wrong token"})
        if "application/json" not in self.headers.get("Content-Type", ""):
            return self._send(415, {"error": "json only"})
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if not 0 < n <= 512:
            return self._send(413, {"error": "bad length"})
        try:
            d = json.loads(self.rfile.read(n))
        except ValueError:
            return self._send(400, {"error": "bad json"})
        cid, dec = d.get("id"), d.get("decision")
        if not (isinstance(cid, str) and ID_RE.match(cid) and cid in STATE["cases"] and dec in DECISIONS):
            return self._send(400, {"error": "unknown case or decision"})
        rec = dict(id=cid, decision=dec, model_verdict=STATE["cases"][cid].verdict, at=time.time())
        STATE["feedback"].append(rec)
        with open(os.path.join(HERE, "results", "reviewer_feedback.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return self._send(200, {"ok": True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="feed seed (default: random, i.e. a fresh feed)")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--speed", type=float, default=25.0, help="simulated seconds per real second")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--llm", action="store_true", help="let Claude rephrase explanations (citations validated)")
    a = ap.parse_args()
    mpath = os.path.join(HERE, "models", "fusion.json")
    if not os.path.exists(mpath):
        sys.exit("models/fusion.json missing: run `py -3.15 evaluate.py` first.")
    try:
        fusion = Fusion.from_json(load_verified_model(mpath))
    except ValueError as e:
        sys.exit(f"Refusing to start: {e}. Re-run evaluate.py to produce a signed model.")
    seed = a.seed if a.seed is not None else random.randint(1000, 9999)
    print(f"Generating fresh simulated feed (seed {seed}, {a.n} posts, includes unseen fake types)...")
    items, index = generate_feed(seed, a.n, "test")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    log_path = os.path.join(HERE, "results", f"audit_log_{seed}.jsonl")
    open(log_path, "w").close()                  # one hash chain per run
    agent = Agent(fusion, index, audit_path=log_path, llm=a.llm,
                  audit_key=audit_key())
    STATE["agent"] = agent

    def on_case(c):
        if c.item.id not in STATE["cases"]:          # a re-scored watched post replaces its earlier case
            STATE["order"].append(c.item.id)
        STATE["cases"][c.item.id] = c

    w = Watcher(agent, items, speed=a.speed, on_case=on_case)
    STATE["watcher"] = w
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"Dashboard: http://localhost:{a.port}   (Ctrl+C to stop)")
    w.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        w.stop_flag = True
        srv.shutdown()


if __name__ == "__main__":
    main()

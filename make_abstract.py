"""Builds the PS-01 abstract PDF. Numbers are read from prototype/results/metrics.json."""
import json
import os

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, "prototype", "results", "metrics.json")))
S = json.load(open(os.path.join(HERE, "prototype", "results", "sample_explanations.json"), encoding="utf-8"))
SC = json.load(open(os.path.join(HERE, "prototype", "results", "scenario_results.json")))

NAVY = colors.HexColor("#1f2a44")
ACC = colors.HexColor("#5b3cc4")
ss = getSampleStyleSheet()
T = ParagraphStyle("T", parent=ss["Title"], fontSize=21, leading=25, textColor=NAVY, spaceAfter=2)
ST = ParagraphStyle("ST", parent=ss["Normal"], fontSize=11, textColor=ACC, alignment=1, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], keepWithNext=1, fontSize=12.5, spaceBefore=9, spaceAfter=3, textColor=NAVY)
H3 = ParagraphStyle("H3", parent=ss["Heading3"], keepWithNext=1, fontSize=10.5, spaceBefore=5, spaceAfter=2, textColor=ACC)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.3, leading=12.6, spaceAfter=3)
C = ParagraphStyle("C", parent=B, fontSize=8.2, leading=10.4, spaceAfter=0)
BOX = ParagraphStyle("BOX", parent=B, backColor=colors.HexColor("#f3f0ff"), borderColor=ACC, borderWidth=0.6,
                     borderPadding=6, spaceBefore=4, spaceAfter=8)


def p(t, s=B):
    return Paragraph(t, s)


def bullets(items, s=B):
    return ListFlowable([ListItem(p(i, s), leftIndent=10) for i in items], bulletType="bullet", start="•",
                        leftIndent=12, bulletFontSize=8)


def table(rows, widths, head=True, fs=C):
    data = [[p(f"<b>{c}</b>" if (r == 0 and head) else str(c), fs) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#c9ccd6")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e1fa")))
    t.setStyle(TableStyle(st))
    return t


pct = lambda x: f"{100 * x:.1f}%"


# ----------------------------------------------------------------------------- architecture diagram
def arch():
    W, H = 178 * mm, 2 * 62 + 30
    d = Drawing(W, H)

    def box(x, y, w, h, title, sub, fill):
        d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=fill, strokeColor=NAVY, strokeWidth=0.7))
        d.add(String(x + w / 2, y + h - 11, title, fontName="Helvetica-Bold", fontSize=7.6, textAnchor="middle"))
        for i, line in enumerate(sub):
            d.add(String(x + w / 2, y + h - 21 - 8.6 * i, line, fontName="Helvetica", fontSize=6.3,
                         textAnchor="middle", fillColor=colors.HexColor("#344054")))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=NAVY, strokeWidth=0.9))
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        L = 5
        d.add(Polygon([x2, y2, x2 - L * math.cos(a - 0.4), y2 - L * math.sin(a - 0.4),
                       x2 - L * math.cos(a + 0.4), y2 - L * math.sin(a + 0.4)], fillColor=NAVY, strokeColor=NAVY))

    lav, mint, sand, rose = (colors.HexColor(c) for c in ("#ece8ff", "#e3f4ec", "#fdf1df", "#fde8e6"))
    bw, bh, gap = 114, 62, 15
    xs = [2 + i * (bw + gap) for i in range(4)]
    yt, yb = H - bh - 2, H - 2 * bh - 26
    box(xs[0], yt, bw, bh, "1  WATCHER", ["polls Chirp (social),", "Relay (messaging), Clipstream", "(video) on a clock;",
                                          "nobody submits anything"], lav)
    box(xs[1], yt, bw, bh, "2  PLANNER", ["picks tools by modality,", "cheap-first; early exit when",
                                          "provenance is definitive;", "every step audit-logged"], lav)
    box(xs[2], yt, bw, bh, "3  TOOL CHAIN (facts)", ["origin: C2PA, vendor watermarks,", "newsroom camera fingerprint",
                                                     "similarity: pHash, archive, claims", "artefacts: image/voice/video",
                                                     "context: spread, claim, evasion"], mint)
    box(xs[3], yt, bw, bh, "4  CALIBRATED FUSION", ["logistic model per modality", "class-wise conformal (97/90%)",
                                                    "reality model + stress test", "FAKE needs >= 2 evidence types"], sand)
    box(xs[3], yb, bw, bh, "5  EXPLAINER", ["every sentence cites [E#]", "with frame / ms / region / case",
                                            "vs authentic reference ranges", "optional LLM, citation-checked"], sand)
    box(xs[2], yb, bw, bh, "6  TRIAGE QUEUE", ["p(fake) x topic harm x reach", "x coordination boost;",
                                               "duplicates -> one card;", "uncertain -> review lane"], rose)
    box(xs[1], yb, bw, bh, "7  HUMAN REVIEWER", ["sees verdict, evidence, trace;", "confirms or overrides;",
                                                 "token-protected feedback;", "agent never removes content"], rose)
    box(xs[0], yb, bw, bh, "REFERENCE STORES", ["known fakes, archive, facts", "C2PA trust list, watermark keys,",
                                                "newsroom camera registry", "signed model, chained audit log"], colors.white)
    for i in range(3):
        arrow(xs[i] + bw, yt + bh / 2, xs[i + 1], yt + bh / 2)
    arrow(xs[3] + bw / 2, yt, xs[3] + bw / 2, yb + bh)
    arrow(xs[3], yb + bh / 2, xs[2] + bw, yb + bh / 2)
    arrow(xs[2], yb + bh / 2, xs[1] + bw, yb + bh / 2)
    d.add(Line(xs[0] + bw / 2, yb + bh, xs[0] + bw / 2, yb + bh + 12, strokeColor=colors.grey, strokeDashArray=[2, 2]))
    d.add(Line(xs[0] + bw / 2, yb + bh + 12, xs[2] + bw / 2, yb + bh + 12, strokeColor=colors.grey, strokeDashArray=[2, 2]))
    arrow(xs[2] + bw / 2, yb + bh + 12, xs[2] + bw / 2, yt)
    return d


# ----------------------------------------------------------------------------- content
A = M["agent"]; AD = M["agent_decided_only"]; NA = M["no_abstention_p05"]
per = M["per"]; abl = M["ablation"]
story = []
story += [p("VERITAS: an evidence-first agent that catches the fake", T),
          p("Problem Statement 01: Agentic AI Tools &nbsp;·&nbsp; CyberPeace Foundation ISR Innovation Hackathon, "
            "Defence Intelligence Summit 2027", ST),
          p("<b>Team:</b> [team name] &nbsp;·&nbsp; <b>Members:</b> [up to 4] &nbsp;·&nbsp; "
            "<b>Prototype:</b> working, runs offline (Python, numpy + Pillow), with a live dashboard", C),
          Spacer(1, 6)]

story += [p("Abstract", H2), p(
    "VERITAS is an autonomous agent that <b>watches</b> social, messaging and video feeds continuously and surfaces "
    "deepfakes and AI-generated disinformation <b>before anyone reports them</b>. For every new post it plans and runs "
    "a cheap-first <b>chain of tools</b> that detects AI media in layers, from the obvious to physics: first the "
    "<b>obvious signals</b> that generators and chatbots leave (visible logos, AI metadata tags, chatbot boilerplate), then "
    "<b>proof of origin</b> "
    "(C2PA signatures, keyed <b>invisible watermarks</b> published by generator vendors, and the <b>sensor fingerprint of "
    "registered newsroom cameras</b>), reverse-image and known-fake similarity, image, voice and video artefact forensics, "
    "and context checks (account, coordinated spread, claim against official sources, <b>filter-evasion tricks</b>). Each "
    "tool returns <b>measured facts with a locator</b> (a frame, a timestamp in ms, a pixel region, a case ID), never an "
    "opinion. A small <b>calibrated, deterministic fusion model</b> turns those facts into a probability. "
    "<b>Class-wise conformal prediction</b> guarantees authentic posts stronger protection (97%) than fakes (90%) and lets "
    "the agent <b>abstain</b> instead of guessing. A <b>one-class reality model</b>, trained only on real captures, refuses to "
    "clear media whose camera or microphone physics is unlike real captures. A <b>stress test</b> softens any verdict whose evidence does not "
    "survive a harmless re-save. A FAKE verdict requires <b>two or more independent evidence types</b> to agree. The explainer "
    "writes a verdict a non-expert can follow, in which every sentence cites the evidence behind it. A triage queue ranks "
    "flags by risk, harm of the topic, reach and coordination, so reviewers see the dangerous items first and near-duplicate "
    "posts arrive as one card. An LLM is used only to rephrase explanations, and its output is rejected unless every "
    "sentence cites real evidence and adds no new numbers. Scoring is never done by the LLM. Decisions are written to a "
    "<b>hash-chained, signed audit log</b>, and the model file is signature-checked before use. "
    f"On a fresh simulated test feed of {M['n_test']} posts with planted fakes (including generator families the agent "
    f"never saw in training), the working prototype flags fakes with <b>{pct(A['precision'])} precision</b> and "
    f"<b>{pct(A['recall'])} recall</b> at a <b>{pct(A['fpr'])} false-alarm rate</b> ({A['fp']} false alarms on {A['fp'] + A['tn']} authentic posts; "
    f"exact 95% upper bound {pct(M['exact_ci95']['fpr'][1])}), sending only {pct(A['human_review_rate'])} "
    f"of posts to human review ({pct(A['human_review_rate_on_authentic'])} of authentic posts). "
    f"{M['proactivity']['fakes_flagged_before_first_report']} fakes were flagged before their "
    f"first simulated user report. A separate suite of <b>{SC['total']:,} scenario tests</b>, each with an exact expected "
    f"outcome, covers the obvious cases and the classic false-alarm traps: {SC['passed']:,} pass.", BOX)]

story += [p("1. The problem, and what makes it hard", H2), bullets([
    "<b>False alarms</b> (35% of judging) cost the most: an agent that cries wolf floods reviewers and loses trust. "
    "Heavy recompression, phone night-mode filters, phone-call codecs and editing cross-fades all look 'synthetic' to "
    "naive detectors.",
    "<b>Fakes it has never seen</b> (15%): a detector that memorises today's generators fails at the finale's fresh feed.",
    "<b>Proof, not scores</b> (20%): '87% similar to fake #4,312' does not convince a non-expert, but 'lips lag the "
    "voice by 280 ms' does.",
    "<b>Coverage and proactivity</b> (20%): images, voice notes, video and plain text claims all spread differently.",
    "<b>Layered AI can compound hallucination</b>: if several layers share one model, or an LLM 'reasons' past the "
    "evidence, agreement is not confirmation. Our design addresses this directly (Section 5).",
    "<b>Adversaries adapt</b>: they strip metadata with a screenshot, credit a fake to a real newsroom, hide words from "
    "filters with look-alike letters, and attack the pipeline itself (poisoned feedback, edited logs). Section 6 lists every "
    "entry point and its defence."])]

story += [p("2. Architecture", H2), arch(), p(
    "<b>Agent loop:</b> watch, then plan, then run the tool chain, then fuse with calibration, then explain, then triage, "
    "then hand to a human. The planner is deterministic and cheap-first. If a valid content credential or an exact match "
    "to a verified fake settles the case, the heavy forensics are skipped and the skip is logged. Every tool call, "
    "timing, verdict and evidence item goes to an append-only audit log.", C)]

story += [p("3. The tool chain: each tool measures something checkable", H2, ), table([
    ["Tool (evidence type)", "What it measures", "Example evidence it returns", "Why it generalises"],
    ["Provenance (provenance)", "C2PA-style manifest: issuer on trust list, signature, pixel fingerprint, AI "
     "assertion. EXIF: camera fields, generator software, capture date",
     "'Genuine camera manifest attached, but pixels no longer match the signed fingerprint'",
     "Definitive when present; independent of generator"],
    ["Watermark (watermark)", "Keyed spread-spectrum marks from published vendor detector keys: image (tiled, "
     "phase-only correlation over every crop offset) and audio (periodic, 1.5-3.5 kHz)",
     "'Invisible watermark registered to ImageForge found (z = 14.2; unrelated media stay below 5)'",
     "Keyed: needs no training on the generator; survives recompression, trimming, phone codecs"],
    ["Camera fingerprint (provenance)", "Sensor PRNU fingerprint of each newsroom's registered camera vs the image's "
     "noise residual", "'Credited to @velora_times, but not taken on its registered camera (z = 0.3; their photos > 4.5)'",
     "Physical identity of the sensor; proves both real and impersonated newsroom photos"],
    ["Similarity (similarity)", "64-bit DCT perceptual hash vs known-fake cases and a dated archive; "
     "shingle overlap with debunked claims", "'Same photo appeared 2019-03 captioned \"Flooding in Lowmere\"' "
     "(an out-of-context cheapfake)", "Catches recycled fakes after crop, recolour or recompression"],
    ["Image forensics (artefact)", "Noise-residual spectrum (upsampling grids), sensor-noise physics (noise rises with "
     "brightness), residual correlation, block-wise noise consistency (splices)",
     "'Region x=40-72, y=24-64 px has 20% of the image's sensor noise'",
     "Tests camera physics, not a generator's look"],
    ["Voice forensics (artefact)", "Pitch micro-variation, 5.5-7.8 kHz band energy (vocoder cut-off), noise floor in "
     "pauses, spectrum end point (phone codec = benign)", "'Pauses drop to -150 dB: no room or microphone noise'",
     "Physical: real rooms and mics always add noise"],
    ["Video forensics (artefact)", "Exact blended-frame test (a frame equal to the average of its neighbours), lip-sync "
     "offset (mouth opening vs audio loudness cross-correlation, ms), per-frame "
     "noise (blended 'ghost' frames vs editing cross-fades), frozen noise, face vs background grain, identity drift, blinks",
     "'Frames 18, 67, 77 carry ~30% less noise than neighbours: two frames blended'",
     "Temporal physics; separates edits from manipulation"],
    ["Context (context)", "Account age, followers, history; near-duplicate bursts across accounts; claim vs "
     "verified official facts; urgency; evasion tricks (homoglyphs, zero-width, leetspeak) undone and counted; "
     "counter-speech recognised",
     "'8 accounts posted near-identical text within 7 min; 100% under 30 days old'",
     "Catches disinformation even with clean pixels"],
], [30, 55, 52, 41])]

W = M["watermark"]; CF = M["camera_fingerprint"]; EV = M["evasion"]; CS = M["counter_speech"]
RM = M["reality_model"]; STT = M["stress_test"]; COV = M["conformal_coverage"]; DR = M["drift_monitor"]
OB = M["obvious_signals"]; FSW = M["face_swap"]
story += [p("4. Nine strategies for near-certain AI detection that stay fair to real content", H2), p(
    "Each strategy closes a gap the others leave open. The first four detect AI with near-certainty when they fire. "
    "The rest make sure the agent is not harsh on genuine posts when they do not.", C), table([
    ["Strategy", "How it works", "Why it is hard to beat", "Measured on the test feed"],
    ["1. Catch the obvious first", "Free checks before anything else: visible vendor logos in the corners, the IPTC "
     "'trainedAlgorithmicMedia' metadata tag, generator names in EXIF/XMP, and chatbot boilerplate left in text "
     "('Sure! Here's a post...')", "Most AI content is never cleaned; a judge will try these first. None accuses alone "
     "when it conflicts with camera evidence, since a logo can be pasted onto a real photo",
     f"Logos found {OB['visible_logos_found']}, {OB['visible_logo_false_matches']} false matches; metadata tags "
     f"{OB['ai_metadata_tags_found']}; chatbot-text fakes flagged {OB['chatbot_leftover_fakes_flagged']}, true posts "
     f"with chatbot text flagged {OB['chatbot_leftover_true_posts_flagged']}"],
    ["2. Prove origin before judging pixels", "Check C2PA signatures, keyed vendor watermarks (image and voice) and "
     "the sensor fingerprint of registered newsroom cameras, in that order, before any forensics",
     "A keyed watermark or sensor fingerprint is a physical or cryptographic fact, not a guess. It needs no training "
     "data about the generator",
     f"Watermarks found in {W['detected_direct_posts']} directly posted marked items; {W['false_matches_on_unwatermarked']} "
     f"false matches (chance scores up to {W['max_z_unwatermarked']:.1f} vs threshold 8). Newsroom photos confirmed "
     f"{CF['newsroom_photos_matched']}; false newsroom credits exposed {CF['impersonations_exposed']}"],
    ["3. Model reality, not fakes", "A one-class model of authentic captures only (robust Mahalanobis distance, tail "
     "calibrated on held-out real media). Anything unlike 99% of real captures cannot be cleared as AUTHENTIC",
     "A new generator must reproduce camera and microphone physics as a whole, not just avoid known artefacts",
     f"Unseen-family fakes marked 'unlike real': {RM['unseen_fakes_marked_novel']}; authentic media marked: "
     f"{RM['authentic_media_marked_novel']}"],
    ["4. Two independent kinds of evidence", "FAKE needs at least two evidence types (origin, watermark, similarity, "
     "artefact, context) to agree; one type gives LIKELY FAKE",
     "An attacker must defeat several unrelated checks at once", "Applies to every model-based FAKE verdict"],
    ["5. Asymmetric, class-wise guarantees", "Mondrian conformal prediction: authentic posts keep their label 97% of the "
     "time, fakes 90%, each guaranteed separately; otherwise the agent abstains",
     "The bound on wrongly accusing real content does not depend on how fakes behave",
     f"Coverage on test: authentic {pct(COV['real']['observed'])} (target 97%, met); fakes {pct(COV['fake']['observed'])} "
     "(target 90%, missed because the test feed holds unseen fake families, which breaks the guarantee's assumption)"],
    ["6. Stress-test the evidence", "Before accusing on artefacts, re-measure after a harmless re-save; evidence that "
     "vanishes softens the verdict (never hardens it)", "Fragile cues, the main cause of false alarms on compressed "
     "media, cannot accuse anyone alone", f"{STT['tested']} verdicts tested, {STT['softened']} softened "
     f"({STT['softened_real']} of them on authentic posts)"],
    ["7. Evasion becomes evidence", "Undo look-alike letters, zero-width characters and in-word leetspeak before "
     "matching, and count the tricks as a signal of intent", "Hiding from filters leaves a measurable trace",
     f"Obfuscated fakes flagged {EV['obfuscated_flagged']}/{EV['obfuscated_fakes']}, flagged or reviewed "
     f"{EV['obfuscated_flag_or_review']}/{EV['obfuscated_fakes']}"],
    ["8. Know what is not disinformation", "Disclosed AI (credentials, or watermark plus an AI label in the post), "
     "parody accounts, phone-codec audio, editing cross-fades and fact-check posts that quote the rumour are recognised",
     "Avoids the most common false alarms of naive detectors", f"Disclosed AI recognised {M['disclosed_ai_correct']}; "
     f"fact-check posts flagged {CS['flagged']}/{CS['debunk_posts']}"],
    ["9. Notice when the world changes", "A drift monitor compares live abstention and 'unlike real' rates with "
     "calibration (binomial test) and raises an operator alarm", "New generators or campaign styles show up as a "
     "statistical shift before they show up as missed fakes",
     f"Test feed: review rate {pct(DR.get('review', {}).get('observed', 0))} vs {pct(DR.get('review', {}).get('expected', 0))} "
     f"expected; alarm {'raised' if DR.get('alarm') else 'not raised'}"],
], [30, 52, 46, 50])]

story += [p("5. Decisions that do not hallucinate", H2), bullets([
    "<b>Deterministic, calibrated scoring.</b> One L2-regularised logistic model per modality over the measured "
    "features. It is small, auditable and re-trainable in seconds, and its per-group log-odds contributions are shown "
    "to the reviewer.",
    "<b>Facts before models, conflicts to a human.</b> Disclosed AI (valid AI credentials, or a vendor watermark plus an "
    "AI label in the post) gives DISCLOSED AI. A known-fake match or an undisclosed vendor watermark gives FAKE. A valid "
    "camera manifest or a registered newsroom camera fingerprint gives AUTHENTIC. A watermark together with camera "
    "credentials is a contradiction, so it goes to a human.",
    "<b>Abstain instead of guessing.</b> Class-wise split-conformal prediction on a held-out calibration feed. When both "
    "labels, or neither, are plausible, the item goes to the <i>human review lane</i>.",
    "<b>Never clear what looks unreal.</b> The one-class reality check can only move an AUTHENTIC verdict to review. "
    "It never accuses on its own.",
    "<b>The LLM's role is limited to explanation.</b> It never sees the post's text, which is attacker-controlled, only the "
    "tool findings inside data tags. A validator rejects any sentence that does not cite an existing evidence ID or "
    "that adds a number not present in the evidence. The prototype runs fully without an LLM."])]

story += [p("6. Threat model: every entry point and its defence", H2), table([
    ["Entry point", "Attack", "Defence in the prototype", "Residual risk (stated)"],
    ["Media metadata", "Screenshot or re-encode strips C2PA and EXIF", "Watermark lives in pixels and audio; physics "
     "cues need no metadata", "Crop-and-rescale reposts weaken image watermarks; similarity and physics remain"],
    ["Provenance manifest", "Forged or replayed C2PA", "Issuer trust list, HMAC signature (constant-time compare), "
     "pixel digest bound to the manifest", "A stolen issuer key"],
    ["Newsroom identity", "Fake photo credited to a real outlet", "Registered camera fingerprint must match the credit",
     "Fingerprint transplant by an attacker holding many outlet photos"],
    ["Watermark", "Fake watermark added to a real photo to discredit it", "Watermark plus camera credentials is a "
     "conflict and goes to a human", "None automatic: human decides"],
    ["Post text", "Look-alike letters, zero-width characters, leetspeak", "Unicode normalisation before matching; "
     "the tricks are counted as evidence", "New tricks need new mappings"],
    ["Post text", "Fake 'fact check' wording around a false claim", "Counter-speech is only a weight; contradiction, "
     "spread and media evidence still count", "Listed in every text explanation's limits"],
    ["Accounts", "Aged or camouflaged sock-puppets", "Account features never decide alone (agreement rule); "
     "coordination is measured on content", "Slow, well-spaced campaigns"],
    ["LLM explainer", "Prompt injection through the post", "Post text never sent; findings as data; citation and "
     "number validator; LLM cannot score", "None on the verdict"],
    ["Reviewer feedback", "Cross-site requests, poisoned labels", "Per-run token, Host check (blocks DNS rebinding), "
     "JSON only, size and id checks; feedback is never applied automatically", "An insider reviewer: two-reviewer rule"],
    ["Model file", "Edited weights or thresholds", "HMAC-signed model; the demo refuses an unsigned or modified file",
     "Signing key must live in a secret store"],
    ["Audit log", "Deleted, edited or reordered decisions", "Hash chain plus HMAC per record; verify_audit.py "
     "pinpoints the first broken record", "Truncation of the newest records: anchor the head hash externally"],
    ["Inputs", "Oversized or malformed media (resource exhaustion)", "Input guard with size, length and finiteness "
     "limits; rejected items go to a human", "None on the verdict"],
    ["The data itself", "A generator family never seen before", "Reality model, abstention and drift alarm",
     "A generator that fully simulates sensor physics"],
], [24, 38, 64, 52]), p(
    "<b>Sources of doubt and how each is bounded:</b> calibration that only holds on average (fixed by class-wise "
    "conformal), unseen generators (reality model and drift alarm), fragile cues (stress test), single-run numbers "
    "(bootstrap 95% intervals below), and simulator realism (stated plainly in Section 9).", C)]

# sample explanation
ex = None
for k in ("lipsync", "faceswap", "clone_v1", "clone_v2", "G1", "splice", "out_of_context"):
    if k in S and S[k]["explanation"]["evidence"]:
        ex = S[k]; break
if ex:
    e = ex["explanation"]
    rows = [["ID", "Finding", "Where"]] + [[x["id"], x["text"], x["where"]] for x in e["evidence"][:5]]
    story += [KeepTogether([p("7. What a reviewer sees (verbatim output from the prototype)", H2),
                            p(f"<b>Post</b> ({ex.get('platform', '')}): \"{ex['text'][:140]}\"<br/>"
                              f"<b>Verdict:</b> {e['headline']}<br/><b>Confidence:</b> {e['confidence']}<br/>"
                              f"<b>Why:</b> {e['summary']}", BOX),
                            table(rows, [10, 128, 40])])]

story += [p("8. Triage: so reviewers are not flooded", H2), p(
    "Priority = p(fake) × <b>harm weight of the topic</b> (defence, public safety, elections, health and finance rank "
    "above general chatter) × <b>reach</b> (followers and forwarding) × <b>coordination boost</b>. Posts from one campaign "
    "collapse into a single card ('8 posts · 8 accounts'). Uncertain items go to a separate review lane, so the main "
    "queue stays clean. "
    + "In the prototype, " + ", ".join(f"{k} = {pct(v)}" for k, v in M["triage"].items() if k.startswith("precision"))
    + " of the flag queue are true fakes.")]

# results
story += [p("9. Working prototype: results on the simulated test bed", H2), p(
    f"Training feed: 1,000 posts, calibration feed: 1,500, test feed: {M['n_test']} fresh posts with {M['n_fake']} planted "
    "fakes. The test feed adds <b>families never seen in training</b>: a diffusion-like image generator, a "
    "jitter-injected voice clone, fully synthetic video, and new false claims. It also contains hard negatives: "
    "night-mode denoised photos, heavily re-shared reposts, phone-codec voice notes, edited cross-fades, low-quality "
    "video, satire, forwarded newsroom photos, fact-check posts quoting rumours, AI art labelled only in the caption, "
    "and sock-puppets that also post ordinary content. Obfuscated text is four times more common in the test feed than "
    "in training.")]
rows = [["Setting", "Precision", "Recall", "False-alarm rate", "Sent to human"],
        ["VERITAS (abstention + agreement rule + provenance rules)", pct(A["precision"]), pct(A["recall"]),
         pct(A["fpr"]), pct(A["human_review_rate"])],
        ["...on the items it decided itself", pct(AD["precision"]), pct(AD["recall"]), pct(AD["fpr"]), "-"],
        ["Ablation: same model, forced decision at p >= 0.5", pct(NA["precision"]), pct(NA["recall"]), pct(NA["fpr"]), "0%"]]
story += [table(rows, [78, 22, 22, 28, 28])]
XC = M["exact_ci95"]
story += [Spacer(1, 4), p(f"Exact (Clopper-Pearson) 95% intervals: precision {pct(XC['precision'][0])} to "
                         f"{pct(XC['precision'][1])}, recall {pct(XC['recall'][0])} to "
                         f"{pct(XC['recall'][1])}, false alarms {pct(XC['fpr'][0])} to {pct(XC['fpr'][1])}, human review "
                         f"{pct(XC['human_review'][0])} to {pct(XC['human_review'][1])}. "
                         f"AUROC of the calibrated score: <b>{A['auroc']:.3f}</b>. Recall on fake families seen in "
                         f"training: <b>{pct(M['recall_seen_fake_types'])}</b>. On <b>unseen</b> families: "
                         f"<b>{pct(M['recall_unseen_fake_types'])}</b> flagged, and <b>{pct(M['flag_or_review_unseen'])}</b> "
                         f"flagged or routed to a human (AUROC vs all authentic posts: {M['auroc_unseen_vs_all_real']:.3f}). "
                         f"Openly labelled AI images recognised as DISCLOSED AI: {M['disclosed_ai_correct']}. Proactivity: "
                         f"{M['proactivity']['fakes_flagged_before_first_report']} fakes flagged before their first simulated "
                         f"report (median lead time {M['proactivity']['median_lead_time_min']:.0f} min).", B)]
ES = M["empty_set_resolution"]; WL = M["watch_lane"]
story += [p("Keeping the human review load low", H3), p(
    f"Only <b>{pct(A['human_review_rate'])}</b> of test posts went to a person ({pct(A['human_review_rate_on_authentic'])} "
    f"of authentic posts); on a realistic feed with 2% fakes that is about <b>{pct(M['human_review_at_2pct_fakes'])}</b>. "
    "The main changes (each kept only because false alarms stayed at zero; their separate effects were not measured one by one): (1) a measurement bug in the video tool was fixed and the "
    "face-swap check replaced by an exact blended-frame test "
    f"(blends found in {FSW['blended_frames_found']} face-swaps, {FSW['false_blends_on_authentic_video']} on authentic video); "
    "(2) calibration grew to 1,500 posts; (3) when no label fits at the target error rates, the agent takes the label the "
    "calibration data supports, but may clear only media with normal physics and may accuse only at LIKELY FAKE with a "
    f"non-pixel evidence type ({ES['resolved']} posts resolved this way, {ES['cleared_but_fake']} wrongly cleared, "
    f"{ES['flagged_but_authentic']} wrongly flagged). A <b>watch lane</b> holds uncertain low-risk posts and re-scores "
    f"them when copies appear; on this feed every uncertain post was high-risk, so it held {WL['first_pass'].get('watch', 0)}. "
    "The previous version, on a smaller and different test feed, sent 10.5% of posts to review.", B)]
rows = [["Feed / modality", "n", "Precision", "Recall", "False alarms", "To human", "AUROC"]]
for k, v in per["platform"].items():
    rows.append([{"chirp": "Chirp (social)", "relay": "Relay (messaging)", "clipstream": "Clipstream (video)"}[k], v["n"],
                 pct(v["precision"]), pct(v["recall"]), pct(v["fpr"]), pct(v["abstain_rate"]), f"{v['auroc']:.3f}"])
for k, v in per["modality"].items():
    rows.append([f"modality: {k}", v["n"], pct(v["precision"]), pct(v["recall"]), pct(v["fpr"]), pct(v["abstain_rate"]),
                 f"{v['auroc']:.3f}"])
story += [p("Coverage across feed types", H3), table(rows, [50, 12, 22, 22, 24, 22, 20])]
rows = [["Modality", "Evidence group used alone (AUROC / false-alarm rate)", "Full stack"]]
for mod, r in abl.items():
    singles = "; ".join(f"{g}: {v['auroc']:.2f} / {pct(v['fpr'])}" for g, v in r.items() if g != "FULL STACK")
    fs = r["FULL STACK"]
    rows.append([mod, singles, f"{fs['auroc']:.2f} / {pct(fs['fpr'])}"])
story += [KeepTogether([p("Ablation: does stacking tools actually help? (the plan's own test)", H3), table(rows, [22, 120, 36])]), p(
    "Each evidence group was retrained alone on the same data. Where the full stack does not beat its best single "
    "group, we simplify that modality's chain. The prototype reports this per modality, not just overall.", C)]
srows = [["Scenario (generated cases, exact expected outcome)", "Passed"]] + \
    [[k.replace("->", "→"), f"{v['passed']}/{v['n']}"] for k, v in SC["scenarios"].items()]
story += [p(f"Scenario test suite: {SC['passed']:,} of {SC['total']:,} pass", H3), table(srows, [150, 28]), p(
    "Each scenario is generated fresh (random content, generator, corner, compression) and checked against one exact "
    "expectation; any failure is listed with its evidence in results/scenario_results.json. During development the suite "
    "and the evaluation caught real defects: cropped reposts of known fakes missed, an authentic photo accused on pixel "
    "evidence alone, a chance hash collision that accused an authentic photo, and logos on plain AI images wrongly "
    "treated as a camera conflict. Each was fixed (two-stage hash-plus-pixel matching, no accusation on pixels alone, "
    "conflicts only when a newsroom is credited) before these numbers.", C)]
story += [p("Honest reading of these numbers", H3), bullets([
    "These are results on <b>our own simulated test bed</b>, whose physics we wrote. They show that the "
    "<i>agent design</i> works end to end (watching, chaining, calibration, abstention, explanation, triage). They do "
    "not show real-world deepfake accuracy.",
    f"<b>The weakest link is pixel-only image forensics</b> (AUROC {abl['image']['image']['auroc']:.2f} alone). The "
    f"unseen diffusion-like generator was flagged in only {M['by_type']['G3'].get('flag', 0)} of "
    f"{sum(M['by_type']['G3'].values())} cases, with {M['by_type']['G3'].get('review', 0)} more sent to review. This is "
    f"the first slot we upgrade (Section 10).",
    "<b>Context signals are easier in simulation than in reality</b>: our false claims reuse a small set of facts, so "
    "text-only context scores near-perfectly here. In real deployments claim matching is the harder part, which is why "
    "it never decides alone (agreement rule).",
    f"<b>The reality model is a backstop, not a detector.</b> It marked {RM['unseen_fakes_marked_novel']} unseen-family "
    f"fakes and {RM['authentic_media_marked_novel']} authentic items as unlike real captures; the unseen image generator "
    "imitates sensor noise well enough to pass it. The stress test softened "
    f"{STT['softened']} verdicts, all on real fakes: on this feed it cost recall and saved no false alarm, and we keep it as "
    "insurance for real-world compression.",
    "The voice and frozen-noise video cues caught their unseen variants because those variants still break recording "
    "physics. A generator that simulates room noise would defeat them, so the learned anti-spoofing model is planned.",
    "Abstention works as intended: "
    f"{pct(M['review_lane_fake_share'])} of the items sent to humans were actually fake, so the review lane holds "
    "genuinely ambiguous cases, not obvious ones."], C)]

story += [p("10. From prototype to finale: feasible upgrades", H2), table([
    ["Slot in the chain", "Prototype (now)", "Finale upgrade (open models, fits a single RTX-class laptop GPU)"],
    ["General image artefact", "Hand-built noise and spectrum physics",
     "Frozen CLIP-feature linear probe (UnivFD-style), which generalises across generators; optional "
     "reconstruction-error signal (DIRE / AEROBLADE-style) for top-priority items only"],
    ["Face manipulation", "Face/background grain, ghost frames, identity drift",
     "Self-blended-image style detector trained on real faces only, so no fake samples are needed"],
    ["Voice", "Pitch micro-variation, vocoder band cut-off, pause noise floor",
     "Anti-spoofing model (AASIST-style, trained on ASVspoof) plus the existing physical cues"],
    ["Lip-sync", "Mouth-opening vs loudness cross-correlation",
     "SyncNet-style audio-visual embedding offset, reported in ms as now"],
    ["Text and claims", "Keyword and entity contradiction vs verified-fact store",
     "Multilingual claim matching (sentence embeddings, Indian languages) against fact-check feeds"],
    ["Watermarks", "Keyed tiled image and periodic audio marks (fictional vendors)",
     "Real vendor detectors where published (e.g. open image and audio watermark decoders); geometric resynchronisation "
     "so marks survive crop-and-rescale"],
    ["Calibration", "Class-wise conformal on a calibration feed; drift alarm",
     "Same procedure, re-run on the organisers' practice feed; re-calibration after two-reviewer agreement"],
], [33, 52, 93]), p("Training and indexing data for the upgrades come from public research datasets "
                     "(FaceForensics++, DFDC, ASVspoof, GenImage), used under their licences. The interfaces do not change: "
                     "each new model is one more tool returning measured findings, and the fusion, abstention, explanation "
                     "and triage layers stay as they are. Ablations decide whether a new tool earns its place.", C)]

story += [p("11. Responsible and secure design", H2), bullets([
    "<b>Sandbox only:</b> a synthetic city, accounts and media. No scraping, no real people, no personal data. "
    "Platform terms and privacy are respected by construction.",
    "<b>Human in the loop:</b> the agent flags and explains. It never removes content. Uncertain items always go to a "
    "person, and reviewer decisions are logged for re-calibration.",
    "<b>Accountability:</b> every tool call, timing, verdict and evidence item goes to a hash-chained, HMAC-signed audit "
    "log that a verifier script checks. Verdicts can be reproduced from the log and the signed model file.",
    "<b>Secure by default:</b> the dashboard listens on the local machine only, checks the Host header, sends strict "
    "security headers and accepts reviewer decisions only with a per-run token. Inputs pass a size and validity guard.",
    "<b>Disclosed AI is not disinformation:</b> labelled AI art with valid credentials is reported as DISCLOSED AI, not "
    "as a fake. Parody accounts are recognised.",
    "<b>Stated limits:</b> each explanation carries a known-limits line. Cues such as hand and text errors decay as "
    "generators improve, and we say so.",
    "<b>Fairness checks:</b> we report false-alarm rates per platform and per hard-negative type (compressed, denoised, "
    "phone codec). For the finale we will add per-language and per-skin-tone checks before any face model is used.",
    "<b>Open by default:</b> plain Python with a README and model card, ready to be open-sourced.",
    "<b>Scope:</b> detection and verification of deepfakes and disinformation only. No vulnerability discovery "
    "(that is Track 2)."])]

story += [p("12. How VERITAS maps to the judging criteria", H2), table([
    ["Criterion (weight)", "What we built for it", "Measured in prototype"],
    ["Detection accuracy incl. false alarms (35%)", "Calibrated fusion, conformal abstention, independent-agreement rule, "
     "provenance rules, hard negatives in training",
     f"Precision {pct(A['precision'])}, false alarms {pct(A['fpr'])} (vs {pct(NA['fpr'])} without abstention)"],
    ["Proactivity and coverage (20%)", "Continuous watcher over social, messaging and video; image, voice, video and text tools",
     f"{M['proactivity']['fakes_flagged_before_first_report']} fakes flagged before first report"],
    ["Evidence and explanation (20%)", "Located, measured findings; every sentence cited; tool trace and score breakdown shown",
     "All verdicts carry evidence IDs with frame, ms, region or case"],
    ["Robustness to unseen fakes (15%)", "Keyed watermarks, physics-based cues, one-class reality model, "
     "held-out generator families, abstention, drift alarm",
     f"Unseen families: {pct(M['recall_unseen_fake_types'])} flagged, {pct(M['flag_or_review_unseen'])} flagged or reviewed"],
    ["Responsible design and docs (10%)", "Sandbox, human-in-loop, signed audit log and model, disclosed-AI and "
     "counter-speech handling, threat model, limits, README", f"Fact-check posts flagged: {CS['flagged']}/{CS['debunk_posts']}; "
     "audit chain verified on every run"],
], [42, 78, 58])]

story += [p("13. Feasibility and plan", H2), p(
    "<b>Stack:</b> Python with numpy and Pillow (the prototype needs no GPU), a standard-library HTTP dashboard, and "
    "optional PyTorch models for the upgrades. A full run (train, calibrate, test) takes a few minutes on a laptop. "
    "<b>Roles (team of 4):</b> media forensics (image and video), voice and anti-spoofing, agent, fusion and calibration, "
    "and dashboard, evaluation and documentation. <b>Milestones:</b> (1) the prototype submitted with this abstract; "
    "(2) learned detectors plugged in as tools, with ablations; (3) calibration on the practice feed, and fairness and "
    "false-alarm audit; (4) finale: the live dashboard watching the organisers' fresh feed.")]


def deco(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(18 * mm, 10 * mm, "VERITAS · PS-01 Agentic AI Tools · abstract")
    canvas.drawRightString(192 * mm, 10 * mm, f"{doc.page}")
    canvas.restoreState()


out = os.path.join(HERE, "VERITAS_PS01_Abstract.pdf")
SimpleDocTemplate(out, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                  bottomMargin=16 * mm, title="VERITAS - PS-01 abstract").build(story, onFirstPage=deco, onLaterPages=deco)
print("wrote", out)

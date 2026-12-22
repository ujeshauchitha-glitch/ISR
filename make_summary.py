from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=20, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=4, textColor=colors.HexColor("#1f3a5f"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13)
C = ParagraphStyle("C", parent=B, fontSize=8.5, leading=11)

def p(t, s=B): return Paragraph(t, s)
def bullets(items):
    return ListFlowable([ListItem(p(i), leftIndent=12) for i in items], bulletType="bullet", start="•", leftIndent=14)
def table(rows, widths):
    data = [[p(f"<b>{c}</b>" if r == 0 else c, C) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t

s = []
s.append(p("Deepfake Detection Agent: Project Summary", H1))
s.append(p("Based on the CyberPeace Foundation ISR Innovation Hackathon brief (Defence Intelligence Summit 2027) and the design discussion so far."))

s.append(p("1. The Hackathon Brief", H2))
s.append(p("The PDF defines two tracks. The deepfake-detection goal maps to <b>Problem Statement 01: Agentic AI Tools</b> (\"Build the agent that catches the fake\")."))
s.append(p("<b>Challenge:</b> design an autonomous AI agent that proactively monitors multiple platforms (social feeds, messaging and video) to surface deepfakes and AI-generated disinformation before anyone reports them, then reasons across the evidence and returns a verdict with proof: <b>detect, verify, explain</b>."))
s.append(p("<b>What a strong agent does</b>"))
s.append(bullets([
    "Watches continuously across feed types instead of waiting for submissions.",
    "Chains several tools in sequence: reverse-image and metadata checks, voice and video artefact detection, source and provenance checks.",
    "Gives a verdict a non-expert can follow: what it found, the evidence, and how confident it is.",
    "Prioritises what to flag first, so human reviewers aren't flooded.",
]))
s.append(p("<b>Scope:</b> detection and verification of deepfakes and disinformation only (software vulnerabilities belong to Track 2, AI Kavach). "
           "<b>Test bed:</b> a simulated multi-platform feed with planted fakes; no live scraping, no real personal data."))
s.append(p("<b>Process:</b> teams of up to 4; abstract-only entry (PPT/PDF of the agent's approach); abstracts screened on soundness, feasibility and originality; finalists demo live with the agent monitoring a fresh simulated feed."))
s.append(Spacer(1, 4))
s.append(table([
    ["Judging criterion (draft weights)", "Weight"],
    ["Detection accuracy, including false alarms", "35%"],
    ["Proactivity and coverage across feed types", "20%"],
    ["Quality of evidence and explanation", "20%"],
    ["Robustness against fakes it hasn't seen", "15%"],
    ["Responsible design and documentation", "10%"],
], [130, 30]))
s.append(Spacer(1, 4))
s.append(p("<b>Rules:</b> sandbox only, original work, under-18s need guardian consent; winning systems may be required to be open-sourced."))
s.append(p("<b>Problem Statement 02 (Creator Content)</b> is a separate track about making a 30-90 second reel, video or carousel that teaches one manipulation technique (prebunking). It is not the focus of this project."))

s.append(p("2. Initial Idea and Assessment", H2))
s.append(p("<b>Idea:</b> build patterns that detect similarity to already-known AI content."))
s.append(p("<b>Assessment:</b> useful, but it cannot be the whole detector. A similarity-only approach risks false alarms on real content that resembles known fakes, is weak against fakes from new generators (the finale uses a fresh feed), and gives weak explanations (\"87% similar to fake #4,312\" is not proof a non-expert can follow)."))
s.append(p("<b>Where similarity works well</b>"))
s.append(bullets([
    "Recycled fakes: perceptual hashing (pHash), CLIP or video embeddings and audio fingerprints catch reposts even after cropping, recompression or re-captioning; this also provides the reverse-image check the brief asks for.",
    "Generator fingerprints: frequency-domain artifacts, upsampling patterns and voice-vocoder signatures (generalizes better than matching individual images, but still degrades on new models).",
    "Clustering: many accounts posting near-identical content at once is a coordinated-campaign signal.",
]))
s.append(p("<b>Data for a known-AI index (public datasets mentioned):</b> FaceForensics++, DFDC, ASVspoof (audio), GenImage."))

s.append(p("3. Proposed Cue Patterns", H2))
s.append(p("The cues proposed were: absurdity, inhuman motions, hallucinations, and overlapping frames. They are semantic and physical-plausibility cues that do not depend on knowing a specific generator."))
s.append(table([
    ["Pattern", "How to detect", "Main risk"],
    ["Absurdity (impossible objects, wrong physics, scene inconsistencies)",
     "Vision-language model over sampled frames with targeted questions (shadow direction, legible text, reflections).",
     "VLMs hallucinate too; real content can be odd (surreal edits, memes, art)."],
    ["Inhuman motion (jerky limbs, unnatural blinking, gliding gait, head/face out of sync)",
     "Pose estimation (MediaPipe/OpenPose): joint angles, constant limb lengths, velocity/acceleration limits; blink rate; lip-sync.",
     "Low frame rate, compression and fast editing cause false alarms."],
    ["Hallucinations (extra or fused fingers, garbled text, warped backgrounds, drifting identity)",
     "Hand and face landmark checks, OCR on in-frame text, identity-embedding consistency across frames.",
     "Generators keep fixing the classic hand and text errors, so these cues are time-limited."],
    ["Overlapping or ghost frames (blending, morphing, flicker)",
     "Frame differences, optical flow, temporal coherence of feature embeddings.",
     "Cross-dissolves, motion blur and compression produce the same signal."],
], [45, 75, 50]))
s.append(Spacer(1, 4))
s.append(p("<b>Design points:</b> treat each cue as a weak signal that outputs a score plus an evidence snippet, not a verdict; the cues are strong for explanation (e.g. \"at 0:12 the left hand has six fingers\", \"lip movement lags audio by 300 ms\"); state openly that these cues decay as generators improve; calibrate against real, heavily compressed and edited videos and report the false-positive rate."))

s.append(p("4. Concern: Layering Can Compound Hallucination", H2))
s.append(p("Layers can compound errors when (a) several layers use the same underlying model, so their errors are correlated and agreement is not independent confirmation, and (b) an LLM reasoning layer invents a coherent story beyond the evidence or over-trusts a weak signal."))
s.append(p("<b>Mitigations</b>"))
s.append(bullets([
    "Keep the verdict deterministic: a calibrated fusion model (logistic regression or gradient-boosted trees) over detector outputs; the LLM only explains.",
    "Prefer detectors that return measurable facts (pose-angle violations, optical-flow discontinuities, hash matches, metadata fields, lip-sync offset in ms) over VLM opinions; restrict any VLM to narrow, checkable questions that must cite a timestamp or region.",
    "Make every claim evidence-bound: the explanation may cite only findings the tools produced, with a frame or region; reject unsupported sentences.",
    "Allow an \"uncertain\" outcome that routes to a human reviewer instead of forcing a verdict.",
    "Raise confidence only on independent agreement across different evidence types (provenance, artifact, similarity); repeated VLM calls do not count as separate confirmations.",
    "Run ablations: compare each detector alone against the full stack; if the stack does not reduce false alarms, simplify.",
]))
s.append(p("The abstract can state that the LLM is used for orchestration and explanation only, with scoring by calibrated detectors."))

s.append(p("5. Better Approaches", H2))
s.append(table([
    ["Approach", "Idea", "Why better", "Cost"],
    ["Foundation-model features + light classifier (UnivFD-style)", "Pretrained embeddings (e.g. CLIP) with a simple classifier.", "Generalizes to unseen generators better than training from scratch.", "Labelled data and GPU."],
    ["Reconstruction-based (DIRE, AEROBLADE)", "Real and generated images reconstruct differently through a diffusion model or autoencoder.", "Targets how generation works, not how it looks.", "Heavy inference."],
    ["Self-supervised forgery training (Face X-ray, Self-Blended Images)", "Train on synthetic blends of real data to learn blending boundaries.", "No samples of every new deepfake needed.", "Mostly covers face swaps."],
    ["Audio-visual sync and voice anti-spoofing (SyncNet-style, AASIST)", "Speech-to-mouth match and voice artifacts.", "Covers voice and video as the brief asks.", "Weaker on silent or non-face content."],
    ["Provenance (C2PA, watermarks)", "Verify authenticity or labelling instead of guessing fakeness.", "Definitive when present.", "Most content has no credentials."],
    ["Context and propagation analysis", "Who posts, when, how it spreads, coordinated accounts, contradiction with known facts.", "Catches disinformation even with clean pixels.", "Needs feed metadata in the simulated feed."],
    ["Calibrated uncertainty (conformal prediction)", "Statistical error-rate guarantee; abstain when unsure.", "Reduces false alarms; supports triage.", "Needs a held-out calibration set."],
], [38, 50, 48, 34]))

s.append(p("6. Recommended Design", H2))
s.append(bullets([
    "<b>Core detector:</b> foundation-model features plus a reconstruction signal for visuals; anti-spoofing model plus audio-visual sync for voice and video.",
    "<b>Provenance and context:</b> check provenance first; use propagation and source signals to rank what reviewers see first.",
    "<b>Confidence:</b> wrap everything in calibrated uncertainty so the agent abstains instead of guessing.",
    "<b>LLM role:</b> orchestration and explanation only.",
    "<b>Original cues</b> (absurdity, motion, hallucination, overlapping frames): keep as human-readable evidence in the explanation, not as the detector.",
    "<b>Similarity index:</b> keep as a fast lookup for recycled fakes.",
]))
s.append(p("<b>Layered agent flow:</b> (1) Watcher ingests feeds continuously; (2) per-item tool chain: similarity lookup, metadata/EXIF/C2PA checks, general artifact detector, source and account credibility; (3) reasoning layer writes the plain-language verdict with confidence; (4) triage queue ranks flags by confidence and potential harm."))
s.append(p("<b>Mapping to judging:</b> robustness (15%) via generalizable detectors; accuracy (35%) via calibration and abstention; evidence quality (20%) via cue-based, timestamped explanations; responsible design (10%) via stated limits and low-confidence handling; proactivity (20%) via the continuous watcher across feed types."))

s.append(p("7. Open Items and Next Steps", H2))
s.append(bullets([
    "Check current benchmarks and papers to confirm which models are open and runnable at hackathon scale (not yet done; the approaches above come from general knowledge, not verified against current sources).",
    "Draft the abstract (PPT/PDF): architecture, tool chain and evaluation plan.",
    "The user's message numbered the first point \"1)\"; further points may still be coming.",
]))

SimpleDocTemplate("Deepfake_Agent_Summary.pdf", pagesize=A4, leftMargin=18*mm, rightMargin=18*mm,
                  topMargin=16*mm, bottomMargin=16*mm, title="Deepfake Detection Agent: Project Summary").build(s)
print("ok")

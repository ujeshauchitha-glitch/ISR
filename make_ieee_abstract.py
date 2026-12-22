"""Builds VERITAS_IEEE_Abstract.pdf: the abstract laid out like an IEEE conference first page.

The text matches VERITAS_IEEE_Abstract.tex (the LaTeX version for Overleaf). Numbers come from
prototype/results/metrics.json and scenario_log.txt. Run: py -3 make_ieee_abstract.py
"""
import os

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import BaseDocTemplate, Frame, FrameBreak, PageTemplate, Paragraph, Spacer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "VERITAS_IEEE_Abstract.pdf")

TITLE = ("Two Witnesses or It Didn’t Happen: An Evidence-First Agent That Catches "
         "the Fake Before Anyone Reports It")

AUTHORS = ("[Author 1], [Author 2], [Author 3], [Author 4]")
AFFIL = ("<i>Team [name]<br/>[Department], [Institution]<br/>"
         "CyberPeace Foundation ISR Innovation Hackathon, PS-01: Agentic AI Tools<br/>"
         "{[email]}</i>")

ABSTRACT = (
    "Deepfakes are cheap, rumours travel faster than fact-checks, and a detector that cries wolf "
    "soon gets ignored by its own reviewers. We present VERITAS, an autonomous agent that patrols "
    "social, messaging and video feeds and flags deepfakes and AI-generated disinformation before "
    "anyone reports them. Instead of asking one large model for its opinion, VERITAS questions every "
    "post with a cheap-first chain of forensic tools: first the embarrassingly obvious (visible "
    "generator logos, IPTC <i>trainedAlgorithmicMedia</i> tags, leftover chatbot boilerplate), then "
    "proof of origin (C2PA signatures, keyed spread-spectrum watermarks, PRNU fingerprints of "
    "registered newsroom cameras), then perceptual-hash similarity, image, voice and video physics, "
    "and coordinated-spread analysis. Each tool returns a located measurement (a frame, a millisecond "
    "offset, a pixel region, a case ID), not a vibe. A per-modality logistic fusion model with "
    "class-wise Mondrian conformal calibration keeps authentic posts at 97% coverage and lets the "
    "agent abstain instead of guessing; a one-class reality model refuses to clear media whose sensor "
    "physics looks wrong; and a FAKE verdict needs two independent types of evidence to agree. An LLM "
    "may rephrase the explanation but never scores, and any sentence that lacks a valid evidence "
    "citation is thrown out. On a fresh simulated feed of 1,000 posts with 384 planted fakes, "
    "including generator families never seen in training, VERITAS reaches 100% precision and 91.1% "
    "recall with zero false alarms on 616 authentic posts (exact 95% upper bound 0.6%), sends 3.8% of "
    "posts to a human, and flags 350 fakes before their first report. All 1,000 scenario tests pass."
)

KEYWORDS = ("deepfake detection, disinformation, agentic AI, media forensics, content provenance, "
            "C2PA, digital watermarking, conformal prediction, explainable AI, human-in-the-loop")

FOOTNOTE = ("All results come from a simulated test bed set in Velora, a fictional city whose physics "
            "we wrote ourselves. No real people were deepfaked in the making of this paper, and "
            "real-world accuracy is future work. The prototype runs offline in Python with numpy and "
            "Pillow.")

# IEEE conference geometry (US Letter): 0.75 in top, 1 in bottom, 0.625 in sides, 0.25 in gutter.
PAGE_W, PAGE_H = letter
LEFT = RIGHT = 0.625 * inch
TOP, BOTTOM = 0.75 * inch, 1.0 * inch
GUTTER = 0.25 * inch
COL_W = (PAGE_W - LEFT - RIGHT - GUTTER) / 2
HEADER_H = 2.45 * inch
FOOT_H = 0.85 * inch  # room kept for the footnote under the left column

title_s = ParagraphStyle("title", fontName="Times-Roman", fontSize=24, leading=27, alignment=TA_CENTER)
author_s = ParagraphStyle("author", fontName="Times-Roman", fontSize=11, leading=13, alignment=TA_CENTER)
affil_s = ParagraphStyle("affil", fontName="Times-Roman", fontSize=10, leading=12, alignment=TA_CENTER)
abs_s = ParagraphStyle("abs", fontName="Times-Bold", fontSize=9, leading=10.6, alignment=TA_JUSTIFY,
                       firstLineIndent=0.125 * inch)
foot_s = ParagraphStyle("foot", fontName="Times-Roman", fontSize=8, leading=9.2, alignment=TA_JUSTIFY,
                        firstLineIndent=0.125 * inch)


def draw_footnote(canvas, doc):
    canvas.saveState()
    y_rule = BOTTOM + FOOT_H - 4
    canvas.setLineWidth(0.4)
    canvas.line(LEFT, y_rule, LEFT + COL_W * 0.35, y_rule)
    p = Paragraph(FOOTNOTE, foot_s)
    _, h = p.wrap(COL_W, FOOT_H)
    p.drawOn(canvas, LEFT, y_rule - 4 - h)
    canvas.restoreState()


def build():
    body_top = PAGE_H - TOP - HEADER_H
    header = Frame(LEFT, body_top, PAGE_W - LEFT - RIGHT, HEADER_H, id="header",
                   leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    col1 = Frame(LEFT, BOTTOM + FOOT_H, COL_W, body_top - BOTTOM - FOOT_H, id="col1",
                 leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    col2 = Frame(LEFT + COL_W + GUTTER, BOTTOM, COL_W, body_top - BOTTOM, id="col2",
                 leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    doc = BaseDocTemplate(OUT, pagesize=letter, title="VERITAS: IEEE-style abstract",
                          author="Team [name]")
    doc.addPageTemplates([PageTemplate(id="first", frames=[header, col1, col2], onPage=draw_footnote)])

    story = [
        Paragraph(TITLE, title_s),
        Spacer(1, 14),
        Paragraph(AUTHORS, author_s),
        Spacer(1, 3),
        Paragraph(AFFIL, affil_s),
        FrameBreak(),
        Paragraph("<i>Abstract</i>—" + ABSTRACT, abs_s),
        Spacer(1, 8),
        Paragraph("<i>Index Terms</i>—" + KEYWORDS, abs_s),
    ]
    doc.build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    build()

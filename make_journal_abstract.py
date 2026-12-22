"""Builds VERITAS_Journal_Abstract.pdf: the abstract laid out like a journal article's first pages
(masthead, ARTICLE INFO / ABSTRACT block, introduction, references), in the style of PIDE.pdf.

The journal, publisher mark and cover are fictional and drawn here: no real publisher branding.
Numbers come from metrics.json and scenario_log.txt. Run: py -3 make_journal_abstract.py
"""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, NextPageTemplate, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "VERITAS_Journal_Abstract.pdf")
FONTS = "C:/Windows/Fonts/"

pdfmetrics.registerFont(TTFont("Pal", FONTS + "pala.ttf"))
pdfmetrics.registerFont(TTFont("Pal-B", FONTS + "palab.ttf"))
pdfmetrics.registerFont(TTFont("Pal-I", FONTS + "palai.ttf"))
pdfmetrics.registerFont(TTFont("Pal-BI", FONTS + "palabi.ttf"))
pdfmetrics.registerFontFamily("Pal", normal="Pal", bold="Pal-B", italic="Pal-I", boldItalic="Pal-BI")
pdfmetrics.registerFont(TTFont("Sans", FONTS + "arial.ttf"))
pdfmetrics.registerFont(TTFont("CMath", FONTS + "cambria.ttc", subfontIndex=1))  # for the "element of" sign

LINK = colors.HexColor("#1f6fa8")
ORANGE = colors.HexColor("#e2701d")
GREY_BOX = colors.HexColor("#ebebeb")
COVER = colors.HexColor("#8a1c1c")

JOURNAL = "Journal of Computational Lie Detection"
CITATION = JOURNAL + " 1 (2027) 000042"
RUNNING_AUTHOR = "[Author 1] et al."
IN = '<font name="CMath">\u2208</font>'

# ----------------------------------------------------------------------------- text
TITLE = ("Two witnesses or it didn\u2019t happen: an evidence-first agent that catches the deepfake "
         "before anyone reports it")
AUTHORS = "[Author 1], [Author 2], [Author 3], [Author 4]"
AFFIL = "Team [name], [Department], [Institution]"

ABSTRACT = (
    "Making a convincing fake now costs less than a cup of chai; checking one still costs a tired human "
    "an afternoon. We present VERITAS (Verification and Evidence-based Reasoning for Identifying Truth Across Sources), an autonomous agent that patrols "
    "social, messaging and video feeds and flags deepfakes and AI-generated disinformation before anyone "
    "reports them. VERITAS does not trust its gut, mostly because it does not have one. Every post is "
    "questioned by a cheap-first chain of forensic tools: first the embarrassingly obvious (generator logos "
    "left in the corner, IPTC <i>trainedAlgorithmicMedia</i> tags, chatbots that open with \u201cSure! "
    "Here\u2019s a post\u2026\u201d), then proof of origin (C2PA signatures, keyed invisible watermarks, the "
    "sensor fingerprints of registered newsroom cameras), then perceptual-hash look-ups, image, voice and "
    "video physics, and coordinated-spread analysis. Each tool must return a located measurement (frame 67, "
    "a 356 ms lip-sync lag, pixels <i>x</i> = 40\u201372), never a vibe. A per-modality logistic model with "
    "class-wise Mondrian conformal calibration protects authentic posts at 97% coverage and lets the agent "
    "say \u201cI don\u2019t know\u201d out loud; a one-class reality model refuses to clear media whose physics "
    "looks off; and nobody is called FAKE on the word of a single witness. The LLM may rephrase, but it "
    "never judges. On a fresh simulated feed of 1,000 posts with 384 planted fakes, including generator "
    "families never seen in training, VERITAS scores 100% precision and 91.1% recall with zero false alarms "
    "on 616 authentic posts (exact 95% upper bound 0.6%), sends just 3.8% of posts to a human, and flags 350 "
    "fakes before their first user report, with a median head start of 16 minutes. All 1,000 scenario "
    "tests pass."
)

EVIDENCE_TYPES = ["Provenance", "Watermark", "Similarity", "Artefact", "Context"]
KEYWORDS = ["Deepfake detection", "Agentic AI", "Conformal prediction", "Content provenance",
            "Media forensics", "Not crying wolf"]

INTRO = [
    "Every disinformation team eventually builds the same detector: brilliant on last month\u2019s generator, "
    "hysterical about this month\u2019s night-mode photos. Heavy recompression, phone-call codecs and editing "
    "cross-fades all look \u2018synthetic\u2019 to a naive classifier, and every false alarm spends a little of "
    "the reviewers\u2019 trust, the one resource a moderation team cannot buy more of. The brief behind this "
    "work [1] asks for something harder than a classifier: an agent that watches social, messaging and video "
    "feeds continuously, chains several tools in sequence, explains its verdict to a non-expert, and decides "
    "what people should look at first.",

    "VERITAS treats detection as a court case rather than a vibe check. The tools are witnesses, and they may "
    "testify only to measured facts with a locator: a frame number, a lip-sync offset in milliseconds, a pixel "
    "region, a fact-check case ID. A small calibrated fusion model weighs the testimony, and the verdict is a "
    "prediction set rather than a single label [2,3]. For a post <i>x</i> with nonconformity score "
    "<i>s</i>(<i>x</i>, <i>y</i>), the agent keeps every label that clears its own class-specific threshold:",
]
EQ1 = ("\u0393(<i>x</i>) = { <i>y</i> " + IN + " {real, fake} : <i>s</i>(<i>x</i>, <i>y</i>) \u2264 "
       "\u03c4<sub><i>y</i></sub> },")
AFTER_EQ1 = (
    "where \u03c4<sub>real</sub> and \u03c4<sub>fake</sub> are calibrated separately on a held-out feed, so "
    "that authentic posts keep their label with probability at least 0.97 and fakes with at least 0.90. The "
    "asymmetry is deliberate: the bound on wrongly accusing real content does not depend on how the fakes "
    "behave. When \u0393(<i>x</i>) is ambiguous, VERITAS does not guess; the post goes to a person. Flagged "
    "posts are then ranked by"
)
EQ2 = ("priority(<i>x</i>) = <i>p</i>(fake | <i>x</i>) \u00b7 <i>h</i>(topic) \u00b7 <i>r</i>(reach) "
       "\u00b7 <i>c</i>(coordination),")
AFTER_EQ2 = ("so a dam-collapse rumour forwarded by 22 accounts within half an hour outranks a mildly "
             "suspicious sunset. The contributions of this paper are as follows:")

CONTRIBUTIONS = [
    ("i)", "A cheap-first, early-exit tool chain over image, voice, video and text that checks the free, "
           "obvious signals and the cryptographic or physical proof of origin [4,5] before it spends compute "
           "on forensics, and logs every check it skips."),
    ("ii)", "A two-witness rule: a FAKE verdict needs at least two independent evidence types to agree, so a "
            "single fragile cue can never accuse anyone on its own."),
    ("iii)", "An explainer in which every sentence cites evidence, and an LLM whose drafts are thrown out if "
             "any sentence cites missing evidence or adds a number the tools never measured."),
    ("iv)", "A tamper-evident trail: a hash-chained, HMAC-signed audit log and a signature-checked model "
            "file, so nobody, including us, can quietly edit a verdict afterwards."),
    ("v)", "An honest evaluation on a simulated test bed with unseen generator families, hard negatives "
           "(night-mode photos, phone codecs, fact-check posts that quote the rumour) and 1,000 scenario tests."),
]
SPOILER = (
    "Spoiler: not every witness is equally reliable. The weakest is pixel-only image forensics, which caught "
    "only 35 of 52 fakes from the unseen diffusion-like generator. It is the first slot we plan to upgrade, "
    "with learned detectors plugged in as additional witnesses rather than as a new judge."
)

REFERENCES = [
    "CyberPeace Foundation, Problem Statement 01: Agentic AI Tools, ISR Innovation Hackathon, Defence "
    "Intelligence Summit 2027.",
    "V. Vovk, A. Gammerman, G. Shafer, Algorithmic Learning in a Random World, Springer, New York, 2005.",
    "A.N. Angelopoulos, S. Bates, A gentle introduction to conformal prediction and distribution-free "
    "uncertainty quantification, arXiv:2107.07511, 2021.",
    "J. Luk\u00e1\u0161, J. Fridrich, M. Goljan, Digital camera identification from sensor pattern noise, "
    "IEEE Trans. Inf. Forensics Secur. 1 (2) (2006) 205\u2013214.",
    "Coalition for Content Provenance and Authenticity (C2PA), C2PA Technical Specification.",
]

FOOTER = [
    ("<i>E-mail address:</i> [email]", colors.black),
    ("doi: pending (the reviewers are still looking for a second independent witness)", LINK),
    ("Received 10 December 2026; Revised 12 December 2026, after the stress test softened two adjectives; "
     "Accepted when two independent evidence types agreed", colors.black),
    ("\u00a9 2026 Team [name]. Velora, its newsrooms and its dam are fictional; no real people were "
     "deepfaked in the making of this paper.", colors.black),
]

# ----------------------------------------------------------------------------- geometry
PAGE_W, PAGE_H = A4
MARGIN = 50
W = PAGE_W - 2 * MARGIN
MAST_TOP = PAGE_H - 58          # thin rule above the masthead
MAST_H = 100
THICK_RULE_Y = MAST_TOP - MAST_H - 8
FOOTER_TOP = 112                # page 1 body stops above the footer block

# ----------------------------------------------------------------------------- styles
def st(name, font="Pal", size=9, lead=None, align=TA_JUSTIFY, **kw):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=lead or size * 1.28,
                          alignment=align, **kw)

title_s = st("title", size=16.5, lead=20.5, align=TA_LEFT, rightIndent=90)
author_s = st("author", size=11, align=TA_LEFT)
affil_s = st("affil", font="Pal-I", size=7, align=TA_LEFT)
label_s = st("label", size=7.5, align=TA_LEFT)
info_s = st("info", size=7.5, lead=9.4, align=TA_LEFT)
info_i = st("info_i", font="Pal-I", size=7.5, lead=9.4, align=TA_LEFT)
abs_s = st("abs", size=8, lead=10.2)
h1 = st("h1", font="Pal-B", size=9, align=TA_LEFT, spaceBefore=4, spaceAfter=6)
body = st("body", size=9, lead=11.6, firstLineIndent=12, spaceAfter=0)
body_ni = st("body_ni", size=9, lead=11.6)
eq_s = st("eq", size=9.5, lead=12, align=TA_CENTER)
eqn_s = st("eqn", size=9, align=2)  # right
contrib_lbl = st("clbl", font="Pal-B", size=9, lead=11.6, align=TA_LEFT)
ref_s = st("ref", size=7.5, lead=9.4)


def spaced(word):
    """'ABSTRACT' -> 'A B S T R A C T', the letter-spaced section labels of the layout."""
    return "&nbsp;&nbsp;&nbsp;".join(" ".join(part) for part in word.split())


def rule(width=0.6, color=colors.HexColor("#8c8c8c"), before=0, after=0):
    return HRFlowable(width="100%", thickness=width, color=color, spaceBefore=before, spaceAfter=after)


def equation(text, number):
    t = Table([[Paragraph(text, eq_s), Paragraph(f"({number})", eqn_s)]], colWidths=[W - 40, 40])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def hanging(rows, label_w, label_style, text_style):
    t = Table([[Paragraph(a, label_style), Paragraph(b, text_style)] for a, b in rows],
              colWidths=[label_w, W - label_w])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


# ----------------------------------------------------------------------------- page furniture
def draw_logo(c, x0, y0, w, h):
    """A drawn eye ('veritas' means sight) above an orange wordmark."""
    cx, cy = x0 + w / 2, y0 + h * 0.62
    ew, eh = 74, 38
    c.setStrokeColor(colors.HexColor("#333333"))
    c.setLineWidth(1.6)
    p = c.beginPath()
    p.moveTo(cx - ew / 2, cy)
    p.curveTo(cx - ew / 4, cy + eh / 2 + 4, cx + ew / 4, cy + eh / 2 + 4, cx + ew / 2, cy)
    p.curveTo(cx + ew / 4, cy - eh / 2 - 4, cx - ew / 4, cy - eh / 2 - 4, cx - ew / 2, cy)
    c.drawPath(p, stroke=1, fill=0)
    for dx, length in [(-24, 7), (-12, 9), (0, 10), (12, 9), (24, 7)]:   # lashes
        top = cy + eh / 2 - abs(dx) * 0.25
        c.line(cx + dx, top, cx + dx * 1.15, top + length)
    c.setFillColor(ORANGE)
    c.circle(cx, cy, 12.5, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#1d1d1d"))
    c.circle(cx, cy, 5.5, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.circle(cx + 3.5, cy + 4, 2.2, stroke=0, fill=1)
    c.setFillColor(ORANGE)
    c.setFont("Pal-B", 17)
    c.drawCentredString(cx, y0 + 6, "VERITAS")


def draw_cover(c, x0, y0, w, h):
    """A tiny journal cover: a grid of posts, one of them caught under the magnifier."""
    c.setFillColor(COVER)
    c.rect(x0, y0, w, h, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Pal-B", 4.6)
    for i, line in enumerate(["JOURNAL OF", "COMPUTATIONAL", "LIE DETECTION"]):
        c.drawString(x0 + 5, y0 + h - 10 - i * 5.6, line)
    cell, gap = 8, 2.4
    gx, gy = x0 + 9, y0 + 22
    for r in range(4):
        for col in range(4):
            c.setFillColor(ORANGE if (r, col) == (2, 1) else colors.HexColor("#d9c7c7"))
            c.rect(gx + col * (cell + gap), gy + r * (cell + gap), cell, cell, stroke=0, fill=1)
    fx, fy = gx + 1 * (cell + gap) + cell / 2, gy + 2 * (cell + gap) + cell / 2
    c.setStrokeColor(colors.white)
    c.setLineWidth(1.3)
    c.circle(fx, fy, 8, stroke=1, fill=0)
    c.line(fx + 5.7, fy - 5.7, fx + 13, fy - 13)
    c.setFillColor(colors.white)
    c.setFont("Pal", 4.2)
    c.drawString(x0 + 5, y0 + 6, "VOL 1 \u00b7 2027")


def first_page(c, doc):
    c.saveState()
    c.setFont("Pal", 7.5)
    c.setFillColor(LINK)
    c.drawCentredString(PAGE_W / 2, PAGE_H - 38, CITATION)

    c.setStrokeColor(colors.HexColor("#9a9a9a"))
    c.setLineWidth(0.5)
    c.line(MARGIN, MAST_TOP, PAGE_W - MARGIN, MAST_TOP)

    logo_w, cover_w = 108, 66
    draw_logo(c, MARGIN, MAST_TOP - MAST_H, logo_w, MAST_H - 6)
    draw_cover(c, PAGE_W - MARGIN - cover_w, MAST_TOP - MAST_H + 2, cover_w, MAST_H - 8)

    bx, bw = MARGIN + logo_w + 6, W - logo_w - cover_w - 18
    c.setFillColor(GREY_BOX)
    c.rect(bx, MAST_TOP - MAST_H + 2, bw, MAST_H - 8, stroke=0, fill=1)
    mid = bx + bw / 2
    a, b = "Contents verified by ", "two independent evidence types"
    c.setFont("Pal", 8)
    total = c.stringWidth(a + b, "Pal", 8)
    c.setFillColor(colors.black)
    c.drawString(mid - total / 2, MAST_TOP - 18, a)
    c.setFillColor(LINK)
    c.drawString(mid - total / 2 + c.stringWidth(a, "Pal", 8), MAST_TOP - 18, b)
    c.setFillColor(colors.black)
    c.setFont("Pal", 17.5)
    c.drawCentredString(mid, MAST_TOP - 55, JOURNAL)
    a, b = "journal homepage: ", "http://localhost:8765"
    c.setFont("Sans", 7.5)
    total = c.stringWidth(a + b, "Sans", 7.5)
    c.drawString(mid - total / 2, MAST_TOP - 84, a)
    c.setFillColor(LINK)
    c.drawString(mid - total / 2 + c.stringWidth(a, "Sans", 7.5), MAST_TOP - 84, b)

    c.setStrokeColor(colors.black)
    c.setLineWidth(2.2)
    c.line(MARGIN, THICK_RULE_Y, PAGE_W - MARGIN, THICK_RULE_Y)

    # footer block
    c.setLineWidth(0.4)
    c.line(MARGIN, FOOTER_TOP - 10, MARGIN + 100, FOOTER_TOP - 10)
    y = FOOTER_TOP - 22
    for text, color in FOOTER:
        p = Paragraph(text, st("f", size=7, lead=8.6, align=TA_LEFT, textColor=color))
        _, h = p.wrap(W, 40)
        p.drawOn(c, MARGIN, y - h + 8.6)
        y -= h + 1.5
    page_number(c)
    c.restoreState()


def later_page(c, doc):
    c.saveState()
    c.setFont("Pal-I", 7.5)
    c.setFillColor(colors.black)
    c.drawString(MARGIN, PAGE_H - 40, RUNNING_AUTHOR)
    c.drawRightString(PAGE_W - MARGIN, PAGE_H - 40, CITATION)
    page_number(c)
    c.restoreState()


def page_number(c):
    c.setFont("Pal", 8)
    c.setFillColor(colors.black)
    c.drawCentredString(PAGE_W / 2, 30, str(c.getPageNumber()))


# ----------------------------------------------------------------------------- story
def front_matter():
    left = [Paragraph(spaced("ARTICLE INFO"), label_s), rule(0.4, colors.black, 3, 5),
            Paragraph("<i>Evidence types:</i>", info_s)] + \
           [Paragraph(e, info_s) for e in EVIDENCE_TYPES] + \
           [Spacer(1, 7), Paragraph("<i>Keywords:</i>", info_s)] + \
           [Paragraph(k, info_s) for k in KEYWORDS]
    right = [Paragraph(spaced("ABSTRACT"), label_s), rule(0.4, colors.black, 3, 5),
             Paragraph(ABSTRACT, abs_s)]
    lw = W * 0.30
    t = Table([[left, "", right]], colWidths=[lw, W * 0.045, W - lw - W * 0.045])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def story():
    s = [Paragraph(TITLE, title_s), Spacer(1, 9),
         Paragraph(AUTHORS, author_s), Spacer(1, 5),
         Paragraph(AFFIL, affil_s), Spacer(1, 10),
         rule(0.6, before=0, after=12),
         front_matter(),
         rule(0.6, before=4, after=14),
         Paragraph("1. Introduction", h1)]
    s += [Paragraph(p, body) for p in INTRO]
    s += [equation(EQ1, 1), Paragraph(AFTER_EQ1, body_ni), equation(EQ2, 2),
          Paragraph(AFTER_EQ2, body_ni), Spacer(1, 6),
          hanging(CONTRIBUTIONS, 26, contrib_lbl, body_ni), Spacer(1, 6),
          Paragraph(SPOILER, body), Spacer(1, 12),
          Paragraph("References", h1),
          hanging([(f"[{i}]", r) for i, r in enumerate(REFERENCES, 1)], 18, ref_s, ref_s)]
    return s


def build():
    body_top = THICK_RULE_Y - 16
    f1 = Frame(MARGIN, FOOTER_TOP, W, body_top - FOOTER_TOP, id="f1",
               leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f2 = Frame(MARGIN, 52, W, PAGE_H - 62 - 52, id="f2",
               leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc = BaseDocTemplate(OUT, pagesize=A4, title="VERITAS: two witnesses or it didn't happen",
                          author="Team [name]")
    doc.addPageTemplates([PageTemplate(id="first", frames=[f1], onPage=first_page),
                          PageTemplate(id="later", frames=[f2], onPage=later_page)])
    doc.build([NextPageTemplate("later")] + story())
    print("wrote", OUT)


if __name__ == "__main__":
    build()

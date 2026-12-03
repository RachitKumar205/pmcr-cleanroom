"""Build the panel presentation from template_fg.pptx (the Modulo template set in Franklin Gothic).

    python3 build_deck.py  ->  PCMAnalysis_Saurabh_Panel3.pptx
"""
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = "PCMAnalysis_Saurabh_Panel3.pptx"
DK = RGBColor(0x3B, 0x45, 0x46)      # template dark teal-grey (dk2)
ACC = RGBColor(0xB3, 0x60, 0x41)     # accent1, terracotta
SLATE = RGBColor(0x6F, 0x81, 0x85)   # accent2
PINK = RGBColor(0xF2, 0xE0, 0xDA)    # the template's section tint
PALE = RGBColor(0xE3, 0xE7, 0xE7)    # the template's content background
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x6B, 0x77, 0x78)   # secondary text
RULE = RGBColor(0xD0, 0xD5, 0xD5)
# One type scale for the whole deck (pt). Hierarchy comes from size and colour, not weight.
T_STAT, T_LEAD, T_BODY, T_SMALL, T_CAP = 40, 20, 17, 15, 13
# Content frame (in), aligned to the title text.
X0, X1, Y0, Y1 = 0.68, 12.65, 2.0, 6.85
CW = X1 - X0

prs = Presentation("template_fg.pptx")   # the Modulo template with Franklin Gothic and mixed-case titles
BODY_FONT, STRONG_FONT = "Franklin Gothic Book", "Franklin Gothic Demi"


def strong(run, on):
    """Emphasis uses the Demi cut of the family, not a synthesised bold."""
    run.font.bold = False
    if on:
        run.font.name = STRONG_FONT
L = {l.name: l for l in prs.slide_layouts}


def ph(slide, idx):
    return next(p for p in slide.placeholders if p.placeholder_format.idx == idx)


def bullets(shape, items, size=T_BODY, color=DK, space=10):
    tf = shape.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        level, text = (it if isinstance(it, tuple) else (0, it))
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = Pt(space)
        parts = text.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size = Pt(size - (2 if level else 0))
            strong(r, bool(i % 2))
            if color is not None:
                r.font.color.rgb = color


def textbox(slide, x, y, w, h, text, size=14, bold=False, color=DK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        parts = line.split("**")
        for j, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size = Pt(size)
            strong(r, bold or bool(j % 2))
            r.font.italic = italic
            r.font.color.rgb = color
    return tb


def card(slide, x, y, w, h, head, body, fill=PALE, head_color=DK, body_size=T_BODY - 1, head_size=T_LEAD - 2):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    textbox(slide, x + 0.28, y + 0.28, w - 0.56, 0.4, head, size=head_size, bold=True, color=head_color)
    tb = textbox(slide, x + 0.28, y + 0.28 + head_size / 72 * 2.1, w - 0.56, h - 1.0, "", size=body_size)
    bullets(tb, body, size=body_size, color=MUTED, space=9)


def stat(slide, x, y, w, number, label, color=DK, num_size=T_STAT, fill=None, h=1.5):
    if fill is not None:
        s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        s.fill.solid()
        s.fill.fore_color.rgb = fill
        s.line.fill.background()
        s.shadow.inherit = False
    pad = 0.24 if fill is not None else 0.0
    textbox(slide, x + pad, y + pad * 0.7, w - 2 * pad, 0.8, number, size=num_size, bold=True, color=color)
    textbox(slide, x + pad, y + pad * 0.7 + num_size / 72 * 1.3, w - 2 * pad, 0.7, label, size=T_SMALL, color=MUTED)


def bar_chart(slide, x, y, w, h, cats, series, colors=None, horizontal=False, number_format='0.0', legend=True,
              point_colors=None, vmin=None, vmax=None, font=13):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = False
    ch.font.size = Pt(font)
    ch.font.name = BODY_FONT
    ch.font.color.rgb = DK
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(font)
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.overlap = -10
    pl.has_data_labels = True
    pl.data_labels.number_format = number_format
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(font)
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(pl.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = (colors or [SLATE, ACC, DK])[i]
        s.invert_if_negative = False
        if point_colors:
            for j, c in enumerate(point_colors):
                pt = s.points[j]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = c
            from lxml import etree
            ns = "http://schemas.openxmlformats.org/drawingml/2006/chart"
            for dpt in s._element.findall("{%s}dPt" % ns):
                if dpt.find("{%s}invertIfNegative" % ns) is None:
                    el = etree.Element("{%s}invertIfNegative" % ns)
                    el.set("val", "0")
                    dpt.insert(1, el)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RULE
    va.tick_labels.font.color.rgb = MUTED
    ch.category_axis.tick_labels.font.color.rgb = DK
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(font)
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(font)
    ca.format.line.color.rgb = SLATE
    ca.has_major_gridlines = False
    if horizontal:
        ca.reverse_order = True
        from pptx.enum.chart import XL_TICK_LABEL_POSITION
        ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return ch


def picture(slide, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def table(slide, x, y, w, h, rows, col_w, size=T_SMALL, head_fill=DK):
    gt = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    t = gt.table
    tblPr = gt._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0")
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.14)
            c.margin_top = c.margin_bottom = Inches(0.09)
            c.fill.solid()
            c.fill.fore_color.rgb = head_fill if i == 0 else (PALE if i % 2 else WHITE)
            tf = c.text_frame
            tf.word_wrap = True
            parts = val.split("**")
            p = tf.paragraphs[0]
            for k, part in enumerate(parts):
                if not part:
                    continue
                r = p.add_run()
                r.text = part
                r.font.size = Pt(size)
                strong(r, (i == 0) or bool(k % 2))
                r.font.color.rgb = WHITE if i == 0 else (DK if (j == 0 or k % 2) else MUTED)
    return t


def new(layout, title, notes=None, kicker=None):
    s = prs.slides.add_slide(L[layout])
    ph(s, 0).text = title
    for p_ in ph(s, 0).text_frame.paragraphs:
        for r_ in p_.runs:
            r_.font.size = Pt(32)
    if kicker:
        textbox(s, X0, 0.72, 8.0, 0.3, kicker, size=T_CAP, color=MUTED)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    n = len(prs.slides)
    textbox(s, 11.65, 7.0, 1.0, 0.3, str(n), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


def chevrons(slide, labels, y=Y0, h=0.8):
    w = (CW - 0.3 * (len(labels) - 1)) / len(labels)
    for i, lab in enumerate(labels):
        x = X0 + i * (w + 0.3)
        sh = slide.shapes.add_shape(MSO_SHAPE.PENTAGON if i < len(labels) - 1 else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = DK
        sh.line.fill.background()
        sh.shadow.inherit = False
        textbox(slide, x + 0.28, y, w - 0.8, h, lab, size=T_LEAD - 2, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    return w


def caption(slide, x, y, w, text):
    return textbox(slide, x, y, w, 0.3, text, size=T_CAP, color=MUTED)


# ------------------------------------------------------------------ 1 title
s = prs.slides[0]
ph(s, 0).text = "Prototype Correlation Matching Is Not Correspondence"
for p_ in ph(s, 0).text_frame.paragraphs:
    for r_ in p_.runs:
        r_.font.size = Pt(44)
sub = ph(s, 1)
tf = sub.text_frame
for i, (line, size, bold) in enumerate([
        ("A controlled re-implementation of PMCR for unseen-organ few-shot MRI segmentation", 18, False),
        ("Rachit Kumar 2310110234    Ayan Pande 2310110074", 15, True),
        ("Supervised by Dr. Saurabh Janardan Shigwan", 15, False),
        ("B.Tech Computer Science and Engineering, Shiv Nadar University    Panel 3", 13, False)]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(6)
    r = p.add_run()
    r.text = line
    r.font.size = Pt(size)
    strong(r, bold)
s.notes_slide.notes_text_frame.text = ("We set out to build on PMCR, a 2024 method for few-shot medical image segmentation. "
                                       "It did not reproduce, and this talk is about why and what we found works.")

# ------------------------------------------------------------------ 2 introduction
s = new("Content", "Introduction",
        "Define the task: one labelled support image, segment the query. The unseen-organ case is the hard one. "
        "PMCR adds two components to a prototype network and reports a large gain.")
b = ph(s, 1)
b.left, b.top, b.width, b.height = Inches(0.58), Inches(Y0), Inches(7.6), Inches(4.6)
bullets(b, [
    "Few-shot segmentation labels an organ in a query scan from one labelled support scan",
    "The hard case is an organ the model never saw labelled in training",
    "Prototype networks compare each query pixel with prototypes pooled from the support",
    "PMCR (2024) adds a transport loss, PCM, and a graph refinement, CRR",
    "It reports a large gain on unseen abdominal organs",
], size=T_LEAD, space=14)
stat(s, 8.9, Y0, 3.75, "81.53", "Dice reported for PMCR, unseen organs", fill=WHITE, h=1.75)
stat(s, 8.9, Y0 + 2.05, 3.75, "73.02", "Dice reported for SSL-ALPNet, same setting", color=MUTED, fill=WHITE, h=1.75)

# ------------------------------------------------------------------ 3 problem statement
s = new("Title Only", "Problem statement and motivation",
        "We implemented PMCR twice, independently, and it scored below its own baseline. The question became why, "
        "and what does help an organ the model has never seen.")
cw = (CW - 0.6) / 3
for i, (head_, body_) in enumerate([
        ("What PMCR claims", ["+8.5 Dice over SSL-ALPNet on organs never labelled in training", "1.67 of those points credited to PCM"]),
        ("What we found", ["Two independent implementations scored below their own baseline", "No code was released, and the transport marginals are not given"]),
        ("Why it matters", ["Work that extends PMCR inherits its gains unchecked", "Its protocol never scores slices without the organ"])]):
    card(s, X0 + i * (cw + 0.3), Y0, cw, 2.9, head_, body_)
caption(s, X0, 5.35, CW, "Three questions")
for i, q in enumerate(["Does PMCR reproduce", "Why not", "What does help an unseen organ"]):
    textbox(s, X0 + i * (cw + 0.3), 5.7, 0.5, 0.6, str(i + 1), size=T_STAT - 12, bold=True, color=ACC if i == 0 else DK)
    textbox(s, X0 + i * (cw + 0.3) + 0.5, 5.78, cw - 0.5, 0.6, q, size=T_LEAD, color=DK)

# ------------------------------------------------------------------ 4 literature review
s = new("Title Only", "Literature review",
        "Prototype methods from PANet to PMCR, and the re-evaluation literature that motivates checking variance, "
        "protocol and which component earns the credit.")
table(s, X0, Y0, CW, 4.6, [
    ["Work", "Idea", "Relevance to this study"],
    ["PANet [1]", "Masked-average prototypes, cosine similarity", "The prototype-matching idea all later methods share"],
    ["SSL-ALPNet [2]", "Local prototypes, superpixel self-supervision", "Our baseline, and the source of the chunked protocol"],
    ["ADNet [3]", "3D supervoxels, one foreground prototype, learned threshold", "Source of our folds and of whole-volume evaluation (EP2)"],
    ["Q-Net, CAT-Net, RPT [5-7]", "Query-informed prototypes, cross-attention", "Other ways to bring the query into matching"],
    ["**PMCR [4]**", "PCM transport loss and CRR graph refinement", "**The method under study.** No variance, control target or code"],
    ["Re-evaluation studies [8-11]", "Matched training and evaluation shrink reported gains", "We check variance, protocol and credit assignment"],
], col_w=[2.9, 4.6, CW - 7.5], size=15)

# ------------------------------------------------------------------ 5 gaps and novelty
s = new("Comparison", "Research gaps and novelty",
        "Left: what the PMCR paper leaves open. Right: what this project contributes.")
ph(s, 1).text = "Gaps in the PMCR study"
ph(s, 3).text = "Our contributions"
bullets(ph(s, 15), [
    "The gap between patients that motivates PCM is never measured",
    "The ablation reports no variance and no control target",
    "The protocol scores only slices that contain the organ",
    "The transport objective cannot be solved as printed",
], size=T_BODY + 1, space=14)
bullets(ph(s, 16), [
    "A proof that PCM's target is diagonal for any two images",
    "A controlled study with deliberately wrong targets, 29 arms",
    "An ablation that isolates CRR's gain in a static kernel",
    "A recall-precision reading of every arm",
    "A contrastive matching loss built from PCM's failures",
], size=T_BODY + 1, space=14)

# ------------------------------------------------------------------ 6 methodology: study pipeline
s = new("Title Only", "Study pipeline", kicker="Methodology    1 of 2", notes=
        "Three stages. Reproduce in two independent implementations, dissect each component in a controlled "
        "implementation where arms differ in one thing only, then test what does help.")
w = chevrons(s, ["1  Reproduce", "2  Dissect", "3  Improve"])
for i, (head_, pts) in enumerate([
        ("Implementations A and B", ["The paper's recipe and protocol", "Each organ held out in turn", "Frozen probes of each PCM stage"]),
        ("Controlled implementation", ["10,000 base updates, then 5,000 per arm", "One episode stream shared by all arms", "Sham and detached PCM controls"]),
        ("Unseen-organ factors", ["Frozen matching between patients", "Recall-precision curve of every arm", "Contrastive matching loss"])]):
    card(s, X0 + i * (w + 0.3), Y0 + 1.0, w, 2.75, head_, pts)
textbox(s, X0, 6.1, CW, 0.6, "Every contrast is a paired Dice difference over 19 query patients, with a 95% patient-bootstrap interval", size=T_BODY, color=DK)

# ------------------------------------------------------------------ 7 methodology: PMCR under test
s = new("Title Only", "PMCR and our variant", kicker="Methodology    2 of 2", notes=
        "PCM is a training-only auxiliary loss. Its reference, in red, is what we analyse. CRR changes the features used "
        "for prediction. Our variant, in blue, adds an identity path and refines only the query.")
picture(s, "assets/method.png", X0, Y0, w=CW)
textbox(s, X0, 6.25, CW, 0.6, "PCM (top) is a training-only loss. CRR (bottom) refines the features. Blue marks our variant, an identity path on the query only", size=T_SMALL, color=MUTED)

# ------------------------------------------------------------------ 8 dataset and evaluation
s = new("Two Content", "CHAOS MRI, right kidney unseen", kicker="Dataset and evaluation", notes=
        "CHAOS abdominal MRI. The right kidney is the unseen organ and every training slice containing it is removed. "
        "We evaluate on the whole volume, which counts false positives on slices without the organ.")
bullets(ph(s, 15), [
    "CHAOS T2-SPIR abdominal MRI, labelled for liver, both kidneys and spleen",
    "Right kidney held out, and its slices removed from training (Setting 2)",
    "Five folds from ADNet",
], size=T_BODY, space=12)
bullets(ph(s, 16), [
    "Dice, averaged per patient",
    "EP2 scores the whole volume. PMCR's protocol scores only slices with the organ",
    "Paired difference with a 95% bootstrap interval",
    "Recall-precision curve of the baseline",
], size=T_BODY, space=12)
tw = (CW - 0.9) / 4
for i, (n, lab) in enumerate([("20", "MRI scans"), ("5", "folds"), ("19", "query patients"), ("29", "ablation arms")]):
    stat(s, X0 + i * (tw + 0.3), 5.3, tw, n, lab, num_size=32, fill=WHITE, h=1.45)

# ------------------------------------------------------------------ 9 result: reproduction
s = new("Title Only", "PMCR is below its own baseline", kicker="Results    1 of 6", notes=
        "Implementation A, the paper's protocol. PMCR is below its baseline in both settings, and far from the reported "
        "numbers. Implementation B agreed: adding PCM took Dice from 87 to 9 on one fold.")
caption(s, X0, Y0 - 0.05, 7.3, "Mean Dice (%) over four organs, Implementation A")
bar_chart(s, X0 - 0.1, Y0 + 0.25, 7.5, Y1 - Y0 - 0.25, ["Setting 1", "Setting 2"],
          [("Baseline (ours)", (69.7, 57.5)), ("PMCR (ours)", (45.2, 47.8)), ("PMCR (reported)", (87.37, 81.53))],
          colors=[SLATE, ACC, RGBColor(0xC9, 0xCF, 0xCF)], vmin=0, vmax=100)
for i, (n, lab) in enumerate([("19 of 20", "Setting-1 cells below the baseline"), ("16 of 20", "Setting-2 cells below the baseline"),
                              ("30 of 32", "prostate MRI cells below the baseline")]):
    stat(s, 8.6, Y0 + 0.25 + i * 1.5, 4.05, n, lab, num_size=34)

# ------------------------------------------------------------------ 10 result: PCM
s = new("Title Only", "PCM's target contains no label", kicker="Results    2 of 6", notes=
        "The reference is the product of the two prototype sets. By the orthogonality of singular vectors it equals the "
        "diagonal matrix of singular values, for any two images. With the reference detached, a deliberately wrong target "
        "does as well as the true one.")
picture(s, "assets/eq.png", X0, Y0, h=0.52)
textbox(s, X0, Y0 + 0.75, 6.9, 0.4, "Diagonal for every pair of images. The query mask never enters it", size=T_BODY, color=DK)
picture(s, "assets/fig_pcm.png", X0, Y0 + 1.3, w=6.9)
caption(s, X0, 6.15, 6.9, "One right-kidney episode. The query modes spread over kidney, liver and other tissue, and the target (right) is still diagonal")
table(s, 8.0, Y0, X1 - 8.0, 3.2, [
    ["Unseen-kidney Dice", "Change"],
    ["Spectral PCM against baseline", "**−10.14**"],
    ["Live reference, true against sham", "+12.47"],
    ["Detached reference, true against sham", "**−5.92**"],
    ["Label-informed target against its sham", "−1.02"],
    ["Added to query refinement", "**−11.17**"],
], col_w=[3.45, X1 - 8.0 - 3.45], size=14)
bullets(textbox(s, 8.0, 5.55, X1 - 8.0, 1.3, "", size=T_SMALL), [
    "The live gap is gradient size. The sham's loss is about 20 times larger",
    "Segmentation loss was higher with PCM in 70 of 70 matched pairs",
], size=T_SMALL, color=MUTED, space=6)

# ------------------------------------------------------------------ 11 result: CRR
s = new("Title Only", "A static kernel carries the gain", kicker="Results    3 of 6", notes=
        "CRR as printed gains nothing. With an identity path on the query only it gains 5.2. A static kernel with no graph "
        "gains 4.1 in every fold, so the graph contributes nothing. With a foreground-weighted loss it gains 6.9.")
caption(s, X0, Y0 - 0.05, 7.6, "Paired Dice difference against the baseline, unseen right kidney")
bar_chart(s, X0 - 0.1, Y0 + 0.25, 7.8, Y1 - Y0 - 0.25,
          ["CRR as printed", "Residual, support and query", "Residual, query only, gated", "Static kernel, no graph", "Static kernel, foreground x2 loss"],
          [("Unseen-kidney Dice change", (0.16, 0.51, 5.21, 4.11, 6.89))], horizontal=True, number_format='+0.00',
          point_colors=[SLATE, SLATE, SLATE, ACC, ACC], vmin=0, vmax=8)
stat(s, 8.9, Y0 + 0.25, 3.75, "+6.89", "largest unseen-organ gain in the study, 95% CI +1.81 to +12.29", color=ACC)
bullets(textbox(s, 8.9, Y0 + 2.0, 3.75, 2.8, "", size=T_SMALL + 1), [
    "Static kernel alone gains +4.11, positive in all five folds",
    "Swapping in a uniform gate changes Dice by less than 0.01",
    "AUC stays at 0.9866, so the gain is a shift of operating point",
], size=T_SMALL + 1, color=DK, space=10)

# ------------------------------------------------------------------ 12 result: gap and errors
s = new("Title Only", "The gap is real, and the errors are off-slice", kicker="Results    4 of 6", notes=
        "With a frozen encoder, trained organs match across patients far better than the unseen kidney. So the premise "
        "holds, but PCM does not act on it. And two thirds of the false positives are on slices the chunked protocol never scores.")
caption(s, X0, Y0 - 0.05, 6.3, "Matching Dice between patients, frozen baseline encoder")
bar_chart(s, X0 - 0.1, Y0 + 0.25, 6.4, Y1 - Y0 - 0.25, ["Liver", "Left kidney", "Spleen", "Right kidney (unseen)"],
          [("Cross-patient matching Dice", (0.820, 0.724, 0.872, 0.558))], number_format='0.00',
          point_colors=[SLATE, SLATE, SLATE, ACC], vmin=0, vmax=1)
stat(s, 7.5, Y0 + 0.25, 5.15, "67%", "of the baseline's false positives on the unseen kidney lie on slices with no kidney")
bullets(textbox(s, 7.5, Y0 + 2.0, 5.15, 2.8, "", size=T_SMALL + 1), [
    "PMCR's protocol predicts only on slices with the organ, so this error is never counted",
    "An attraction-only transport loss collapsed in Implementation B, 32.62 against 60.02",
    "Target-absent training cut liver false positives by 68%. The kidneys did not improve",
], size=T_SMALL + 1, color=DK, space=10)

# ------------------------------------------------------------------ 13 result: recall-precision
s = new("Title Only", "Most gains are threshold shifts", kicker="Results    5 of 6", notes=
        "Sweep the baseline's threshold to get its recall-precision curve. Each trained arm is one point. Seventeen of 29 "
        "arms sit on the curve, so their Dice change is a threshold shift. PCM arms fall below it.")
picture(s, "assets/curve.png", X0, Y0, h=Y1 - Y0 - 0.05)
for i, (n, lab, c) in enumerate([("17 of 29", "arms lie on the baseline's own curve", ACC),
                                 ("7 of 9", "arms with a PCM term lie below it, all four shams included", DK),
                                 ("2", "arms lie above it, both reweighted cross-entropies", DK)]):
    stat(s, 8.6, Y0 + 0.25 + i * 1.5, 4.05, n, lab, num_size=34, color=c)

# ------------------------------------------------------------------ 14 result: matching
s = new("Title Only", "Matching needs more than appearance", kicker="Results    6 of 6", notes=
        "The loss we derived from PCM's failures: it repels as well as attracts, uses labels inside the matching, and adds "
        "position as a cue beyond appearance. With position it beats its appearance-only version for 18 of 19 patients.")
caption(s, X0, Y0 - 0.05, 7.3, "Paired Dice difference, unseen right kidney, 19 patients")
bar_chart(s, X0 - 0.1, Y0 + 0.25, 7.5, Y1 - Y0 - 0.25,
          ["Position against appearance only", "Label veto against appearance only", "Position against baseline", "Appearance only against baseline"],
          [("Unseen-kidney Dice change", (6.20, 3.40, 0.68, -5.52))], horizontal=True, number_format='+0.00;-0.00',
          point_colors=[ACC, SLATE, SLATE, SLATE], vmin=-8, vmax=8)
stat(s, 8.6, Y0 + 0.25, 4.05, "18 of 19", "patients better with position than with appearance alone", num_size=34)
stat(s, 8.6, Y0 + 1.75, 4.05, "0.241", "precision at recall 0.686, against 0.171 on the baseline's curve", num_size=34)
bullets(textbox(s, 8.6, Y0 + 3.35, 4.05, 1.5, "", size=T_SMALL), [
    "The loss repels as well as attracts, so it cannot collapse",
    "A label veto recovers 3.4 of the 5.5 points that appearance matching lost",
], size=T_SMALL, color=MUTED, space=6)

# ------------------------------------------------------------------ 15 conclusion and future
s = new("Title Only", "Conclusion and future directions",
        "Summary of the findings, then the directions that follow directly from them.")
picture(s, "assets/main.png", 7.25, Y0, w=X1 - 7.25)
caption(s, 7.25, Y0 + 3.25, X1 - 7.25, "Main contrasts with 95% intervals, unseen right kidney")
bullets(textbox(s, X0, Y0, 6.2, 3.2, "", size=T_BODY), [
    "PMCR's gains do not reproduce, and the reason is in the method",
    "PCM's target is diagonal for every pair and contains no label",
    "CRR's graph adds nothing. A static kernel gains 4.1, and 6.9 with a foreground-weighted loss",
    "The gap between patients is real. Position or labels make matching work",
    "Report curve offsets with Dice, and score the whole volume",
], size=T_BODY - 1, color=DK, space=8)
caption(s, X0, 5.35, 6.2, "Future directions")
bullets(textbox(s, X0, 5.68, 6.2, 1.2, "", size=T_SMALL), [
    "More held-out organs and seeds, for run-to-run intervals",
    "A slice-level estimate of whether the organ is present",
    "Label veto with position, and adaptation on the query volume",
], size=T_SMALL, color=MUTED, space=3)

# ------------------------------------------------------------------ 16 references
s = new("Content", "References", "Numbered as cited on the literature slide.")
refs = [
    "[1] K. Wang et al., \"PANet: Few-shot image semantic segmentation with prototype alignment,\" ICCV, 2019.",
    "[2] C. Ouyang et al., \"Self-supervision with superpixels: Training few-shot medical image segmentation without annotation,\" ECCV, 2020.",
    "[3] S. Hansen et al., \"Anomaly detection-inspired few-shot medical image segmentation through self-supervision with supervoxels,\" Med. Image Anal., 2022.",
    "[4] Y. Zhang et al., \"Prototype correlation matching and class-relation reasoning for few-shot medical image segmentation,\" arXiv:2406.05054, 2024.",
    "[5] Q. Shen et al., \"Q-Net: Query-informed few-shot medical image segmentation,\" IntelliSys, 2023.",
    "[6] Y. Lin et al., \"Few shot medical image segmentation with cross attention transformer,\" MICCAI, 2023.",
    "[7] Y. Zhu et al., \"Few-shot medical image segmentation via a region-enhanced prototypical transformer,\" MICCAI, 2023.",
    "[8] K. Musgrave, S. Belongie, and S.-N. Lim, \"A metric learning reality check,\" ECCV, 2020.",
    "[9] F. Isensee et al., \"nnU-Net revisited: A call for rigorous validation in 3D medical image segmentation,\" MICCAI, 2024.",
    "[10] X. Bouthillier et al., \"Accounting for variance in machine learning benchmarks,\" MLSys, 2021.",
    "[11] Z. C. Lipton and J. Steinhardt, \"Troubling trends in machine learning scholarship,\" arXiv:1807.03341, 2018.",
    "[12] A. E. Kavur et al., \"CHAOS challenge: combined (CT-MR) healthy abdominal organ segmentation,\" Med. Image Anal., 2021.",
]
ph(s, 1).top = Inches(Y0 - 0.1)
tb = textbox(s, X0, Y0, CW, 4.8, "", size=T_CAP)
sp = ph(s, 1)._element
sp.getparent().remove(sp)
tf = tb.text_frame
for i, r_ in enumerate(refs):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(7)
    run = p.add_run()
    run.text = r_
    run.font.size = Pt(13)
    run.font.color.rgb = DK

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")

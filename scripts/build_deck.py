"""Build the PowerPoint summary of the snow depth algorithm.

    .venv/bin/python -I scripts/build_deck.py [--out docs/snowdepth_algorithm_summary.pptx]

Figures come from ``outputs/`` (regenerate with the detect/plot scripts first). Label counts are
read from ``annotations/`` so they stay current; the accuracy figures are the ones measured
when this deck was written and are stated in the slide text.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
INK, INK2 = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x55, 0x55, 0x55)
BLUE, ORANGE, GREEN = RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xF4, 0x72, 0x30), RGBColor(0x00, 0xB8, 0x94)
BAND, RULE, WHITE = RGBColor(0xF3, 0xF5, 0xF8), RGBColor(0xD5, 0xD9, 0xE0), RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
W, H = 13.333, 7.5
MARGIN = 0.6
warnings: list[str] = []


def fit_check(text_lines: list[str], width_in: float, height_in: float, pt: float, where: str) -> None:
    """Rough overflow check (no renderer here): characters per line ~ width / (0.5 * font size)."""
    cpl = max(1, int(width_in * 72 / (pt * 0.5)))
    lines = sum(max(1, math.ceil(len(t) / cpl)) for t in text_lines)
    need = lines * pt * 1.3 / 72 + 0.1
    if need > height_in:
        warnings.append(f"{where}: needs ~{need:.1f} in, has {height_in:.1f} in")


def new_slide(prs: Presentation, title: str, subtitle: str | None = None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(MARGIN), Inches(0.35), Inches(W - 2 * MARGIN), Inches(0.7))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(30), True, FONT, INK
    fit_check([title], W - 2 * MARGIN, 0.8, 30, f"title '{title}'")
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MARGIN), Inches(1.08), Inches(1.2), Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()
    if subtitle:
        text(s, subtitle, MARGIN, 1.2, W - 2 * MARGIN, 0.5, 16, color=INK2)
    return s


def text(slide, content, x, y, w, h, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, mono=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = content if isinstance(content, list) else [content]
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = t
        r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, color
        r.font.name = "Menlo" if mono else FONT
    fit_check(lines, w, h, size, f"text '{lines[0][:30]}'")
    return tb


def bullets(slide, items, x, y, w, h, size=16):
    """items: str or (str, level). Level-1 items are indented and lighter."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    flat = []
    for i, it in enumerate(items):
        t, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        r = p.add_run()
        r.text = ("•  " if lvl == 0 else "–  ") + t
        r.font.size = Pt(size - 2 * lvl)
        r.font.name = FONT
        r.font.color.rgb = INK if lvl == 0 else INK2
        if lvl:
            p.level = 1
        flat.append("    " * lvl + "•  " + t)
    fit_check(flat, w - 0.1, h, size, f"bullets '{flat[0][:30]}'")
    return tb


def picture(slide, path: Path, x, y, w, h, caption: str | None = None):
    """Place an image inside the box (x, y, w, h), centred, aspect preserved; caption below it."""
    if not path.exists():
        warnings.append(f"missing figure {path}")
        return
    iw, ih = Image.open(path).size
    cap_h = 0.45 if caption else 0
    scale = min(w / iw, (h - cap_h) / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2
    slide.shapes.add_picture(str(path), Inches(px), Inches(y), Inches(pw), Inches(ph))
    if caption:
        text(slide, caption, x, y + ph + 0.04, w, cap_h, 11, color=INK2)


def table(slide, rows, x, y, w, col_w, size=13, row_h=0.38, bold_first_col=False):
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = shape.table
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        t.columns[j].width = Emu(int(Inches(w) * cw / tot))
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = BLUE if i == 0 else (BAND if i % 2 == 0 else WHITE)
            c.margin_left = c.margin_right = Inches(0.07)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size, r.font.name = Pt(size), FONT
            r.font.bold = i == 0 or (bold_first_col and j == 0)
            r.font.color.rgb = WHITE if i == 0 else INK
            fit_check([str(val)], w * col_w[j] / tot - 0.14, row_h, size, f"table cell '{str(val)[:25]}'")
    return shape


def label_counts() -> dict[str, int]:
    out = {}
    for p in sorted((ROOT / "annotations").glob("*.csv")):
        d = pd.read_csv(p)
        out[p.stem] = int((d.status == "ok").sum())
    return out


def build(out: Path) -> None:
    fig = ROOT / "outputs"
    labels = label_counts()
    n_labels = sum(labels.values())
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)

    # 1 -- title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(2.2), Inches(W), Inches(2.4))
    band.fill.solid()
    band.fill.fore_color.rgb = BAND
    band.line.fill.background()
    text(s, "Snow depth from staff-gage photographs", MARGIN + 0.3, 2.45, W - 2 * MARGIN - 0.6, 1.0, 40, True)
    text(s, "A first-draft algorithm: how it works, how well it works, and where it fails",
         MARGIN + 0.3, 3.5, W - 2 * MARGIN - 0.6, 0.6, 20, color=INK2)
    text(s, "UAF DRIFTS campaign  ·  imagery from Nov 27–29, 2026  ·  status: first draft, automatic detection",
         MARGIN + 0.3, 5.0, W - 2 * MARGIN - 0.6, 0.5, 15, color=INK2)

    # 2 -- data
    s = new_slide(prs, "The data and the goal",
                  "Read the depth of snow off a USGS Type M staff gage in each photograph, automatically.")
    table(s, [
        ["Camera", "Frames", "Cadence", "What it sees"],
        ["gamecameraN", "100 JPG, 1920×1440", "about hourly, uneven; IR at night",
         "Closest view of the north Type M gage: 7.2 px per cm"],
        ["BrinnoN", "432 PNG, 1920×1080", "every 10 min; 118° lens; no IR",
         "Same gage from farther away: 2.4 px per cm"],
        ["BrinnoE", "432 PNG, 1920×1080", "every 10 min; 118° lens; no IR",
         "Five Type M gages (typeM_1 to typeM_5): 1.6–2.0 px per cm, except typeM_3 and typeM_4 at about 1"],
    ], MARGIN, 1.85, W - 2 * MARGIN, [1.4, 2.0, 2.6, 4.6], size=13, row_h=0.62, bold_first_col=True)
    bullets(s, [
        "Snow event: Nov 28, 14:00–19:00 UTC, mostly in the dark. The north gage rose from about 11.7 cm to about 16.3 cm.",
        "All times are UTC (Alaska standard time is UTC−9). Cameras are fixed, so each gage gets one hand-drawn ROI.",
        "The Type M gage is 1 m tall, so its top reads 100 cm. It has 2 cm squares, 5 cm wedges and numbered 10 cm bars.",
        "The readme says 1 cm increments for the Type M. The images show 2 cm squares, so the readme is wrong on this point.",
        f"Ground truth: {n_labels} hand-labelled frames across six gages (top and snow-line clicks plus a typed reading).",
    ], MARGIN, 4.55, W - 2 * MARGIN, 2.7, 15)

    # 3 -- pipeline
    s = new_slide(prs, "The pipeline", "Four stages per gage; each is checked against hand labels before the next is built.")
    steps = [
        ("1  ROI", "Hand-drawn box around the gage. Cameras do not move, so it is reused for every frame."),
        ("2  Rectify", "Estimate the camera tilt and rotate the ROI so the gage is vertical."),
        ("3  Calibrate", "Find the 10 cm bars and fit a projective map from pixel row to centimetres."),
        ("4  Detect", "Find the snow line on the rectified strip and convert it to a depth."),
        ("5  Flag", "Mark frames that cannot be trusted: weak evidence, outliers, overexposure."),
    ]
    bw, gap = 2.25, 0.2
    for i, (head, body) in enumerate(steps):
        x = MARGIN + i * (bw + gap)
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.1), Inches(bw), Inches(2.6))
        box.fill.solid()
        box.fill.fore_color.rgb = BAND
        box.line.color.rgb = RULE
        text(s, head, x + 0.1, 2.2, bw - 0.2, 0.5, 20, True, BLUE)
        text(s, body, x + 0.1, 2.75, bw - 0.2, 1.9, 14)
    bullets(s, [
        "Calibration needs only the bars (about 10 cm apart), so it works at every resolution we have.",
        "Detection differs by camera: brightness steps plus a squares cap on the game camera, squares alone on the Brinno cameras.",
        "Code: src/snowdepth/{frames,gage,snowline}.py, with one script per stage in scripts/.",
    ], MARGIN, 5.0, W - 2 * MARGIN, 2.2, 15)

    # 4 -- rectification
    s = new_slide(prs, "Rectification and scale", "gamecameraN, Type M gage: day, colour sunset and IR night, after rectification.")
    bullets(s, [
        "Tilt: rotate the ROI to the angle that makes the gage columns sharpest. Game camera −2.30° (sd 0.03°, IR check −2.20°); BrinnoN −3.55° (sd 0.11°).",
        "Bars: the 10 cm bars are peaks in a column band that holds only the bars. The first one is 100 cm.",
        "Scale: a projective fit y = (a·z + b) / (1 + c·z). Pixels per cm shrink from 7.25 to 6.96 down the gage, and a constant scale would drift by about 3 cm.",
        "Fit error: 0.19 px (0.03 cm) on the game camera.",
        "Independent check: 41 of the 2 cm squares fall on even-cm positions within −0.04 cm (sd 0.03 cm), though they were not used in the fit.",
    ], MARGIN, 1.8, 6.3, 5.4, 15)
    picture(s, fig / "step3" / "rectified.png", 7.2, 1.75, 5.5, 5.4)

    # 5 -- calibration table
    s = new_slide(prs, "Calibration across gages",
                  "All five labelled gages calibrate with 9 bars each; the Brinno fit errors are 0.16 px or less.")
    table(s, [
        ["Gage", "px per cm", "Tilt", "Mean error vs typed readings", "Notes"],
        ["gamecameraN typeM_1", "7.15", "−2.30°", "0.34 cm", "Reference gage; fit error 0.19 px"],
        ["BrinnoN typeM_1", "2.39", "−3.55°", "0.72 cm", "Same gage as the game camera: 0.20 cm mean difference (11 matched times)"],
        ["BrinnoE typeM_2", "2.00", "0.0°", "0.45 cm", "Rises about 15% more than the north gage"],
        ["BrinnoE typeM_5", "1.97", "+2.15°", "0.25 cm", "Same, offset +2.6 cm from the game camera"],
        ["BrinnoE typeM_1", "1.60", "−2.25°", "1.16 cm", "Only 4 usable matches; not validated, not usable"],
    ], MARGIN, 1.95, W - 2 * MARGIN, [2.3, 1.0, 1.0, 2.2, 5.2], size=13, row_h=0.56, bold_first_col=True)
    bullets(s, [
        "Typed readings are whole centimetres and noisy at Brinno resolution (six frames typed 11 cm while the clicked line moved 11.4 to 13.1 cm), so the cross-camera checks use the clicks.",
        "Not yet calibrated: BrinnoE typeM_3 and typeM_4 (no labels, about 1 px per cm or less). The game camera's barber pole has its own calibration (see the barber pole slide).",
        "The bar column band is found automatically (autocorrelation at the bar spacing); on BrinnoN it picked the band chosen by hand.",
    ], MARGIN, 5.6, W - 2 * MARGIN, 1.7, 14)

    # 6 -- detector
    s = new_slide(prs, "Finding the snow line: game camera", "Two brightness steps along the gage, bounded by the 2 cm squares.")
    bullets(s, [
        "Face colour: distance in Lab colour from the clean upper gage face. Snow is not the painted face.",
        "Left edge: contrast along the gage's left edge line.",
        "Each signal gives its best single step along the gage; the two are fused by one-step R² evidence.",
        "Squares cap: the lowest visible 2 cm square bounds the snow line from above, so shadows and numerals above the snow cannot win. It applies only when square contrast is at least 30 gray levels.",
        "Flag a frame if step evidence is below 0.6 or if it sits more than 1.5 cm from the median of its ±3 neighbours.",
    ], MARGIN, 1.8, 5.5, 5.4, 14)
    picture(s, fig / "step3" / "snowline_examples.png", 6.3, 2.2, 6.5, 4.0,
            "Rectified strips at the snow line (IR, day, sunset). Red tick: labelled snow line.")

    # 7 -- game camera results
    s = new_slide(prs, "Game camera results", "gamecameraN, Type M gage: depth for all 100 frames against 55 hand labels.")
    picture(s, fig / "step5" / "gamecameraN_typeM_1_timeseries.png", MARGIN, 1.7, 7.4, 4.6)
    table(s, [
        ["Frames", "n", "Mean error", "Worst"],
        ["All labelled", "55", "0.61 cm", "10.0 cm"],
        ["Not flagged", "47", "0.20 cm", "0.70 cm"],
        ["Flagged", "8", "3.0 cm", "10.0 cm"],
        ["IR, not flagged", "—", "within 0.30 cm", ""],
    ], 8.3, 1.8, 4.5, [1.7, 0.6, 1.5, 1.0], size=13, row_h=0.42, bold_first_col=True)
    bullets(s, [
        "Depth rose +4.6 cm over the event (11.7 to 16.3 cm).",
        "All 6 labelled frames that are off by more than 0.75 cm are flagged; 2 of the 8 flags are false alarms.",
        "Still wrong, and flagged: a low-contrast IR frame (+10.0 cm), another (+4.4), falling snow (−1.9), and three IR frames at 19:58–20:01 on Nov 29 (+2.3).",
        "45 frames are neither labelled nor flagged and have not been checked.",
    ], 8.3, 4.1, 4.5, 3.2, 13)
    text(s, "Error = detected minus the hand-clicked snow line. Distrust the flagged frames.", MARGIN, 6.45, 7.4, 0.6, 12, color=INK2)

    # 7b -- barber pole
    s = new_slide(prs, "Barber pole: game camera",
                  "gamecameraN barber_1: the snow line is where the lowest white band stops being visible.")
    picture(s, fig / "step5" / "gamecameraN_barber_1_timeseries.png", MARGIN, 1.7, 7.4, 4.6)
    table(s, [
        ["Frames", "n", "Mean error", "Worst"],
        ["All labelled", "40", "0.65 cm", "6.2 cm"],
        ["Not flagged", "37", "0.25 cm", "1.27 cm"],
        ["Colour", "14", "0.30 cm", "1.27 cm"],
        ["IR, not flagged", "23", "0.23 cm", "0.70 cm"],
    ], 8.3, 1.8, 4.5, [1.7, 0.6, 1.5, 1.0], size=13, row_h=0.42, bold_first_col=True)
    bullets(s, [
        "Calibrated from the band edges: tilt −1.30°, fit error 0.22 cm (about 7 times looser than the Type M bars). The top edge = 110 cm was inferred from your typed readings; the image cannot say.",
        "Colour frames use edge sharpness, IR frames use the pole's contrast with the snow beside it. An IR bias near the 10 cm band edge is corrected (−0.75 cm, fading over 2 cm); leave-one-out IR error 0.24 cm.",
        "The pole reads about 0.4 cm below the Type M gage (sd 0.24). Pole zero or click convention: the data cannot separate them.",
        "3 of 100 frames are flagged (all IR, 5–6 cm off). Range 7–19 cm.",
    ], 8.3, 4.0, 4.5, 3.3, 12)
    text(s, "Error = detected minus the hand-clicked snow line. IR error includes a correction fitted on the same labels (in-sample). Only 14 colour labels.",
         MARGIN, 6.45, 7.4, 0.6, 12, color=INK2)

    # 8 -- lessons
    s = new_slide(prs, "How the detector got here", "Each step was driven by the failures the previous labels exposed.")
    table(s, [
        ["Version", "Labels", "Mean error", "Off by >0.75 cm"],
        ["Brightness steps only", "28", "0.37 cm", "2 of 28"],
        ["Same, with the flagged hard frames labelled", "36", "1.56 cm", "8 of 36"],
        ["Plus the squares cap", "36", "0.63 cm", "3 of 36"],
        ["Final, on all labels", "55", "0.61 cm", "6 of 55, all flagged"],
    ], MARGIN, 1.85, 10.0, [4.8, 1.0, 1.5, 2.7], size=13, row_h=0.45)
    bullets(s, [
        "The failure was always lighting: a shadow, sunset light or IR falloff changes the gage face partway down, and the step lands on the lighting, not the snow.",
        "Marks do not depend on brightness, so they make a safe bound. The margin is 2.0 cm; 1.5–3.0 cm all work about equally.",
        "Rejected after testing: a second-step search, a 'lowest significant peak' rule, and relative square contrast (it underestimates, which puts the cap too low).",
        "Not tuned to two failing frames. The sunny Nov 29 21:53 frame is fixed only partly by luck: its false step is within 0.06 cm of the cap.",
    ], MARGIN, 4.35, W - 2 * MARGIN, 2.9, 14)

    # 9 -- Brinno resolution
    s = new_slide(prs, "The Brinno cameras: ten times less resolution",
                  "The same gage is much smaller in the frame, and the 2 cm squares are only 3 to 5 px apart.")
    table(s, [
        ["Gage", "px per cm", "2 cm squares", "10 cm bars", "ROI (px)"],
        ["gamecameraN typeM_1", "7.15", "14.3 px apart", "71 px apart", "203×698"],
        ["BrinnoN typeM_1", "2.39", "4.8 px", "24 px", "138×271"],
        ["BrinnoE typeM_2", "2.00", "4.0 px", "20 px", "90×263"],
        ["BrinnoE typeM_5", "1.97", "3.9 px", "20 px", "49×218"],
        ["BrinnoE typeM_1", "1.60", "3.2 px", "16 px", "91×201"],
    ], MARGIN, 1.85, 7.6, [2.4, 1.1, 1.6, 1.5, 1.3], size=13, row_h=0.42, bold_first_col=True)
    bullets(s, [
        "The brightness-step detector, ported unchanged, failed on BrinnoN: 8.1 cm mean error, and the edge signal was close to zero.",
        "Squares-only mode: fit which squares are visible to one snow height, then subtract a per-gage offset fitted from labels (BrinnoN −0.99 cm, typeM_2 −1.38, typeM_5 −0.93).",
        "A contrast gate marks dim frames as unmeasurable (10, 6.5 and 6.0 gray levels). In the dark there is no measurement at all.",
        "The column band holding the squares is found automatically from the periodic contrast.",
    ], MARGIN, 4.65, W - 2 * MARGIN, 2.6, 14)
    picture(s, fig / "roi_sheets" / "BrinnoN_rois.png", 8.6, 1.8, 4.1, 2.8,
            "BrinnoN ROI at night, in bright sun and at low sun.")

    # 10 -- Brinno results
    s = new_slide(prs, "Brinno results", "Three gages are measurable, in daylight only, and accurate to about 0.5 cm on frames that are not flagged.")
    picture(s, fig / "step5" / "brinno_timeseries.png", MARGIN, 1.8, 6.4, 5.5)
    table(s, [
        ["Gage", "Frames measurable", "Unflagged vs labels"],
        ["BrinnoN typeM_1", "170 of 432 (39%)", "0.57 cm mean, 1.20 worst (35 labels)"],
        ["BrinnoE typeM_2", "88 of 432 (20%)", "1.07 cm mean, 4.7 worst (14 labels)"],
        ["BrinnoE typeM_5", "85 of 432 (20%)", "0.56 cm mean, 6.0 worst (20 labels)"],
        ["BrinnoE typeM_1", "not usable", "—"],
    ], 7.3, 1.8, 5.5, [1.7, 1.6, 2.6], size=12, row_h=0.55, bold_first_col=True)
    bullets(s, [
        "Three unflagged east-gage frames, all on Nov 27 00:00–03:00 UTC (dusk), read 4–6 cm too deep (without them: 0.50 and 0.27 cm). No lighting feature separates them from good frames. On the typeM_5 post-event plateau 8 unflagged frames average 0.28 cm.",
        "The east gages have no measurements for almost all of Nov 29 after about 02:00 (the sunny day).",
        "BrinnoN tracks the game camera before, during and after the event.",
    ], 7.3, 4.65, 5.5, 2.6, 13)

    # 11 -- evening problem
    s = new_slide(prs, "A failure we found and partly fixed",
                  "BrinnoN on the sunny Nov 29: 14 new hand labels showed the detector reading 1.5 to 2.4 cm too shallow.")
    picture(s, fig / "step5" / "brinnoN_evening_zoom.png", MARGIN, 1.75, W - 2 * MARGIN, 2.9,
            "Rectified BrinnoN strips at 19:05, 20:35, 21:05, 22:15, 23:15 UTC. Red: hand-labelled snow line. Yellow ticks: even cm.")
    bullets(s, [
        "Direct low sun blows the gage face out to yellow, and the brightness step down the face fools the square-contrast measure. The fit gives no warning.",
        "The detector read 15.2, 16.9, 14.7 and 17.1 cm in successive blocks; your labels put the truth at 15.9–16.7 cm throughout.",
        "Fix: flag frames where more than 30% of face pixels are saturated (a channel at 245 or above). All 8 frames with errors of 1.5 cm or more (of 49 labels) are flagged, 4 of 14 flags are false alarms, and the unflagged frames reach only 1.2 cm. Frames just under the threshold (saturation 0.12–0.3) average 0.67 cm, so 0.3 holds, but it rests on one lighting episode.",
        "Tested and rejected: a gap-averaged contrast (better on BrinnoN, much worse on the east gages) and the fit residual as a flag (does not transfer).",
    ], MARGIN, 4.8, W - 2 * MARGIN, 2.5, 13)

    # 12 -- cross-camera
    s = new_slide(prs, "What the cameras say together", "Cross-camera checks use the hand-clicked snow line, which is more precise than the typed reading.")
    bullets(s, [
        "BrinnoN and the game camera see the same gage: 11 matched times, 0.20 cm mean difference, slope 1.00.",
        "The east gages are different gages with different local snow: typeM_2 rises +5.7 cm and typeM_5 rises +5.6 cm over the event, against +4.6 to +4.8 cm on the north gage.",
        "That is about 15% more accumulation. The fitted slopes against the game camera (1.13 and 1.18) match it, so it looks real, not a scale error.",
        "By your labels, typeM_2 starts level with the game camera (11.6 cm) and ends about 1 cm above it. typeM_5 starts 1.8 cm above it (13.5 cm; the detector reads 13.3, so this is real snow) and ends about 2.6 cm above.",
        "Plateau after the event: about 16.3 cm at the north gage, steady through Nov 29 apart from the flagged frames.",
        "The east gages are only comparable in the first part of Nov 29; after that they have no usable frames.",
    ], MARGIN, 1.85, W - 2 * MARGIN, 5.2, 16)

    # 13 -- limitations
    s = new_slide(prs, "Known limitations", "What a user of these numbers should know today.")
    bullets(s, [
        "Night: the Brinno gages cannot be measured in the dark. Only the game camera, with IR, covers the night.",
        "Sunny Nov 29: the east gages are unmeasurable, and BrinnoN loses its overexposed frames to the flag.",
        "Unflagged errors remain: BrinnoN reads about 1 cm shallow from 17:45 to 19:25 on Nov 29, and three east-gage frames on Nov 27 (00:00–03:00 UTC, dusk) read 4–6 cm too deep. Other unlabelled stretches are unchecked.",
        "Small samples: the flag threshold and contrast gates come from one event and one lighting episode, with 21 and 27 scored labels on the east gages.",
        "Game camera: 3 known wrong frames (low-contrast IR, falling snow) are flagged but not corrected, and 45 frames have not been checked.",
        "Range: the ROI stops about 6 cm above the ground, so snow shallower than that cannot be detected.",
        "Not built: poles in the Brinno views, unmarked poles, and BrinnoE typeM_3 and typeM_4. The game camera's barber pole works but is only measurable between about 7 and 19 cm.",
    ], MARGIN, 1.8, W - 2 * MARGIN, 5.4, 15)

    # 14 -- next steps
    s = new_slide(prs, "Next steps", "In the order I would do them.")
    bullets(s, [
        "Combine cameras for BrinnoN: anchor it to the game camera and average over a few hours. The evening errors alternate in sign, so this should cut them to about 0.5 cm.",
        "Find what separates the east-gage dusk failures from good frames. Brightness and saturation do not, and the wrong readings form runs, so a neighbour median cannot fix them.",
        "Barber pole: average its detections over a few hours (per-frame scatter is 0.3–0.4 cm) and decide whether its 0.4 cm offset from the Type M gage is the pole zero. Poles in other views and unmarked poles have no ROI yet.",
        "BrinnoE typeM_3 and typeM_4: probably 1 px per cm or less; check whether anything is measurable before investing.",
        "Step 6: one depth series per gage with an uncertainty, combining cameras and hours, scored against the labels.",
        "Replace the single-event tuning: a second event or a second lighting regime would test the flag and the gates.",
    ], MARGIN, 1.85, W - 2 * MARGIN, 5.2, 17)

    # 15 -- reproduce
    s = new_slide(prs, "Reproducing the results", "Python 3.12, managed with uv. Run every script with the -I flag from the repo root.")
    text(s, [
        "uv sync",
        "# label frames (OpenCV window): ROI, gage top, snow line, typed reading",
        ".venv/bin/python -I scripts/annotate.py BrinnoN typeM_1 --n 30",
        "# calibrate (spacing is inferred from the labels)",
        ".venv/bin/python -I scripts/calibrate_gage.py BrinnoN typeM_1 --select bright --rot-limit 8 --auto-bands --auto-marks",
        "# detect once, fit the squares offset from labels, then detect again and score",
        ".venv/bin/python -I scripts/detect_snowline.py BrinnoN typeM_1",
        ".venv/bin/python -I scripts/fit_mark_bias.py BrinnoN typeM_1",
        ".venv/bin/python -I scripts/detect_snowline.py BrinnoN typeM_1",
        "# plots",
        ".venv/bin/python -I scripts/plot_depth.py gamecameraN typeM_1",
        ".venv/bin/python -I scripts/plot_brinno.py",
    ], MARGIN, 1.85, W - 2 * MARGIN, 3.7, 13, mono=True)
    bullets(s, [
        "Calibrations are in calibration/*.json and labels in annotations/*.csv, both in git. Outputs go to outputs/ (not in git).",
        "CLAUDE.md in the repo root records the details, parameters and lessons behind this deck.",
    ], MARGIN, 5.75, W - 2 * MARGIN, 1.5, 14)

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"{len(prs.slides)} slides -> {out}")
    for w in warnings:
        print("WARNING:", w)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "snowdepth_algorithm_summary.pptx")
    build(ap.parse_args().out)

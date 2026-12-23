# CLAUDE.md — snowdepth (UAF DRIFTS staff-gage imagery)

Automatic snow depth from photographs of USGS Type M staff gages (snow rulers). Status: **first draft** that works
on three camera/gage families, with known failure modes (below). Everything here was learned by building and
checking against hand labels; numbers are measured, not aspirational.

## 1. Data

- Images are read-only in `/Users/rjackson/photography/` (override with env `SNOWDEPTH_IMAGE_ROOT`). Never write there.
  Filenames are `CAM-YYYYMMDD_HHMMSS.ext`; **times are UTC** (Alaska standard time = UTC−9).
- `gamecameraN`: 100 JPG, 1920×1440, about hourly but uneven (clusters minutes apart, long daytime gaps), IR at night.
  Closest view: ~7.15 px/cm on the Type M gage. Its field of view lies inside BrinnoN's, and the gage is almost
  certainly the same physical gage as BrinnoN `typeM_1` (cross-check: 0.20 cm mean difference).
- `BrinnoN`, `BrinnoE`: 432 PNG each, 1920×1080, every 10 min, 118° lens, **no IR** (dark at night).
- Campaign: Nov 27–29, 2026. Snow event Nov 28 14:00–19:00 UTC (mostly dark → IR on the game camera). North gage
  went ~11.7 → ~16.3 cm (+4.6 cm) and stayed there. East gages rose ~20% more (+5.7 cm typeM_2, +5.6 cm typeM_5). By the labels
  typeM_2 starts at 11.6 cm (level with the game camera) and typeM_5 at **13.5 cm: about 1.8 cm more snow than the north
  gage, which is real and not a detector offset** (the detector reads 13.3 there).
- Gage: USGS Type M, 1 m, 65 mm wide, **top = 100 cm**. Marks: 2 cm squares, 5 cm wedges, numbered 10 cm bars.
  **The readme PDF says Type M has 1 cm increments; that is wrong for this gage** (the images show 2 cm squares).
  Barber poles (colour change every 10 cm) and unmarked poles exist but have no detector yet.
- Readme: `StaffGageImagery-20261127_20261129-readme.docx.pdf` next to the images.

## 2. Environment and running things

- Python 3.12 venv via `uv`. `uv sync` installs; code is a package in `src/snowdepth` (hatchling). Deps: numpy,
  opencv-python, scikit-image, matplotlib, pandas, pillow, scipy (>=1.15.3).
- **Run every script as `.venv/bin/python -I scripts/<name>.py ...` from the repo root.** `-I` keeps the
  interpreter from importing anything from the current/script directory (data is untrusted). Scripts add `src/` to
  `sys.path` themselves.
- Shell is **zsh**: an unquoted `$var` is not word-split, so a loop like `for a in "BrinnoN typeM_1"; do ... $a` fails
  silently (grep filters then print nothing). Pass arguments explicitly.
- macOS `sed -i` needs a backup-suffix argument; prefer the Edit tool or a Python patch for edits.
- **Node is not installed**, so the dataviz palette validator can't run. Plots use the documented palette slots 1–3
  unchanged (blue `#257de0`, orange `#f47230`, aqua `#00b894`; gray `#9c9c9c` for the game-camera reference).
- `annotate.py` is an OpenCV GUI that the agent cannot drive (it has only been compile-checked and used by the user).
  Ask the user to run it, then rerun detection against the new CSVs.
- Generated output goes to `outputs/` (gitignored). `calibration/*.json` and `annotations/*` are tracked.

## 3. Repo layout

```
src/snowdepth/frames.py     Frame dataclass, list_frames(camera), stratified_sample, parse_name
src/snowdepth/gage.py       tilt estimate, bar finder, projective fit, GageGeometry (+ JSON save/load)
src/snowdepth/snowline.py   signals, marks_estimate, detect(), flag_suspect(), face_saturation()
src/snowdepth/pole.py       barber-pole snow line: detect_pole() (edge strength in colour, pole-vs-background in IR)
scripts/annotate.py         OpenCV labelling tool (ROI, top click, snow click, typed cm); resumable
scripts/calibrate_gage.py   rectify + find bars + fit scale -> calibration/<cam>_<gage>.json (+ QA overlay)
scripts/calibrate_pole.py   same for a barber pole, from its black/white band edges
scripts/detect_snowline.py  run detector on all frames, score vs labels, write CSVs and suspect list
scripts/detect_pole.py      pole detector on all frames, score vs labels and vs the Type M gage, time series PNG
scripts/fit_pole_bias.py    fit the IR bias near the pole's 10 cm band edge from labels (stores it in the calibration JSON)
scripts/fit_mark_bias.py    fit the squares offset + contrast gate for coarse gages from labels
scripts/plot_depth.py       game-camera time series PNG
scripts/plot_brinno.py      3-panel Brinno series vs the game camera
scripts/contact_sheet.py, scripts/roi_sheet.py   inspection images
annotations/rois.json       hand-drawn ROIs [x, y, w, h] per camera/gage
annotations/<cam>_<gage>.csv   hand labels (user-authored)
calibration/<cam>_<gage>.json  GageGeometry for each calibrated gage
```

`annotate.py` supports `--n N` (stratified sample, 40% from the snow event), `--files NAME...`, `--files-from LIST`
(txt, or CSV with a `file` column), `--reroi`. Banner sits above the image (min width 760 px) so it never clips.
Annotation CSV columns: `camera,gage,time_utc,file,roi_x,roi_y,roi_w,roi_h,top_x,top_y,snow_x,snow_y,reading_cm,status`
(`status == 'ok'` for usable rows).

## 4. The algorithm

### 4.1 Rectify and calibrate (`gage.py`, `calibrate_gage.py`)
1. ROI from `rois.json` (cameras are fixed, one ROI per gage).
2. **Tilt**: rotate the ROI over a small angle range (`--rot-limit`) and take the angle that maximizes column-profile
   sharpness. Measured: gamecameraN −2.30° (sd 0.03°, IR cross-check −2.20°), BrinnoN −3.55° (sd 0.11°),
   BrinnoE typeM_5 +2.15°, typeM_1 −2.25°, typeM_2 ≈ 0.0°.
3. **Bars**: average normalized rectified frames (`--select colour` on the game camera, `--select bright` for Brinno;
   brightness window 130–235), take the row profile in a column band that holds *only* the 10 cm bars
   (`--bar-band`, or `--auto-bands`), find peaks (prominence 0.12, distance 15, keep ≥0.6×max, parabolic refine).
   First bar from the top = 100 cm. `find_bar_band` uses autocorrelation at the bar spacing; on BrinnoN it picked
   exactly the hand-chosen band (x = 67–71). `--auto-bands` infers the spacing from labels if `--spacing` is absent.
4. **Scale**: projective fit `y = (a·z + b) / (1 + c·z)` (linear LS in a, b, c). Perspective matters: px/cm falls
   7.25 → 6.96 down the game-camera gage; a constant scale would drift ~3 cm. Fit rms 0.19 px (≈0.03 cm) on
   the game camera, 0.08–0.16 px on Brinno gages.
5. `--auto-marks` stores `mark_cols` (columns of the 2 cm squares, found from periodic contrast), required for every
   gage except the game camera.
- Independent check of the game-camera scale: 41 squares at even-cm positions land within −0.04 cm (sd 0.03).

### 4.1b Barber pole calibration (`calibrate_pole.py`, gamecameraN `barber_1`)
- The pole has black/white bands every 10 cm and **red stains on the white bands**. Use the **brightest channel
  (max of R, G, B)** for the row profile: red stays bright (invisible) and black stays dark, so only true black/white
  edges remain. Gray luminance gives spurious extra edges inside the white bands.
- Tilt −1.30° (sd 0.02°) from the 22 colour daylight frames; pole columns 73–94 (profile on 78–89). Ten alternating edges,
  spacings 64.6–72.8 px. Black bands average 66.6 px and white 69.4 px, but an edge-type offset fit barely helps
  (1.46 → 1.31 px), so the irregularity is in the pole, not blooming. Fit rms 1.46 px (0.22 cm), worst edge 3.1 px (0.45 cm),
  i.e. about 7× looser than the Type M bars. Scale 6.96 px/cm at the top, 6.61 at the lowest edge.
- **The absolute height is not in the image.** It is inferred from labels as the multiple of 10 cm that best matches
  the typed readings: top edge = **110 cm** (median |click − typed| 0.33 cm; the next best choices, 120 and 100, are
  ~10 cm off). The lowest edge is 20 cm; the base is buried. The script refuses to guess if labels do not separate the candidates.
- Cross-check against the Type M gage in the same 29 frames (clicks): the pole reads **0.42 cm lower** (sd 0.24, max 0.87),
  steady by day (−0.44, −0.44, −0.34). It could be the pole zero or a click convention; the data cannot separate them.
  (Typed whole-cm readings made the pole look ~1 cm *higher*; the clicks are the better truth.)

### 4.2 Detect the snow line (`snowline.py`)
**Game camera (step mode + squares cap)**
- Signal 1: Lab colour distance of each row from the clean upper gage face (face cols 71–114, 85th percentile,
  reference rows 85→35 cm). Signal 2: contrast along the left edge line (cols 64–72 vs face 73–114).
- Each yields a best single step (`step_r2`, min segment 6 rows); fused by R² evidence. Search starts at 45 cm.
- **Squares cap (`marks_estimate`)**: for squares at 40→6 cm (step −2) compute contrast = brighter neighbouring gap
  − the square (half-height 0.36 cm), normalize by the median contrast of always-visible squares at 88→60 cm
  (`ref`), clip to [−0.5, 1], and fit one snow height z against the expected visible fraction. The search is capped at
  `marks_cm + MARK_MARGIN_CM (2.0)`. Applied only if `ref ≥ MARK_MIN_REF (30 gray levels)`; below that the marks can
  read 2+ cm too deep. Margin sweep 1.0–3.0 cm: 1.5–3.0 all similar; 2.0 chosen on the 36 labels then (not
  knife-edge, but tuned on the labels it was scored on).
- **Flags (`flag_suspect`)**: evidence < 0.6, or > 1.5 cm from the median of ±3 neighbouring frames (NaN-aware).

**Brinno gages (squares-only mode)**: the 2 cm squares are only 3–5 px apart and the brightness steps are too weak.
`_detect_from_marks` uses `marks_estimate` alone: `cm = marks_cm − geom.mark_bias_cm`, NaN ("unusable") when
`ref < geom.mark_min_ref`. Parameters scale with px/cm (`params(geom)`): columns derived from the squares' centre,
`mark_half_cm = max(0.36, 1/scale)`. The offset and gate come from `fit_mark_bias.py` (median of marks − click over
labelled frames above the gate; prints in-sample and leave-one-out error; run `detect_snowline.py` once before it
and again after). Presence of `mark_bias_cm` is what switches a gage into squares-only mode.

**Overexposure flag (Brinno, squares-only gages only)**: `face_saturation()` = fraction of face pixels (20–40 cm,
square columns) with any channel ≥ 245 (`SAT_PIXEL`); frames above `SAT_FRACTION_MAX = 0.3` are marked suspect
in `detect_snowline.py` (columns `sat_face`, `overexposed`). Not applied to the game camera.

**Barber pole detector (`pole.py`, `detect_pole.py`)**: the snow (11–17 cm) always lies inside the lowest white band
(20–10 cm), and the black band above it ends at exactly 20 cm, so the snow line is where that white band stops being
visible. Best high→low step (R²) of a signal normalised by its level on a clean white band (40–30 cm), searched from
19 cm (the black→white change at 20 cm looks like a step) to 7 cm (the ROI ends at 6.3 cm). Signal by lighting:
**colour frames: edge strength** (horizontal gradient at the pole's left/right boundaries); **IR frames:
|pole − snow beside it|**. Edge strength fails in IR (noise: 2.09 cm vs 0.38 cm) and pole-vs-background is weak in colour
(0.51 vs 0.12 cm). Fusing both was worse than choosing by lighting; the *signed* difference was far worse (3.9 cm), so
the pole is not always brighter than the snow in IR. Starting the window at 21 cm (inside the black band) produced
spurious steps at 20 cm. Flags: neighbour-median outlier test and a step on the window edge; the step R² does **not**
separate good from bad IR frames (0.3–0.9 either way), so it is not used. Snow deeper than ~19 cm (into the black band
above) or shallower than ~7 cm cannot be measured.

**IR bias near the pole's 10 cm band edge.** The lowest white band ends at 10 cm and the black band below looks like dark
snow in IR, so when the snow is within ~2 cm above that edge the step fit is pulled down. Labelled IR error was −0.53 cm at
snow ≈ 11 cm, −0.22 rising, −0.02 on the plateau (>15 cm). The averaged IR profile shows why: the real snow edge falls from
0.59 to 0.18 (normalised) between 11.5 and 10.5 cm, midpoint ≈ 10.9 cm, while the step fit lands at ≈ 10.7. The band also has
texture (dips near 14.5 and 18 cm where the snow beside the pole is as bright as the pole), which is why `|pole − bg|` is
fragile. A constant offset barely helps (LOO 0.39 → 0.37 cm); `a·exp(−(cm − 10)/L)` with one fitted amplitude does
(LOO 0.24 cm, amplitude −0.75 cm, L = 2 cm; any L from 0.5 to 6 cm gives 0.21–0.29). The correction is applied to IR frames
only, uses `raw_cm` for the fit, and is stored as `ir_bias_amp_cm` / `ir_bias_len_cm` in the calibration JSON. Order:
`detect_pole.py` → `fit_pole_bias.py` → `detect_pole.py`. Changing the background-strip geometry (gap 1–4, width 4–12) or
using the signed difference did not help (signed locks onto the 14 cm dip: 3.7 cm error).

### 4.3 Per-gage state
| Gage | px/cm | Mode | Offset / gate | Measurable frames | Notes |
|---|---|---|---|---|---|
| gamecameraN typeM_1 | 7.15 | step + squares cap | cap needs ref ≥ 30 | 100 of 100 | uses legacy default columns (no `mark_cols`) |
| BrinnoN typeM_1 | 2.39 | squares-only | bias −0.99, gate 10 | 170 of 432 (39%) | same gage as game camera |
| BrinnoE typeM_2 | 2.00 | squares-only | bias −1.38, gate 6.5 | 88 of 432 (20%) | |
| BrinnoE typeM_5 | 1.97 | squares-only | bias −0.93, gate 6.0 | 85 of 432 (20%) | |
| BrinnoE typeM_1 | 1.60 | calibrated only | none | — | one labelled frame above the gate: not usable. Now has 16 labels (9 added by mistake from the typeM_2 list, valid for typeM_1), so an offset and gate could be fitted: not done |
| BrinnoE typeM_3, typeM_4 | ≲1 | not done | — | — | ROIs 40×121, 30×79; no labels |
| gamecameraN barber_1 | 6.6–7.0 | pole detector (`pole.py`) | top edge = 110 cm | 100 of 100 (5 flagged) | barber pole, ROI [249,151,158,840]; search window 19–7 cm. `rois.json` also holds an older, wider `typeB_1` ROI [203,200,265,803] that is not used |

## 5. Validation (all against the user's hand labels; error = detected − clicked snow line)

Labels: gamecameraN typeM_1 55, gamecameraN barber_1 40, BrinnoN 49, BrinnoE typeM_1 16, typeM_2 32, typeM_5 31 rows (the detector scores 21 of the
typeM_2 rows and 27 of the typeM_5 rows; the rest are in frames too dim to measure). BrinnoE typeM_1 includes 9 rows that were meant for
typeM_2 (the user labelled a typeM_2 frame list in the typeM_1 tool); their clicks are valid typeM_1 labels and were kept, so the
`BrinnoE_typeM_2_next_to_label.txt` list (9 frames) still has to be labelled in the typeM_2 tool.

- **Game camera, 55 labels**: mean abs error 0.61 cm (rmse 1.61, max 10.0). Unflagged n=47: 0.20 cm, max 0.70, bias
  −0.10. Flagged n=8: 3.0 cm. All 6 frames off by >0.75 cm are flagged; 2 of 8 flags are false alarms. Unflagged IR frames are within
  0.30 cm. Depth series: 11.7 → 16.3 cm.
  Remaining wrong (flagged): Nov 27 00:47 (+10.0, low-contrast IR), Nov 29 00:56 (+4.4), Nov 28 17:02 (−1.9, falling snow
  flakes brighten the gaps), Nov 29 19:58/20:00/20:01 IR (+2.3, marks overestimate). ~45 frames are neither labelled nor flagged.
- **History of the game-camera detector**: steps only 0.37 cm on first 28 labels → 1.56 cm on 36 labels (8 wrong) after
  the user labelled hard frames → squares cap 0.63 cm (3 wrong) → 0.61 cm on 55 labels (6 wrong, all flagged).
- **BrinnoN, 49 labels** (33 when the saturation flag was designed): before the flag 0.78 cm mean, 2.44 max, 12 frames >0.75 cm
  (on the first 33). With all 49: unflagged n=35 0.57 cm mean, 1.20 max, bias −0.13; flagged n=14 mean 1.28, max 2.44, bias −0.94.
  All 8 frames off by >1.5 cm are flagged; 4 of 14 flags are false alarms. Leave-one-out on the first 19 labels was 0.57 cm.
  Seven unflagged frames are 0.77–1.20 cm off (Nov 27 19:05; Nov 28 01:35, 17:35; Nov 29 17:45, 18:25, 19:25, 23:45).
  **The saturation threshold was tested on the 16 new labels** (six frames in the 0.12–0.6 range): saturation <0.12 n=30 mean 0.55;
  0.12–0.3 (unflagged) n=5 mean 0.67, max 0.98; 0.3–0.6 (flagged) n=6 mean 1.19, max 2.44; >0.6 n=8 mean 1.35. So 0.3 holds, but only
  one lighting episode (Nov 29 clear-sky afternoon) is behind it.
- **Barber pole, 29 labels**: before the IR correction mean abs error 0.33 cm (max 1.02), IR 0.39 cm with bias −0.33
  and 4 frames off by 0.75–1.02 cm. After it: **0.21 cm (max 0.70), 0 frames off by >0.75 cm**; colour n=6 0.12 cm, IR n=23
  0.23 cm (bias −0.01). The IR figure is in-sample; the leave-one-out IR error is 0.24 cm (raw 0.38). 3 of 100 frames are
  flagged. Independent check on the unlabelled frames (89 that neither this detector nor the Type M detector flags):
  colour within 1 cm of the usual pole−Type M offset on 19 of 20; IR on 66 of 69 (was 56 of 67 before the correction), none
  over 2 cm; IR and colour offsets agree (−0.34 vs −0.25 cm; were −0.76 vs −0.25). Pre-event IR frames: median 11.14 cm
  (was 10.58), sd 0.31; plateau unchanged at 16.5. Remaining scatter is about 0.3–0.4 cm per frame, noise that a temporal
  average would reduce. The signal choice by lighting and the window were made on the same labels; only 6 are colour frames.
  **With 40 labels (11 new, mostly colour frames):** unflagged n=37 mean 0.25 cm (max 1.27). Colour n=14 0.30 cm (bias +0.19, max 1.27:
  three dusk colour frames with snow near 10.8 cm read +0.66, +0.81 and +1.27); IR unflagged n=23 0.23 cm (bias −0.01, max 0.70). Three
  flagged IR frames (Nov 27 11:15 and 15:56, Nov 28 13:50) read about 16 cm against a true 10–11 (5–6 cm off) and are correctly flagged.
  The colour figure is therefore 0.30 cm, not 0.12; the earlier value rested on 6 frames.
- **BrinnoE** (after labelling the Nov 27 frames; offsets refit, gates unchanged): typeM_2 scores 21 labels: unflagged n=14
  mean 1.07 cm (max 4.66), flagged n=7 mean 3.4. typeM_5 scores 17: unflagged n=14 mean 0.68 (max 6.00), flagged n=3 mean 6.5.
  **Three unflagged frames are 4–6 cm too deep**: typeM_2 Nov 27 01:40 and 02:30 (16.1 cm vs 11.6) and typeM_5 Nov 27 00:40 (19.4 vs
  13.5), all in the Nov 27 00:00–03:00 UTC dusk. Without them the other unflagged frames are within 1.5 cm (typeM_2 n=12 mean 0.50;
  typeM_5 n=13 mean 0.27, max 0.59). **After 10 more typeM_5 labels (27 scored):** unflagged n=20 mean 0.56 (max 6.00, the one dusk
  miss; the rest mean 0.27), flagged n=7 mean 6.7 (five off >1.5 cm, up to 20 cm). Unflagged by period: pre-event n=9 0.88, event n=3
  0.34, post-event plateau n=8 **0.28 (max 0.51)**, which is the first real check of the plateau. typeM_2 has no new labels yet.
  Before the Nov 27 labels the unflagged figures looked like 0.59 and 0.29 cm because every
  label was inside the event; the gates were chosen on the labels, so even these are partly in-sample.
- **Calibration vs typed readings** (weaker truth): gamecameraN 0.34, BrinnoN 0.72, typeM_2 0.45, typeM_5 0.25,
  typeM_1 1.16 cm.
- **Cross-camera** (using clicks): BrinnoN vs game camera 11 matched times, mean 0.20 cm, slope 1.00. East gages:
  slopes 1.13 (typeM_2) and 1.18 (typeM_5), offsets +0.4 and +2.6 cm from the detections, i.e. different gages with ~15–20% more local
  accumulation (by the labels typeM_2 is level with the game camera before the event and ~1 cm above it after; typeM_5 is 1.8 cm above it before and ~2.6 after).
  Without the outlier flags the east gages scatter 2.8 and 5.6 cm against the game camera; the flags rescue them.

## 6. Lessons and rejected ideas (so they are not retried blindly)

- **Lighting breaks brightness-step detection**: shadows, sunset, IR falloff change the gage face partway down; the
  step lands on the lighting. Fix = bound with the squares, which do not depend on brightness.
- Rejected on the game camera: second-step segmentation, "lowest significant peak", and relative-contrast squares
  (it underestimates the snow height, which puts the cap below the true snow line and cuts the detection short, with
  errors to −2.3 cm; an overestimate only loosens the cap, so that direction is the safe one).
  A hypothesis that clipping biased the marks fit was wrong (changing the clip changed nothing); the real cause of the
  Nov 28 17:02 miss is flakes brightening the gaps. Do not tune rules to two failing frames.
- The brightness-step detector ported to BrinnoN: 8.1 cm mean error (edge signal ≈ 0). Hence squares-only.
- With the default gate of 10 the east gages had only 1–2 usable labelled frames; their gates (6.5, 6.0) were set lower.
  Below ~6 gray levels the squares estimate is erratic.
- **The Nov 29 sunny-evening failure (BrinnoN)**: direct low sun blows the face out to yellow down to ~17.5 cm, then a
  dark blue-gray band to the snow. The `max`-of-neighbours contrast reads the 18 cm square at 3–5× the reference and
  a buried 14 cm square as visible, so the detector steps 15.2 → 16.9 → 14.7 → 17.1 cm while the truth is 15.9–16.7. The fit
  residual does not warn. An earlier idea (the fit snapping to whole 2 cm squares) was only partly right.
  - Tried and rejected: **mean** of the two neighbouring gaps instead of max (BrinnoN leave-one-out 0.83 → 0.56 cm,
    but on the east gages it is far worse: bias +4.8 cm, errors to 28 cm); **fit residual** as a flag (separates
    BrinnoN's bad block, but would flag half of the good typeM_5 frames); unclipped contrast > 1.5 (good frames exceed it).
  - Adopted: the **saturation flag** (0.00–0.18 on every frame within 1.2 cm; 0.56–0.68 on the 9 overexposed frames,
    7 of them off by 1.5–2.4 cm). Derived from one lighting episode. The 0.18–0.56 gap is empty only among *labelled* frames: 13 unlabelled
    usable BrinnoN frames have saturation 0.12–0.57 (nine at 0.19–0.29, just under the 0.3 threshold), so the threshold is
    untested where it matters; labelling those frames (`outputs/step5/BrinnoN_typeM_1_next_to_label.txt`) is the test.
- Typed whole-cm readings are noisy on Brinno (six frames typed 11 cm while the click moved 11.4 → 13.1 cm). Use the
  clicked snow line for scoring and cross-camera checks.
- The earlier "97% within 1 cm of the game camera" for BrinnoN used matches within 6 min and missed the Nov 29
  evening; the final plot exposed it. Check agreement against *all* labels and the plotted series, not only matched pairs.
- Outlier flags catch isolated points, not runs of consecutive bad frames.
- **Dusk failures on the east gages (Nov 27, 00:00–03:50 UTC)**: typeM_2 flips between ~11.9 and 16.1–20.0 cm; in that window
  most readings are wrong, so no median filter over neighbours can fix it (the median is wrong too). Not overexposure (face
  saturation 0.00–0.09 against the 0.3 flag), and not dimness (wrong frames have face brightness 65–89 and 165–181; correct ones
  77–184, including dim event frames). Contrast `ref` 6.5–19.5 overlaps the good frames' 7–12, so the gate does not help. No
  separating feature was found; do not add a flag without one.
- **`fit_mark_bias.py` used to default its gate to 10 and silently overwrote a gage's stored gate** (typeM_2 6.5, typeM_5 6.0), refitting
  the offset on a handful of frames. It now keeps the stored gate unless `--min-ref` is given. Gates: BrinnoN 10, typeM_2 6.5, typeM_5 6.0.

## 7. Known problems and open work

- Brinno gages are unmeasurable in the dark; the east gages have essentially no measurements after ~02:00 Nov 29.
- East-gage dusk failures (confirmed by labels): three unflagged frames on Nov 27, 00:00–03:00 UTC read 4–6 cm too deep (see §6).
  Other unlabelled stretches are still unchecked.
- The flag threshold and contrast gates are tuned on one event and tiny east-gage label sets.
- BrinnoN reads ~1 cm shallow in the 17:45–19:25 stretch of Nov 29 (unflagged).
- The ROI stops about 6 cm above the ground; shallower snow cannot be detected.
- Not done: barber poles and unmarked poles (no 2 cm squares; the 10 cm colour bands would be the cue; start with
  gamecameraN barber_1, calibrated, still needs a snow-line detector), BrinnoE typeM_3/typeM_4/typeM_1, step 6 (combine cameras into one series with uncertainty).
- Best next fixes in order: (1) temporal combination for BrinnoN anchored to the game camera (evening errors alternate in
  sign, so averaging should cut them to ~0.5 cm); (2) find what separates the east-gage dusk failures from the good frames (25 pre-event labels now exist); (3) decide whether the pole's 0.4 cm offset from the Type M gage is the pole zero, and average the pole detections over a few hours (per-frame scatter is 0.3–0.4 cm).

## 8. Working agreements with the user

- **Commit and push only when asked.** The user says "commit this" / "push" explicitly. Commit only the files that belong
  to the work just discussed; leave other uncommitted files (often the user's new annotations) out and say so.
  Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. Remote:
  `git@github.com:rcjackson/aarc-drifts`, branch `main`.
- **Annotation CSVs and `rois.json` are the user's work.** Never edit them. Commit them when asked.
- When the user labels frames, rerun the detector and report the result against the *new* labels honestly, including
  the worse headline numbers when the new labels were on known failure cases (report the split by flagged/unflagged).
- Report limits plainly: say when an accuracy figure is optimistic (tuned on its own labels, tiny sample, one event).
- Plots follow the dataviz skill: thin marks, hairline grid, legend for 2+ series, caveat on the chart, off-scale points
  pinned and counted, accuracy stated in the footnote. Check the rendered PNG for overlaps before reporting.
- To get new labels, write a list file under `outputs/step5/` and give the user the `annotate.py --files-from` command
  (ordered by importance: flagged frames, detection/marks disagreements, unflagged runs, then low-contrast spot checks).
- **Check new labels before scoring them.** Labels have been entered in the wrong gage's file and with the top and snow clicks
  swapped (8 rows in 4 files, plus 9 typeM_2-list rows landing in `BrinnoE_typeM_1.csv`). For every label file confirm: both clicks
  inside the gage's ROI; the top click maps to ≈100 cm (110 for `barber_1`) and the snow click to 4–30 cm; the typed reading is within
  ~3 cm of the click; the new row count matches the list given. A swapped row has a top click near the snow depth and a snow click near
  100 cm. Report anything odd and ask before fixing; never edit labels silently. The annotator writes **CRLF** line endings, so rewrite
  with `lineterminator='\r\n'` (except `gamecameraN_barber_1.csv`, which is LF at HEAD) or the diff shows every row changed.
- Keep data and personal/project details out of any external service call.

"""Calibrate a Type M gage: ROI rectification + pixel -> cm scale.

Reads the ROI from annotations/rois.json (drawn with annotate.py), estimates the
tilt, finds the 10 cm bars on clean daylight frames, fits the scale, and writes
calibration/<camera>_<gage>.json. If annotations exist, validates the scale
against your hand-read snow-line readings and writes a QA overlay image.

Usage:
    python -I scripts/calibrate_gage.py gamecameraN typeM_1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.frames import CAMERAS, DEFAULT_ROOT, list_frames  # noqa: E402
from snowdepth.gage import (GageGeometry, estimate_rotation, find_bar_band, find_mark_cols,  # noqa: E402
                            fit_projective, locate_bars, normalise_face)

COLOR_SAT = 40          # mean HSV saturation above which a frame counts as colour (not IR/grey)
FACE_ROWS_FRAC = (0.086, 0.86)   # rows (fraction of ROI height) over which face brightness is measured


def overlay(geom: GageGeometry, bgr_rect: np.ndarray, out: Path, x_crop=(50, 150), scale=3) -> None:
    """Rectified daylight strip with predicted cm ticks drawn beside the gage face."""
    img = bgr_rect[:, x_crop[0]:x_crop[1]]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    right = img.shape[1]
    for cm in range(5, 101):  # below the lowest bar this is extrapolated by the projective fit
        y = round(float(geom.cm_to_y(cm)) * scale)
        if cm % 10 == 0:
            cv2.line(img, (right - 60, y), (right, y), (0, 0, 255), 2)
            cv2.putText(img, str(cm), (right - 98, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        elif cm % 5 == 0:
            cv2.line(img, (right - 40, y), (right, y), (0, 200, 255), 2)
        elif cm % 2 == 0:
            cv2.line(img, (right - 25, y), (right, y), (0, 200, 0), 1)
        else:
            cv2.line(img, (right - 12, y), (right, y), (200, 200, 200), 1)
    cv2.imwrite(str(out), img)


def validate(geom: GageGeometry, ann: pd.DataFrame, out_csv: Path) -> None:
    ok = ann[ann.status == "ok"].copy()
    ok["pred_cm"] = [float(geom.y_to_cm(geom.to_rect(sx, sy)[1])) for sx, sy in zip(ok.snow_x, ok.snow_y)]
    ok["err_cm"] = ok.pred_cm - ok.reading_cm
    ok["top_cm"] = [float(geom.y_to_cm(geom.to_rect(tx, ty)[1])) for tx, ty in zip(ok.top_x, ok.top_y)]
    ok[["time_utc", "reading_cm", "pred_cm", "err_cm", "top_cm"]].to_csv(out_csv, index=False)
    e = ok.err_cm
    print(f"\nValidation vs {len(ok)} hand readings (readings are whole cm, so +-0.5 is label noise):")
    print(f"  bias {e.mean():+.2f} cm | rmse {np.sqrt((e ** 2).mean()):.2f} cm | "
          f"mae {e.abs().mean():.2f} cm | max |err| {e.abs().max():.2f} cm")
    print(f"  top-of-gage clicks map to {ok.top_cm.median():.1f} cm (median; gage top should be ~100)")
    pre, post = ok[ok.reading_cm <= 12], ok[ok.reading_cm >= 15]
    print(f"  depth change (mean reading 15+ minus <=12): labels {post.reading_cm.mean() - pre.reading_cm.mean():+.1f} cm, "
          f"calibrated {post.pred_cm.mean() - pre.pred_cm.mean():+.1f} cm")
    print(f"  per-row table: {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=CAMERAS)
    ap.add_argument("gage")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--face-band", type=int, nargs=2, default=(72, 84), metavar=("X0", "X1"),
                    help="columns of plain gage face in the rectified ROI")
    ap.add_argument("--bar-band", type=int, nargs=2, default=(96, 100), metavar=("X0", "X1"),
                    help="columns where only the 10 cm bars/5 cm wedges are dark (no dots, squares, numerals)")
    ap.add_argument("--select", choices=("colour", "bright"), default="colour",
                    help="calibration frames: 'colour' drops IR/grey frames (game camera); 'bright' keeps frames "
                         "with ROI mean brightness in (--min-brightness, --max-brightness) (colour-only cameras)")
    ap.add_argument("--min-brightness", type=float, default=130)
    ap.add_argument("--max-brightness", type=float, default=235)
    ap.add_argument("--rot-limit", type=float, default=6.0, help="largest tilt (deg) to search")
    ap.add_argument("--auto-bands", action="store_true",
                    help="find the bar band automatically (needs --spacing, or labels to infer it); "
                         "the face band is then the strip just left of it")
    ap.add_argument("--auto-marks", action="store_true",
                    help="find the columns of the 2 cm squares and store them (needed by the snow line detector "
                         "for gages other than the game camera's)")
    ap.add_argument("--spacing", type=float, help="expected px between 10 cm bars (for --auto-bands)")
    ap.add_argument("--out", type=Path, default=Path("outputs/step3"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rois = json.loads(Path("annotations/rois.json").read_text())
    roi = tuple(rois[f"{args.camera}/{args.gage}"])
    x, y, w, h = roi

    frames = list_frames(args.camera, args.root)
    crops = [cv2.imread(str(f.path))[y:y + h, x:x + w] for f in frames]
    if args.select == "colour":
        keep = [cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 1].mean() > COLOR_SAT for c in crops]
    else:
        keep = [args.min_brightness < cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).mean() < args.max_brightness for c in crops]
    color = [c for c, k in zip(crops, keep) if k]
    other = [c for c, k in zip(crops, keep) if not k]
    print(f"{len(frames)} frames: {len(color)} used for calibration ({args.select}), {len(other)} not")
    if len(color) < 5:
        sys.exit("too few calibration frames; adjust --select/--min-brightness")

    gray = lambda c: cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)  # noqa: E731
    rot_frames = color[:: max(1, len(color) // 40)]   # at most ~40 frames; rotation is cheap but not that cheap
    rot, rot_sd = estimate_rotation([gray(c) for c in rot_frames], limit=args.rot_limit)
    msg = f"rotation: {rot:+.2f} deg (sd {rot_sd:.2f} over {len(rot_frames)} frames)"
    if args.select == "colour" and other:
        msg += f"; IR cross-check {estimate_rotation([gray(c) for c in other[:20]], limit=args.rot_limit)[0]:+.2f} deg"
    print(msg)
    face_rows = (round(FACE_ROWS_FRAC[0] * h), round(FACE_ROWS_FRAC[1] * h))

    # Provisional geometry (no scale yet) just to reuse the rectify code.
    geom = GageGeometry(args.camera, args.gage, roi, rot, tuple(args.face_band), tuple(args.bar_band),
                        [], [], (0, 0, 0), 0.0, len(color))
    rect_gray = [gray(geom.rectify_roi(c)).astype(np.float32) for c in color]
    if args.auto_bands:
        spacing = args.spacing
        ann_path = Path("annotations") / f"{args.camera}_{args.gage}.csv"
        if spacing is None and ann_path.exists():
            a = pd.read_csv(ann_path)
            a = a[a.status == "ok"]
            spacing = float(((a.snow_y - a.top_y) / (100 - a.reading_cm)).median() * 10)
        if spacing is None:
            sys.exit("--auto-bands needs --spacing or an annotation file to infer it")
        # Rough normalisation by the median of the whole ROI just to find the band.
        pre = [r / max(float(np.median(r)), 1.0) for r in rect_gray]
        (b0, b1), score = find_bar_band(pre, spacing)
        geom.bar_band = (b0, b1)
        geom.face_band = (max(0, b0 - 8), max(1, b0 - 2))
        print(f"auto bands (expected bar spacing {spacing:.1f} px): bars x={b0}-{b1} (score {score:.3f}), "
              f"face x={geom.face_band[0]}-{geom.face_band[1]}")
    norm = [normalise_face(r, geom.face_band, face_rows) for r in rect_gray]

    bar_y = locate_bars(norm, geom.bar_band)
    bar_cm = 100.0 - 10.0 * np.arange(len(bar_y))   # first bar is the 100 cm bar at the gage top
    a, b, c = fit_projective(bar_cm, bar_y)
    resid = bar_y - (a * bar_cm + b) / (1 + c * bar_cm)
    geom.bar_cm, geom.bar_y = bar_cm.tolist(), bar_y.tolist()
    geom.proj, geom.rms_px = (a, b, c), float(np.sqrt((resid ** 2).mean()))

    spacing = np.diff(bar_y)
    print(f"{len(bar_y)} bars ({bar_cm[0]:.0f}..{bar_cm[-1]:.0f} cm), spacing {spacing[0]:.1f} -> {spacing[-1]:.1f} px "
          f"({spacing[0] / 10:.2f} -> {spacing[-1] / 10:.2f} px/cm)")
    print(f"projective fit rms {geom.rms_px:.2f} px (= {geom.rms_px / (spacing.mean() / 10):.2f} cm)")
    if args.auto_marks:
        geom.mark_cols = find_mark_cols(geom, rect_gray[::3])
        print(f"2 cm square columns: x={geom.mark_cols[0]}-{geom.mark_cols[1]}")
    print(f"saved {geom.save()}")

    # QA overlay on the median colour frame.
    mid = color[len(color) // 2]
    pad = 35
    overlay(geom, geom.rectify_roi(mid), args.out / f"{args.camera}_{args.gage}_overlay.png",
            x_crop=(max(0, geom.bar_band[0] - pad), min(w, geom.bar_band[1] + pad)), scale=3 if h > 500 else 5)
    print(f"QA overlay: {args.out / f'{args.camera}_{args.gage}_overlay.png'}")

    ann_path = Path("annotations") / f"{args.camera}_{args.gage}.csv"
    if ann_path.exists():
        validate(geom, pd.read_csv(ann_path), args.out / f"{args.camera}_{args.gage}_validation.csv")


if __name__ == "__main__":
    main()

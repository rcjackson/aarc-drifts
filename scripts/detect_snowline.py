"""Detect the snow line on every frame of a calibrated gage and score it.

Needs calibration/<camera>_<gage>.json (scripts/calibrate_gage.py). Writes
outputs/step5/<camera>_<gage>_snowline.csv (one row per frame) and, if
annotations/<camera>_<gage>.csv exists, prints accuracy against your labels:
against the clicked snow-line position (precise) and the typed reading (whole cm).

Usage:
    python -I scripts/detect_snowline.py gamecameraN typeM_1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.frames import CAMERAS, DEFAULT_ROOT, list_frames  # noqa: E402
from snowdepth.gage import GageGeometry  # noqa: E402
from snowdepth.snowline import SAT_FRACTION_MAX, detect, face_saturation, flag_suspect  # noqa: E402

COLOR_SAT = 40
DAY_BRIGHTNESS = 110   # ROI mean gray above which a colour-only camera frame counts as daylight


def stats(label: str, e: pd.Series) -> None:
    print(f"  {label:<22} n={len(e):<3} bias {e.mean():+.2f} | mae {e.abs().mean():.2f} | "
          f"rmse {np.sqrt((e ** 2).mean()):.2f} | max {e.abs().max():.2f} cm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=CAMERAS)
    ap.add_argument("gage")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/step5"))
    ap.add_argument("--no-marks", action="store_true", help="disable the square-visibility cap (baseline)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    geom = GageGeometry.load(args.camera, args.gage)
    rows = []
    for f in list_frames(args.camera, args.root):
        roi = geom.crop(cv2.imread(str(f.path)))
        s = detect(geom, roi, use_marks=not args.no_marks)
        if f.camera.startswith("gamecamera"):   # has an IR night mode
            kind = "colour" if cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[..., 1].mean() > COLOR_SAT else "IR"
        else:                                    # colour-only: classify by brightness
            kind = "day" if cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean() > DAY_BRIGHTNESS else "dim"
        rows.append(dict(file=f.path.name, time_utc=f.time.isoformat(), kind=kind,
                         depth_cm=s.cm, y_rect=s.y_rect, evidence=s.evidence, usable=s.usable,
                         sat_face=face_saturation(geom, roi),
                         marks_cm=s.marks_cm, marks_ref=s.marks_ref, marks_used=s.marks_used,
                         ev_face=s.evidence_face, ev_edge=s.evidence_edge,
                         cm_face_only=float(geom.y_to_cm(s.y_face)), cm_edge_only=float(geom.y_to_cm(s.y_edge))))
    det = pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)
    det["suspect"] = flag_suspect(det.depth_cm.to_numpy(), det.evidence.to_numpy())
    if geom.mark_bias_cm is not None:      # squares-only gages: overexposed faces read 1.5-2.5 cm shallow
        det["overexposed"] = det.sat_face > SAT_FRACTION_MAX
        det["suspect"] |= det.overexposed & det.usable
    out = args.out / f"{args.camera}_{args.gage}_snowline.csv"
    det.to_csv(out, index=False)
    suspect_list = args.out / f"{args.camera}_{args.gage}_suspect.txt"
    suspect_list.write_text("# frames flagged by flag_suspect(); label with annotate.py --files-from\n"
                            + "\n".join(det.loc[det.suspect, "file"]) + "\n")
    print(f"{len(det)} frames ({int(det.usable.sum())} with a usable measurement) -> {out}")
    print(f"{int(det.suspect.sum())} suspect frames -> {suspect_list}")

    ann_path = Path("annotations") / f"{args.camera}_{args.gage}.csv"
    if not ann_path.exists():
        return
    ann = pd.read_csv(ann_path)
    ann = ann[ann.status == "ok"].copy()
    ann["click_cm"] = [float(geom.y_to_cm(geom.to_rect(x, y)[1])) for x, y in zip(ann.snow_x, ann.snow_y)]
    m = ann.merge(det, on="file", suffixes=("", "_det"))
    if (~m.usable).any():
        print(f"\n{int((~m.usable).sum())} of {len(m)} labelled frames have no usable measurement (excluded below)")
    m = m[m.usable].copy()
    m["err_click"] = m.depth_cm - m.click_cm
    m["err_read"] = m.depth_cm - m.reading_cm
    m["err_face_only"] = m.cm_face_only - m.click_cm
    m["err_edge_only"] = m.cm_edge_only - m.click_cm
    m[["time_utc", "kind", "reading_cm", "click_cm", "depth_cm", "err_click", "err_read", "evidence",
       "ev_face", "ev_edge"]].to_csv(args.out / f"{args.camera}_{args.gage}_eval.csv", index=False)

    print(f"\nAccuracy on {len(m)} labelled frames (error = detected - label):")
    stats("fused vs click", m.err_click)
    stats("fused vs reading", m.err_read)
    for kind, s in m.groupby("kind"):
        stats(f"  {kind} vs click", s.err_click)
    print("  single-signal baselines vs click:")
    stats("  face-colour only", m.err_face_only)
    stats("  edge only", m.err_edge_only)
    bad = m[m.err_click.abs() > 0.75].sort_values("err_click", key=abs, ascending=False)
    print(f"\n{len(bad)} frames off by more than 0.75 cm:")
    if len(bad):
        print(bad[["time_utc", "kind", "click_cm", "depth_cm", "err_click", "evidence", "ev_face", "ev_edge"]]
              .round(2).to_string(index=False))
    print(f"\nEvidence on labelled frames: min {m.evidence.min():.2f}, median {m.evidence.median():.2f}")
    print(f"Evidence over all frames:    min {det.evidence.min():.2f}, "
          f"5th pct {det.evidence.quantile(0.05):.2f}, median {det.evidence.median():.2f}")


if __name__ == "__main__":
    main()

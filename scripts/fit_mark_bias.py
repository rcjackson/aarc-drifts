"""Fit the constant offset of the squares-based snow height for a low-resolution gage.

On coarse gages (Brinno, ~2 px/cm) the 2 cm squares give a stable but biased snow
height. This estimates the bias as the median of (marks estimate - clicked snow line)
over labelled frames with enough square contrast, reports leave-one-out accuracy, and
stores bias + contrast gate in calibration/<camera>_<gage>.json. Switches the detector to
squares-only mode for that gage. Needs a previous scripts/detect_snowline.py run (reads
its CSV, not the images); re-run detect_snowline.py afterwards.

Usage:
    python -I scripts/fit_mark_bias.py BrinnoN typeM_1 --min-ref 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.gage import GageGeometry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera")
    ap.add_argument("gage")
    ap.add_argument("--min-ref", type=float, default=None,
                    help="min reference square contrast (gray levels) for a frame to count as measurable "
                         "(default: the gage's stored gate if it has one, else 10)")
    ap.add_argument("--dir", type=Path, default=Path("outputs/step5"))
    args = ap.parse_args()

    geom = GageGeometry.load(args.camera, args.gage)
    if args.min_ref is None:
        args.min_ref = geom.mark_min_ref if geom.mark_min_ref is not None else 10.0
        print(f"contrast gate {args.min_ref} ({'stored' if geom.mark_min_ref is not None else 'default'})")
    det = pd.read_csv(args.dir / f"{args.camera}_{args.gage}_snowline.csv")
    ann = pd.read_csv(Path("annotations") / f"{args.camera}_{args.gage}.csv")
    ann = ann[ann.status == "ok"].copy()
    ann["click_cm"] = [float(geom.y_to_cm(geom.to_rect(x, y)[1])) for x, y in zip(ann.snow_x, ann.snow_y)]
    m = ann.merge(det[["file", "marks_cm", "marks_ref"]], on="file")
    use = m[(m.marks_ref >= args.min_ref) & m.marks_cm.notna()].copy()
    if len(use) < 5:
        sys.exit(f"only {len(use)} labelled frames with contrast >= {args.min_ref}; need at least 5")
    use["off"] = use.marks_cm - use.click_cm
    bias = float(use.off.median())
    loo = np.array([use.off.drop(i).median() for i in use.index])
    e_in, e_loo = use.off - bias, use.off.to_numpy() - loo
    print(f"{len(use)} of {len(m)} labelled frames have contrast >= {args.min_ref}")
    print(f"marks offset (marks - click): median {bias:+.2f} cm, sd {use.off.std():.2f}, range {use.off.min():+.2f}..{use.off.max():+.2f}")
    print(f"after removing it: in-sample mae {e_in.abs().mean():.2f} cm (max {e_in.abs().max():.2f}); "
          f"leave-one-out mae {np.abs(e_loo).mean():.2f} cm (max {np.abs(e_loo).max():.2f})")
    geom.mark_bias_cm, geom.mark_min_ref = bias, args.min_ref
    print(f"saved {geom.save()}  -> now run scripts/detect_snowline.py {args.camera} {args.gage}")


if __name__ == "__main__":
    main()

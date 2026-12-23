"""Fit the IR bias of a barber pole's snow line from labels and store it in the calibration.

The IR detection is pulled down when the snow is just above the pole's 10 cm white -> black band edge
(see src/snowdepth/pole.py). This fits the amplitude ``a`` of ``a * exp(-(cm - 10) / L)`` to the error
(raw detection - clicked snow line) of the labelled IR frames by least squares, reports leave-one-out
accuracy for several decay lengths, and writes ``ir_bias_amp_cm`` / ``ir_bias_len_cm`` into
calibration/<camera>_<gage>.json. Needs a previous scripts/detect_pole.py run (reads its ``raw_cm``).

Usage:
    python -I scripts/fit_pole_bias.py gamecameraN barber_1 [--length 2.0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.gage import GageGeometry  # noqa: E402
from snowdepth.pole import BAND_EDGE_CM, IR_BIAS_LEN_CM  # noqa: E402


def fit_amp(x: np.ndarray, e: np.ndarray, length: float) -> float:
    w = np.exp(-np.maximum(x - BAND_EDGE_CM, 0.0) / length)
    return float((w * e).sum() / (w * w).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera")
    ap.add_argument("gage")
    ap.add_argument("--length", type=float, default=IR_BIAS_LEN_CM, help="decay length in cm (default 2.0)")
    ap.add_argument("--dir", type=Path, default=Path("outputs/step5"))
    args = ap.parse_args()

    geom = GageGeometry.load(args.camera, args.gage)
    det = pd.read_csv(args.dir / f"{args.camera}_{args.gage}_snowline.csv")
    ann = pd.read_csv(Path("annotations") / f"{args.camera}_{args.gage}.csv")
    ann = ann[ann.status == "ok"].copy()
    ann["click_cm"] = [float(geom.y_to_cm(geom.to_rect(x, y)[1])) for x, y in zip(ann.snow_x, ann.snow_y)]
    m = ann.merge(det, on="file")
    m = m[(m.kind == "IR") & m.raw_cm.notna() & ~m.suspect]
    if len(m) < 8:
        sys.exit(f"only {len(m)} unflagged labelled IR frames; need at least 8")
    x, e = m.raw_cm.to_numpy(), (m.raw_cm - m.click_cm).to_numpy()
    print(f"{len(m)} labelled, unflagged IR frames; raw error: bias {e.mean():+.2f}, mean abs {np.abs(e).mean():.2f}, "
          f"max {np.abs(e).max():.2f} cm")
    print("  decay length -> amplitude, leave-one-out mean abs error:")
    for L in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
        r = []
        for i in range(len(x)):
            k = np.arange(len(x)) != i
            r.append(e[i] - fit_amp(x[k], e[k], L) * np.exp(-max(x[i] - BAND_EDGE_CM, 0.0) / L))
        print(f"    L={L:3.1f} cm: amplitude {fit_amp(x, e, L):+.2f}, LOO {np.abs(r).mean():.2f}")
    amp = fit_amp(x, e, args.length)
    geom.ir_bias_amp_cm, geom.ir_bias_len_cm = amp, args.length
    print(f"stored amplitude {amp:+.2f} cm, length {args.length} cm -> {geom.save()}")
    print("re-run scripts/detect_pole.py to apply it")


if __name__ == "__main__":
    main()

"""Detect the snow line on a barber pole in every frame and score it.

Scores against the hand-clicked snow line in annotations/<camera>_<gage>.csv, and against the Type M
gage on the same camera (``--compare-gage``) over *all* frames, which also checks the unlabelled ones.
Writes outputs/step5/<camera>_<gage>_snowline.csv and a time series PNG.

Usage:
    python -I scripts/detect_pole.py gamecameraN barber_1 --compare-gage typeM_1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.frames import CAMERAS, DEFAULT_ROOT, list_frames  # noqa: E402
from snowdepth.gage import GageGeometry  # noqa: E402
from snowdepth.pole import detect_pole  # noqa: E402
from snowdepth.snowline import flag_suspect  # noqa: E402

INK, INK2, GRID, SURFACE = "#1a1a1a", "#555555", "#e6e6e6", "#ffffff"
BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
YLIM = (8, 22)


def stats(label: str, e: pd.Series) -> None:
    e = e.dropna()
    print(f"  {label:34s} n={len(e):3d} bias {e.mean():+.2f} | mae {e.abs().mean():.2f} | max {e.abs().max():.2f} cm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=CAMERAS)
    ap.add_argument("gage")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--compare-gage", help="Type M gage on the same camera, e.g. typeM_1")
    ap.add_argument("--out", type=Path, default=Path("outputs/step5"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    geom = GageGeometry.load(args.camera, args.gage)
    rows = []
    for f in list_frames(args.camera, args.root):
        s = detect_pole(geom, geom.crop(cv2.imread(str(f.path))))
        rows.append(dict(file=f.path.name, time_utc=f.time.isoformat(), kind=s.kind, depth_cm=s.cm,
                         evidence=s.evidence, ref=s.ref, at_edge=s.at_edge, raw_cm=s.raw_cm))
    det = pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)
    # evidence does not separate good from bad IR frames (R^2 0.3-0.9 either way), so only the
    # neighbour-median outlier test and the window-edge test are used.
    det["suspect"] = flag_suspect(det.depth_cm.to_numpy(), np.ones(len(det))) | det.at_edge | det.depth_cm.isna()

    cmp = None
    if args.compare_gage:
        t = pd.read_csv(args.out / f"{args.camera}_{args.compare_gage}_snowline.csv")
        cmp = t[["file", "depth_cm", "suspect"]].rename(columns={"depth_cm": "other_cm", "suspect": "other_suspect"})
        det = det.merge(cmp, on="file", how="left")
    out = args.out / f"{args.camera}_{args.gage}_snowline.csv"
    det.to_csv(out, index=False)
    print(f"{len(det)} frames; {int(det.suspect.sum())} flagged ({int((det.kind == 'colour').sum())} colour, "
          f"{int((det.kind == 'IR').sum())} IR) -> {out}")

    ann_path = Path("annotations") / f"{args.camera}_{args.gage}.csv"
    m = None
    if ann_path.exists():
        ann = pd.read_csv(ann_path)
        ann = ann[ann.status == "ok"].copy()
        ann["click_cm"] = [float(geom.y_to_cm(geom.to_rect(x, y)[1])) for x, y in zip(ann.snow_x, ann.snow_y)]
        m = ann.merge(det, on="file", suffixes=("", "_d"))
        m["err"] = m.depth_cm - m.click_cm
        print(f"\nAccuracy on {len(m)} labelled frames (error = detected - clicked snow line):")
        stats("all", m.err)
        stats("not flagged", m.err[~m.suspect])
        for k, s in m.groupby("kind"):
            stats(f"{k}", s.err)
        bad = m[m.err.abs() > 0.75]
        print(f"  {len(bad)} frames off by more than 0.75 cm ({int(bad.suspect.sum())} flagged)")

    if cmp is not None:
        u = det[~det.suspect & ~det.other_suspect.fillna(True)].copy()
        u["diff"] = u.depth_cm - u.other_cm
        print(f"\nAgreement with {args.compare_gage} on all frames neither flags (n={len(u)}); "
              "the pole sits a steady ~0.4 cm below the Type M gage by the labels:")
        for k, s in u.groupby("kind"):
            dev = (s["diff"] - s["diff"].median()).abs()
            print(f"  {k:6s} n={len(s):2d} median diff {s['diff'].median():+.2f} | within 1 cm of it {int((dev <= 1).sum())}/{len(s)} "
                  f"| off by more than 2 cm: {int((dev > 2).sum())}")

    # time series
    t = pd.to_datetime(det.time_utc)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    if cmp is not None:
        g = det[~det.other_suspect.fillna(True)]
        ax.plot(pd.to_datetime(g.time_utc), g.other_cm, color=GRAY, lw=2, zorder=2, label=f"{args.compare_gage} (unflagged)")
    ok, bad_ = det[~det.suspect], det[det.suspect]
    for kind, mk in (("colour", "o"), ("IR", "s")):
        z = ok[ok.kind == kind]
        ax.plot(pd.to_datetime(z.time_utc), z.depth_cm, mk, ms=5, mfc=BLUE, mec=SURFACE, mew=1, ls="none", zorder=4,
                label=f"Pole, {kind} frame")
    inr = bad_[(bad_.depth_cm > YLIM[0]) & (bad_.depth_cm < YLIM[1])]
    ax.plot(pd.to_datetime(inr.time_utc), inr.depth_cm, "X", ms=8, mfc=ORANGE, mec=SURFACE, mew=1, ls="none", zorder=5,
            label="Pole, flagged")
    if m is not None:
        ax.plot(pd.to_datetime(m.time_utc), m.click_cm, "D", ms=6, mfc=GREEN, mec=SURFACE, mew=1, ls="none", zorder=3,
                label=f"Hand-labelled snow line ({len(m)})")
    ax.set_ylim(*YLIM)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#aaaaaa")
    ax.tick_params(length=0, labelsize=9.5)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_ylabel("Snow depth at the pole (cm)", fontsize=10)
    ax.set_xlabel("Time (UTC)", fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK2, ncol=2)
    fig.text(0.07, 0.975, f"Detected snow depth on the barber pole, {args.camera}", fontsize=13.5, fontweight="bold",
             color=INK, ha="left", va="top")
    fig.text(0.07, 0.915, f"{len(bad_)} of {len(det)} frames flagged. Edge strength is used in colour frames, "
             "pole-vs-background in IR.", fontsize=9.5, color=INK2, ha="left", va="top")
    fig.text(0.07, 0.01, "Automatic detection; first draft. The pole reads about 0.4 cm below the Type M gage by the labels.\n"
             "IR depths include a correction (fitted on the labels) for a bias near the pole's 10 cm band edge; "
             "leave-one-out error 0.24 cm.",
             fontsize=8.5, color=INK2, ha="left", va="bottom", linespacing=1.5)
    fig.subplots_adjust(left=0.08, right=0.975, top=0.85, bottom=0.19)
    png = args.out / f"{args.camera}_{args.gage}_timeseries.png"
    fig.savefig(png, dpi=150)
    print(f"plot -> {png}")


if __name__ == "__main__":
    main()

"""Plot the detected snow-depth time series for one gage.

Reads outputs/step5/<camera>_<gage>_snowline.csv (scripts/detect_snowline.py) and,
if present, outputs/step5/<camera>_<gage>_eval.csv for the hand-labelled snow line.

Usage:
    python -I scripts/plot_depth.py gamecameraN typeM_1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reference palette, light mode (categorical slots 1-3, validated all-pairs) and chrome tokens.
SERIES = {"detected": "#257de0", "suspect": "#f47230", "label": "#00b894"}
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SNOW_EVENT = ("2026-11-28T14:00", "2026-11-28T19:00")  # UTC, from the imagery readme
YLIM = (9.0, 24.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera")
    ap.add_argument("gage")
    ap.add_argument("--dir", type=Path, default=Path("outputs/step5"))
    args = ap.parse_args()

    det = pd.read_csv(args.dir / f"{args.camera}_{args.gage}_snowline.csv", parse_dates=["time_utc"])
    det = det.sort_values("time_utc").reset_index(drop=True)
    ev_path = args.dir / f"{args.camera}_{args.gage}_eval.csv"
    lab = pd.read_csv(ev_path, parse_dates=["time_utc"]) if ev_path.exists() else None

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    # Snow event wash + direct label.
    t0, t1 = (pd.Timestamp(t, tz="UTC") for t in SNOW_EVENT)
    ax.axvspan(t0, t1, color=INK, alpha=0.06, lw=0)
    ax.text(t0 + (t1 - t0) / 2, YLIM[0] + 0.3, "Snow event\n(14:00–19:00)", ha="center", va="bottom",
            fontsize=9, color=INK2)

    good, bad = det[~det.suspect], det[det.suspect]
    ax.plot(good.time_utc, good.depth_cm, color=SERIES["detected"], lw=2, solid_capstyle="round",
            solid_joinstyle="round", zorder=3)
    ax.plot(good.time_utc, good.depth_cm, "o", ms=5, mfc=SERIES["detected"], mec=SURFACE, mew=1.5,
            ls="none", zorder=4, label="Detected (all frames)")

    if lab is not None:
        ax.plot(lab.time_utc, lab.click_cm, "D", ms=7, mfc=SERIES["label"], mec=SURFACE, mew=1.5,
                ls="none", zorder=5, label=f"Hand-labelled snow line ({len(lab)} frames)")

    on, off = bad[bad.depth_cm <= YLIM[1] - 0.6], bad[bad.depth_cm > YLIM[1] - 0.6]
    ax.plot(on.time_utc, on.depth_cm, "X", ms=9, mfc=SERIES["suspect"], mec=SURFACE, mew=1.5,
            ls="none", zorder=6, label=f"Flagged as suspect ({len(bad)} frames)")
    for _, r in off.iterrows():  # off-scale: pin to the top edge and say so, never clip silently
        ax.plot(r.time_utc, YLIM[1] - 0.15, "^", ms=9, mfc=SERIES["suspect"], mec=SURFACE, mew=1.5, zorder=6, clip_on=False)
        ax.annotate(f"{r.depth_cm:.1f} cm\n(off scale)", (r.time_utc, YLIM[1] - 0.15), xytext=(9, -2),
                    textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK2)

    # Axes: hairline grid, recessive spines, UTC dates.
    ax.set_ylim(*YLIM)
    ax.set_xlim(det.time_utc.min().floor("D"), det.time_utc.max().ceil("D"))
    ax.set_yticks(np.arange(10, 25, 2))
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="both", length=0, labelsize=9.5)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", which="major", pad=14, labelsize=10)
    ax.tick_params(axis="x", which="minor", labelsize=8.5, length=0)
    ax.set_ylabel("Snow depth at gage (cm)", fontsize=10)
    ax.set_xlabel("Time (UTC)", fontsize=10, labelpad=8)

    leg = ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK2, handletextpad=0.4,
                    borderaxespad=0.2)
    for h in leg.legend_handles:
        h.set_markeredgecolor(SURFACE)

    # Title says what is shown; the caveat sits on the chart.
    start = good[good.time_utc < good.time_utc.min().floor("D") + pd.Timedelta(days=1)].depth_cm.median()
    end = good[good.time_utc >= good.time_utc.max().floor("D")].depth_cm.median()
    fig.text(0.07, 0.955, f"Detected snow depth at the Type M gage, {args.camera}", fontsize=13.5,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.07, 0.905, f"Median of unflagged frames: {start:.1f} cm on the first day, {end:.1f} cm on the last "
             f"(+{end - start:.1f} cm).", fontsize=10, color=INK2, ha="left", va="top")
    note = "Automatic detection; first draft."
    if lab is not None:
        wrong = lab[lab.err_click.abs() > 0.75]
        merged = wrong.merge(det[["time_utc", "suspect"]], on="time_utc", how="left")
        unflagged = int((~merged.suspect.fillna(False).astype(bool)).sum())
        note += (f" {len(wrong)} of {len(lab)} labelled frames are off by more than 0.75 cm; {unflagged} of those "
                 f"{'is' if unflagged == 1 else 'are'} not flagged.")
    note += "\nFlags catch isolated outliers only, and only the diamonds have been checked by hand."
    fig.text(0.07, 0.015, note, fontsize=8.5, color=INK2, ha="left", va="bottom", linespacing=1.5)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.22)

    out = args.dir / f"{args.camera}_{args.gage}_timeseries.png"
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()

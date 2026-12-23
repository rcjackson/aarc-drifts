"""Plot Brinno snow-depth detections against the game camera, one panel per gage.

Reads outputs/step5/<camera>_<gage>_snowline.csv written by scripts/detect_snowline.py.
Frames without a usable measurement (too dark to read the squares) are simply absent,
and lines break across those gaps.

Usage:
    python -I scripts/plot_brinno.py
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

# Reference palette, light mode: categorical slots 1-3 (one per Brinno gage) + chrome tokens.
PANELS = [("BrinnoN", "typeM_1", "#257de0"), ("BrinnoE", "typeM_2", "#f47230"), ("BrinnoE", "typeM_5", "#00b894")]
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REF = "#9c9c9c"                       # neutral for the game-camera reference
SNOW_EVENT = ("2026-11-28T14:00", "2026-11-28T19:00")
YLIM = (9.0, 24.0)
GAP = pd.Timedelta("90min")           # break lines across longer gaps (no measurement at night)


def segments(t: pd.Series, gap: pd.Timedelta):
    """Index slices of consecutive points less than ``gap`` apart."""
    brk = np.flatnonzero(t.diff().to_numpy() > gap.to_timedelta64())
    edges = np.r_[0, brk, len(t)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path("outputs/step5"))
    args = ap.parse_args()

    load = lambda cam, g: pd.read_csv(args.dir / f"{cam}_{g}_snowline.csv", parse_dates=["time_utc"]).sort_values("time_utc")  # noqa: E731
    game = load("gamecameraN", "typeM_1")
    game = game[~game.suspect]

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(10, 10.2), dpi=150, sharex=True, sharey=True, facecolor=SURFACE)
    t0, t1 = (pd.Timestamp(t, tz="UTC") for t in SNOW_EVENT)

    for i, (ax, (cam, gage, color)) in enumerate(zip(axes, PANELS)):
        d = load(cam, gage)
        u = d[d.usable]
        ok, bad = u[~u.suspect], u[u.suspect]
        ax.set_facecolor(SURFACE)
        ax.axvspan(t0, t1, color=INK, alpha=0.06, lw=0)
        ax.plot(game.time_utc, game.depth_cm, color=REF, lw=2, solid_capstyle="round", zorder=2,
                label="Game camera (unflagged detections)")
        for s in segments(ok.time_utc.reset_index(drop=True), GAP):
            seg = ok.iloc[s]
            ax.plot(seg.time_utc, seg.depth_cm, color=color, lw=2, solid_capstyle="round", zorder=3)
        ax.plot(ok.time_utc, ok.depth_cm, "o", ms=4.5, mfc=color, mec=SURFACE, mew=1, ls="none", zorder=4,
                label="Brinno, measured")
        inr, off = bad[bad.depth_cm <= YLIM[1] - 0.5], bad[bad.depth_cm > YLIM[1] - 0.5]
        ax.plot(inr.time_utc, inr.depth_cm, "X", ms=8, mfc=INK2, mec=SURFACE, mew=1, ls="none", zorder=5,
                label="Brinno, flagged (outlier or overexposed)")
        for _, r in off.iterrows():          # off-scale: pin to the top edge (count and max go in the panel subtitle)
            ax.plot(r.time_utc, YLIM[1] - 0.25, "^", ms=7, mfc=INK2, mec=SURFACE, mew=1, zorder=5)

        n_all, n_ok = len(d), int(d.usable.sum())
        ax.set_title(f"{cam} {gage}", loc="left", fontsize=11, fontweight="bold", color=INK, pad=19)
        sub = f"{n_ok} of {n_all} frames measurable ({100 * n_ok / n_all:.0f}%); {len(bad)} flagged"
        if len(off):
            sub += f", {len(off)} of them off scale (▲, up to {off.depth_cm.max():.0f} cm)"
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=INK2)
        ax.set_ylim(*YLIM)
        ax.set_yticks(np.arange(10, 25, 2))
        ax.grid(axis="y", color=GRID, lw=1, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="both", length=0, labelsize=9.5)
        if i == 0:
            ax.text(t0 + (t1 - t0) / 2, YLIM[0] + 0.3, "Snow event\n(14:00–19:00)", ha="center", va="bottom",
                    fontsize=8.5, color=INK2)
            leg = ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK2, handletextpad=0.4,
                            borderaxespad=0.2)
            for h in leg.legend_handles:
                h.set_markeredgecolor(SURFACE)

    ax = axes[-1]
    ax.set_xlim(pd.Timestamp("2026-11-27", tz="UTC"), pd.Timestamp("2026-11-30", tz="UTC"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", which="major", pad=14, labelsize=10)
    ax.tick_params(axis="x", which="minor", labelsize=8.5, length=0)
    ax.set_xlabel("Time (UTC)", fontsize=10, labelpad=4)
    fig.text(0.03, 0.5, "Snow depth at gage (cm)", rotation=90, va="center", ha="center", fontsize=10, color=INK2)

    fig.text(0.07, 0.978, "Snow depth detected by the Brinno cameras, against the game camera", fontsize=13.5,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.07, 0.95, "Only frames bright enough to read the 2 cm squares are measured. Lines break across the dark gaps.",
             fontsize=10, color=INK2, ha="left", va="top")
    fig.text(0.07, 0.012,
             "Automatic detection; first draft. BrinnoN is the same gage as the game camera's, so its depths are comparable directly.\n"
             "The east gages stand elsewhere: their absolute depth differs, and they rose about 15% more over the event.\n"
             "Against hand labels, unflagged BrinnoN frames are within 1.2 cm (24 labels, mean 0.5 cm). On the east gages 25 of 28 unflagged labelled frames are within 1.5 cm;\n"
             "the other 3 (Nov 27, 00:00-03:00 UTC, dusk) read 4-6 cm too deep, and unlabelled stretches are unchecked.\n"
             "BrinnoN's flags are mostly direct low sun blowing out the gage face (Nov 29, 20:00-24:00 UTC): those frames read up to 2.4 cm too shallow.",
             fontsize=8.5, color=INK2, ha="left", va="bottom", linespacing=1.5)
    fig.subplots_adjust(left=0.07, right=0.975, top=0.895, bottom=0.165, hspace=0.30)

    out = args.dir / "brinno_timeseries.png"
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()

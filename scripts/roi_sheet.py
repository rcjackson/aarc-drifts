"""Render every ROI of a camera (from annotations/rois.json) at several times, plus an overview.

For each camera writes, to outputs/roi_sheets/:
    <camera>_overview.jpg   full frame with the ROI boxes drawn and numbered
    <camera>_rois.png       one column per ROI, one row per time, each ROI upscaled to a common height

Usage:
    python -I scripts/roi_sheet.py BrinnoE BrinnoN
    python -I scripts/roi_sheet.py BrinnoE --times 2026-11-28T04:00 2026-11-28T20:00
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.frames import CAMERAS, DEFAULT_ROOT, list_frames  # noqa: E402

# Night, bright overcast day, low sun: spans the lighting the detector has to handle (UTC).
DEFAULT_TIMES = ("2026-11-28T04:00", "2026-11-28T20:00", "2026-11-29T22:00")
ROW_H = 360        # displayed height of every ROI
PAD = 10


def nearest(frames, when: str):
    t = datetime.fromisoformat(when).replace(tzinfo=timezone.utc)
    return min(frames, key=lambda f: abs((f.time - t).total_seconds()))


def label(img: np.ndarray, text: str, scale: float = 0.5) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cameras", nargs="+", choices=CAMERAS)
    ap.add_argument("--times", nargs="+", default=list(DEFAULT_TIMES), help="UTC, e.g. 2026-11-28T04:00")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/roi_sheets"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rois_all = json.loads(Path("annotations/rois.json").read_text())

    for cam in args.cameras:
        rois = {k.split("/")[1]: v for k, v in rois_all.items() if k.startswith(cam + "/")}
        if not rois:
            print(f"{cam}: no ROIs in annotations/rois.json")
            continue
        frames = list_frames(cam, args.root)
        picks = [nearest(frames, t) for t in args.times]
        names = sorted(rois)

        # Overview: one frame with all boxes.
        img = cv2.imread(str(picks[min(1, len(picks) - 1)].path))
        for i, n in enumerate(names, 1):
            x, y, w, h = rois[n]
            cv2.rectangle(img, (x - 3, y - 3), (x + w + 3, y + h + 3), (0, 255, 255), 2)
            cv2.putText(img, f"{n}", (x - 10, max(y - 10, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(args.out / f"{cam}_overview.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # ROI grid.
        rows = []
        for f in picks:
            full = cv2.imread(str(f.path))
            tiles = []
            for n in names:
                x, y, w, h = rois[n]
                c = full[y:y + h, x:x + w]
                s = ROW_H / h
                c = cv2.resize(c, (max(int(w * s), 150), ROW_H), interpolation=cv2.INTER_CUBIC) if w * s >= 150 else \
                    cv2.copyMakeBorder(cv2.resize(c, (int(w * s), ROW_H), interpolation=cv2.INTER_CUBIC), 0, 0, 0,
                                       150 - int(w * s), cv2.BORDER_CONSTANT, value=(40, 40, 40))
                tiles.append(c)
                label(tiles[-1], f"{n} {w}x{h}px x{s:.1f}")
            row = np.hstack([np.pad(t, ((0, 0), (0, PAD), (0, 0)), constant_values=255) for t in tiles])
            cv2.putText(row, f.stamp[5:16], (4, ROW_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            rows.append(row)
        wmax = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, PAD), (0, wmax - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
        out = args.out / f"{cam}_rois.png"
        cv2.imwrite(str(out), np.vstack(rows))
        print(f"{cam}: {len(names)} ROIs ({', '.join(names)}) -> {out}, {cam}_overview.jpg; frames: "
              + ", ".join(p.stamp[5:16] for p in picks))


if __name__ == "__main__":
    main()

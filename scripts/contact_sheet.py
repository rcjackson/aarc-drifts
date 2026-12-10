"""Build contact sheets of time-ordered frames for visual inspection.

Examples:
    python -I scripts/contact_sheet.py gamecameraN --every 1 --cols 10
    python -I scripts/contact_sheet.py BrinnoN --every 12
    python -I scripts/contact_sheet.py BrinnoN --start 2026-11-28T13:00 --end 2026-11-28T20:00 --every 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.frames import CAMERAS, DEFAULT_ROOT, between, list_frames  # noqa: E402


def make_sheet(frames, cols: int, thumb_w: int) -> np.ndarray:
    tiles = []
    for f in frames:
        img = cv2.imread(str(f.path), cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((thumb_w * 9 // 16, thumb_w, 3), np.uint8)
        h, w = img.shape[:2]
        img = cv2.resize(img, (thumb_w, round(h * thumb_w / w)), interpolation=cv2.INTER_AREA)
        label = f.stamp[5:16]  # MM-DD HH:MM
        cv2.rectangle(img, (0, 0), (118, 18), (0, 0, 0), -1)
        cv2.putText(img, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=CAMERAS)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--start", help="UTC, e.g. 2026-11-28T13:00")
    ap.add_argument("--end", help="UTC, exclusive")
    ap.add_argument("--every", type=int, default=1, help="keep every Nth frame")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--thumb-width", type=int, default=320)
    ap.add_argument("--max-frames", type=int, default=120, help="split into multiple sheets beyond this")
    ap.add_argument("--out", type=Path, default=Path("outputs/contact_sheets"))
    args = ap.parse_args()

    frames = list_frames(args.camera, args.root)
    if args.start or args.end:
        frames = between(frames, args.start or "2000-01-01", args.end or "2100-01-01")
    frames = frames[:: args.every]
    if not frames:
        sys.exit("no frames selected")

    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.camera}_{frames[0].time:%m%d%H%M}_every{args.every}"
    for part, i in enumerate(range(0, len(frames), args.max_frames)):
        chunk = frames[i:i + args.max_frames]
        sheet = make_sheet(chunk, args.cols, args.thumb_width)
        path = args.out / f"{tag}_p{part + 1}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{path}  ({len(chunk)} frames, {sheet.shape[1]}x{sheet.shape[0]})")


if __name__ == "__main__":
    main()

"""Interactive ground-truth annotation of snow depth on one staff gage.

Per camera + gage, you first drag an ROI box around the gage (saved to
annotations/rois.json, reused later by the detector). For each sampled frame you
then mark, in the zoomed ROI:

    1. left-click the TOP of the gage (the highest visible end)
    2. left-click the SNOW LINE where the snow meets the gage
    3. type the gage reading at the snow line in cm (digits, optional '.'), Enter

The reading is the depth label (gage zero is at ground). The two clicks give the
pixel positions used to check the detector and the pixel->cm scale.

Keys:  s skip frame | b back | u redo current frame | n mark "no snow line visible"
       q save & quit (progress is also saved after every frame)

Usage:
    python -I scripts/annotate.py gamecameraN typeM_1 --n 30
Re-running resumes: frames already in the CSV are skipped.

To label specific frames (e.g. ones the detector flagged) instead of a sample:
    python -I scripts/annotate.py gamecameraN typeM_1 --files-from outputs/step5/gamecameraN_typeM_1_suspect.txt
    python -I scripts/annotate.py gamecameraN typeM_1 --files gamecameraN-20261128_234207.JPG
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.frames import CAMERAS, DEFAULT_ROOT, list_frames, stratified_sample  # noqa: E402

ANN_DIR = Path("annotations")
SNOW_EVENT = ("2026-11-28T14:00", "2026-11-28T19:00")  # from the readme
FIELDS = ["camera", "gage", "time_utc", "file", "roi_x", "roi_y", "roi_w", "roi_h",
          "top_x", "top_y", "snow_x", "snow_y", "reading_cm", "status"]
ZOOM_MAX = (1500, 950)  # max display size of the ROI view
BANNER_H = 52           # instruction banner above the image
BANNER_MIN_W = 760      # minimum window width so the banner text is never clipped


def load_rois() -> dict:
    p = ANN_DIR / "rois.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_rois(rois: dict) -> None:
    ANN_DIR.mkdir(exist_ok=True)
    (ANN_DIR / "rois.json").write_text(json.dumps(rois, indent=2, sort_keys=True) + "\n")


def read_file_list(path: Path) -> list[str]:
    """Frame file names from a text list (one per line) or a CSV with a 'file' column."""
    if path.suffix.lower() == ".csv":
        with path.open() as fh:
            return [r["file"] for r in csv.DictReader(fh) if r.get("file")]
    lines = (ln.strip() for ln in path.read_text().splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def write_rows(path: Path, rows: list[dict]) -> None:
    ANN_DIR.mkdir(exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)


def annotate_frame(win: str, crop, scale: float, title: str):
    """Return ('ok', top, snow, reading) | ('skip'|'back'|'quit'|'nosnow', ...) in crop px."""
    h, w = crop.shape[:2]
    view0 = cv2.resize(crop, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
    state = {"top": None, "snow": None, "typed": "", "stage": 0}

    def draw():
        v = view0.copy()
        for key, col in (("top", (0, 200, 0)), ("snow", (0, 0, 255))):
            if state[key]:
                x, y = state[key]
                cv2.drawMarker(v, (round(x * scale), round(y * scale)), col, cv2.MARKER_CROSS, 24, 2)
        prompt = ["click gage TOP", "click SNOW LINE",
                  f"reading cm: {state['typed']}_  (Enter to confirm)"][state["stage"]]
        # Banner sits above the image (never covers the gage) on a canvas wide
        # enough for the text, however narrow the ROI is.
        canvas = np.zeros((BANNER_H + v.shape[0], max(v.shape[1], BANNER_MIN_W), 3), np.uint8)
        canvas[BANNER_H:, :v.shape[1]] = v
        for i, line in enumerate((f"{title} | {prompt}", "keys: s skip | b back | u redo | n no-snow | q quit")):
            cv2.putText(canvas, line, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, canvas)

    def on_mouse(event, x, y, *_):
        y -= BANNER_H
        if y < 0 or x >= view0.shape[1] or y >= view0.shape[0]:
            return  # click on the banner or the padding
        if event == cv2.EVENT_LBUTTONDOWN and state["stage"] < 2:
            key = ("top", "snow")[state["stage"]]
            state[key] = (x / scale, y / scale)
            state["stage"] += 1
            draw()

    cv2.setMouseCallback(win, on_mouse)
    draw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        ch = chr(k)
        if ch == "q":
            return ("quit",)
        if ch == "s" and state["stage"] < 2:
            return ("skip",)
        if ch == "b" and state["stage"] < 2:
            return ("back",)
        if ch == "n" and state["stage"] < 2:
            return ("nosnow", state["top"])
        if ch == "u":
            state.update(top=None, snow=None, typed="", stage=0)
        elif state["stage"] == 2:
            if ch in "0123456789." and len(state["typed"]) < 6:
                state["typed"] += ch
            elif k in (8, 127):
                state["typed"] = state["typed"][:-1]
            elif k in (10, 13) and state["typed"]:
                try:
                    return ("ok", state["top"], state["snow"], float(state["typed"]))
                except ValueError:
                    state["typed"] = ""
        draw()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=CAMERAS)
    ap.add_argument("gage", help="your label for the gage, e.g. typeM_1 or barber_2")
    ap.add_argument("--n", type=int, default=30, help="number of frames to sample (ignored with --files/--files-from)")
    ap.add_argument("--files", nargs="+", metavar="NAME",
                    help="annotate exactly these frames (file names) instead of a sample")
    ap.add_argument("--files-from", type=Path, metavar="LIST",
                    help="text file with one frame file name per line ('#' comments ok), or a CSV with a 'file' column")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--reroi", action="store_true", help="redraw the ROI")
    args = ap.parse_args()

    key = f"{args.camera}/{args.gage}"
    all_frames = list_frames(args.camera, args.root)
    wanted = list(args.files or [])
    if args.files_from:
        wanted += read_file_list(args.files_from)
    if wanted:
        by_name = {f.path.name: f for f in all_frames}
        missing = [n for n in wanted if n not in by_name]
        if missing:
            print(f"warning: {len(missing)} name(s) not found for {args.camera}: {missing[:5]}")
        frames = sorted({by_name[n] for n in wanted if n in by_name}, key=lambda f: f.time)
        if not frames:
            sys.exit("none of the requested files exist")
    else:
        frames = stratified_sample(all_frames, args.n, event=SNOW_EVENT)
    csv_path = ANN_DIR / f"{args.camera}_{args.gage}.csv"
    rows = read_rows(csv_path)
    done = {r["file"] for r in rows}

    win = "annotate"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    rois = load_rois()
    if key not in rois or args.reroi:
        # Use a daytime frame mid-sample for ROI selection.
        first = cv2.imread(str(frames[len(frames) // 2].path))
        print("Drag a box around the whole gage (include some ground below it), then Enter.")
        x, y, w, h = cv2.selectROI(win, first, showCrosshair=False)
        if w == 0 or h == 0:
            sys.exit("no ROI selected")
        rois[key] = [int(x), int(y), int(w), int(h)]
        save_rois(rois)
    x0, y0, rw, rh = rois[key]
    scale = min(ZOOM_MAX[0] / rw, ZOOM_MAX[1] / rh, 8.0)

    i = 0
    while i < len(frames):
        f = frames[i]
        if f.path.name in done:
            i += 1
            continue
        img = cv2.imread(str(f.path))
        crop = img[y0:y0 + rh, x0:x0 + rw]
        res = annotate_frame(win, crop, scale, f"{f.stamp} [{i + 1}/{len(frames)}]")
        if res[0] == "quit":
            break
        if res[0] == "back":
            # un-mark the previous annotated frame so it can be redone
            while i > 0:
                i -= 1
                prev = frames[i].path.name
                if prev in done:
                    rows = [r for r in rows if r["file"] != prev]
                    done.discard(prev)
                    write_rows(csv_path, rows)
                    break
            continue
        if res[0] == "skip":
            i += 1
            continue
        row = dict(camera=args.camera, gage=args.gage, time_utc=f.time.isoformat(), file=f.path.name,
                   roi_x=x0, roi_y=y0, roi_w=rw, roi_h=rh,
                   top_x="", top_y="", snow_x="", snow_y="", reading_cm="", status=res[0])
        if res[0] == "ok":
            _, top, snow, reading = res
            row.update(top_x=round(top[0] + x0, 1), top_y=round(top[1] + y0, 1),
                       snow_x=round(snow[0] + x0, 1), snow_y=round(snow[1] + y0, 1), reading_cm=reading)
        rows.append(row)
        done.add(f.path.name)
        write_rows(csv_path, rows)
        i += 1

    cv2.destroyAllWindows()
    print(f"{len(rows)} annotations in {csv_path}")


if __name__ == "__main__":
    main()

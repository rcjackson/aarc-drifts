"""Calibrate a barber pole: ROI rectification + pixel -> cm scale from its black/white bands.

A barber pole has no 2 cm squares or numbers, only bands that change every 10 cm, so the
scale comes from the band edges. Steps:

1. tilt from the colour daylight frames (same estimator as the Type M gage),
2. find the pole columns (high vertical variance) and average a row profile of the
   *brightest channel* (max of R, G, B). Red stains on the white bands are bright in that
   channel and stay invisible, while black bands stay dark, so only true black/white edges remain,
3. take the edges (alternating up/down), check they alternate and are ~10 cm apart,
4. assign gage heights ``top_cm - 10 k`` to the edges and fit the projective map used for the
   Type M gages.

The absolute height of the top edge cannot be read from the image. With labels it is inferred as
the multiple of 10 cm that best matches the typed readings (every other choice is off by >= 10 cm);
without labels pass ``--top-cm``.

Usage:
    python -I scripts/calibrate_pole.py gamecameraN barber_1 [--top-cm 110] [--compare-gage typeM_1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snowdepth.frames import CAMERAS, DEFAULT_ROOT, list_frames  # noqa: E402
from snowdepth.gage import GageGeometry, estimate_rotation, fit_projective  # noqa: E402

COLOR_SAT = 40                 # mean HSV saturation above which a frame counts as colour
BRIGHTNESS = (120, 230)        # mean gray window of a usable daylight ROI
SPACING_TOL = 0.15             # edge spacings must be within this fraction of the median


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _refine(d: np.ndarray, i: int, sign: int) -> float:
    a, b, c = sign * d[i - 1], sign * d[i], sign * d[i + 1]
    den = a - 2 * b + c
    return i + (0.5 * (a - c) / den if den != 0 else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=CAMERAS)
    ap.add_argument("gage")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--top-cm", type=float, help="gage height of the first (top) edge; inferred from labels if absent")
    ap.add_argument("--rot-limit", type=float, default=6.0)
    ap.add_argument("--prominence", type=float, default=10.0, help="min gray-level step for a band edge")
    ap.add_argument("--compare-gage", help="another gage on the same camera to cross-check against (e.g. typeM_1)")
    ap.add_argument("--out", type=Path, default=Path("outputs/step3"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rois = json.loads(Path("annotations/rois.json").read_text())
    x, y, w, h = rois[f"{args.camera}/{args.gage}"]
    frames = list_frames(args.camera, args.root)
    crops = []
    for f in frames:
        c = cv2.imread(str(f.path))[y:y + h, x:x + w]
        sat = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 1].mean()
        gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).mean()
        if sat > COLOR_SAT and BRIGHTNESS[0] < gray < BRIGHTNESS[1]:
            crops.append(c)
    if len(crops) < 3:
        sys.exit(f"only {len(crops)} usable colour daylight frames")
    print(f"{len(crops)} colour daylight frames of {len(frames)}")

    # 1. tilt
    sub = crops[::max(1, len(crops) // 15)]
    rot, rot_sd = estimate_rotation([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in sub], limit=args.rot_limit)
    print(f"rotation {rot:+.2f} deg (sd {rot_sd:.2f})")
    rect = [_rotate(c, rot) for c in crops]

    # 2. pole columns and brightest-channel profile
    gray = [cv2.cvtColor(r, cv2.COLOR_BGR2GRAY).astype(np.float32) for r in rect]
    v = np.mean([g[int(.18 * h):int(.95 * h)].std(0) for g in gray], axis=0)
    pk = int(np.argmax(v))
    lo = hi = pk
    while lo > 0 and v[lo - 1] > v[pk] / 2:
        lo -= 1
    while hi < len(v) - 1 and v[hi + 1] > v[pk] / 2:
        hi += 1
    c0, c1 = lo + (hi - lo) // 4, hi - (hi - lo) // 4 + 1
    print(f"pole columns {lo}-{hi} (profile on {c0}-{c1 - 1})")
    prof = np.mean([r.max(2).astype(np.float32)[:, c0:c1].mean(1) for r in rect], axis=0)
    d = np.gradient(cv2.GaussianBlur(prof.reshape(-1, 1), (0, 0), 2.0)[:, 0])

    # 3. edges
    up, _ = find_peaks(d, prominence=args.prominence, distance=25)
    dn, _ = find_peaks(-d, prominence=args.prominence, distance=25)
    edges = sorted([(_refine(d, int(i), 1), 1) for i in up] + [(_refine(d, int(i), -1), -1) for i in dn])
    rows = np.array([e[0] for e in edges])
    kinds = [e[1] for e in edges]
    gaps = np.diff(rows)
    print(f"{len(rows)} band edges; spacings (px): {np.round(gaps, 1).tolist()}")
    if any(kinds[i] == kinds[i + 1] for i in range(len(kinds) - 1)):
        sys.exit("edges do not alternate between black->white and white->black; adjust --prominence")
    if np.abs(gaps / np.median(gaps) - 1).max() > SPACING_TOL:
        sys.exit(f"an edge spacing deviates more than {SPACING_TOL:.0%} from the median; adjust --prominence")

    # 4. absolute reference + fit
    ann_path = Path("annotations") / f"{args.camera}_{args.gage}.csv"
    ann = None
    if ann_path.exists():
        ann = pd.read_csv(ann_path)
        ann = ann[ann.status == "ok"].copy()
    geom = GageGeometry(camera=args.camera, gage=args.gage, roi=(x, y, w, h), rotation_deg=float(rot),
                        face_band=(lo, hi), bar_band=(lo, hi), bar_cm=[], bar_y=[], proj=(1.0, 0.0, 0.0),
                        rms_px=0.0, n_frames=len(crops))
    ys = None
    if ann is not None and len(ann):
        ys = np.array([geom.to_rect(a, b)[1] for a, b in zip(ann.snow_x, ann.snow_y)])

    def fit(top: float):
        z = top - 10.0 * np.arange(len(rows))
        a, b, c = fit_projective(z, rows)
        return z, (a, b, c)

    top = args.top_cm
    if top is None:
        if ys is None:
            sys.exit("no labels to infer the top height from; pass --top-cm")
        scores = {}
        for t in np.arange(10.0 * len(rows), 10.0 * len(rows) + 61, 10.0):
            z, (a, b, c) = fit(t)
            scores[t] = float(np.median(np.abs((ys - b) / (a - c * ys) - ann.reading_cm.to_numpy())))
        ranked = sorted(scores.items(), key=lambda kv: kv[1])
        print("top edge height vs median |click - typed|: " + ", ".join(f"{t:.0f}: {s:.2f}" for t, s in ranked[:4]))
        if ranked[1][1] - ranked[0][1] < 3.0:
            sys.exit("the labels do not separate the top-height candidates; pass --top-cm")
        top = ranked[0][0]
    z, proj = fit(top)
    a, b, c = proj
    resid = rows - (a * z + b) / (1 + c * z)
    rms = float(np.sqrt((resid ** 2).mean()))
    geom.bar_cm, geom.bar_y, geom.proj, geom.rms_px = [float(t) for t in z], [float(r) for r in rows], proj, rms
    path = geom.save()
    sc = lambda zz: abs(a - b * c) / (1 + c * zz) ** 2
    print(f"top edge = {top:.0f} cm; fit rms {rms:.2f} px ({rms / sc(z.mean()):.2f} cm), "
          f"edge residuals (px): {np.round(resid, 1).tolist()}")
    print(f"scale {sc(z.max()):.2f} px/cm at the top, {sc(z.min()):.2f} at the lowest edge -> {path}")

    # validation
    if ann is not None and len(ann):
        ann["click_cm"] = geom.y_to_cm(ys)
        e_read = ann.click_cm - ann.reading_cm
        print(f"vs typed readings: n={len(ann)} bias {e_read.mean():+.2f} mean abs {e_read.abs().mean():.2f} "
              f"max {e_read.abs().max():.2f} cm")
        if args.compare_gage:
            other = Path("annotations") / f"{args.camera}_{args.compare_gage}.csv"
            og = GageGeometry.load(args.camera, args.compare_gage)
            o = pd.read_csv(other)
            o = o[o.status == "ok"].copy()
            o["other_cm"] = [float(og.y_to_cm(og.to_rect(p, q)[1])) for p, q in zip(o.snow_x, o.snow_y)]
            m = ann.merge(o[["time_utc", "other_cm"]], on="time_utc")
            diff = m.click_cm - m.other_cm
            print(f"vs {args.compare_gage} in the same frames (clicks): n={len(m)} mean {diff.mean():+.2f} "
                  f"sd {diff.std():.2f} mean abs {diff.abs().mean():.2f} max {diff.abs().max():.2f} cm")
            m["diff"] = diff
            m["day"] = m.time_utc.str[:10]
            print("   by day: " + ", ".join(f"{k}: {v:+.2f} (n={n})" for k, v, n in
                                           [(k, g['diff'].mean(), len(g)) for k, g in m.groupby('day')]))
        ann[["time_utc", "reading_cm", "click_cm"]].to_csv(args.out / f"{args.camera}_{args.gage}_validation.csv", index=False)

    # QA overlay: three rectified frames with edges and the labelled snow lines
    tiles = []
    idx = np.linspace(0, len(rect) - 1, 3).astype(int)
    for i in idx:
        t = rect[i].copy()
        for r_, zz in zip(rows, z):
            cv2.line(t, (0, int(round(r_))), (w, int(round(r_))), (0, 255, 255), 1)
            cv2.putText(t, f"{zz:.0f}", (2, int(round(r_)) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    cv2.imwrite(str(args.out / f"{args.camera}_{args.gage}_overlay.png"), np.hstack(tiles))


if __name__ == "__main__":
    main()

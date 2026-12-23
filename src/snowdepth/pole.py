"""Snow line on a barber pole (black/white bands every 10 cm).

The geometry (``calibrate_pole.py``) maps rectified rows to cm. For ``gamecameraN barber_1`` the snow
(11-17 cm) always sits inside the lowest white band (20 to 10 cm) and the black band above it ends at
exactly 20 cm, so the snow line is where that white band stops being visible. Two signals along the
rows, each normalised by its level on a clean white band well above the snow (40-30 cm):

* **edge strength** - horizontal gradient at the pole's left and right boundaries. Sharp in colour
  frames, but IR noise swamps it, so it is used for colour frames only;
* **pole vs background** - ``|pole - snow beside it|``. Robust in IR, weak in colour.

Each is turned into a snow line by the best high -> low step (largest R^2) inside the search window.
The window starts 1 cm below the band boundary at 20 cm (the black -> white change there looks like a
step) and stops at the ROI bottom. Snow outside the window (deeper than about 19 cm or shallower than
about 7 cm) cannot be measured; a step on the window edge is reported as suspect.

**IR bias near the band edge.** In IR the lowest white band ends at 10 cm and the black band below it looks like dark
snow, so when the snow is within a couple of cm above that edge the two blur together and the step fit is pulled
down: on the labelled IR frames the error is -0.53 cm at 11 cm, -0.22 cm while rising, -0.02 cm above 15 cm. A
constant offset barely helps, so the detected IR depth is corrected by ``amp * exp(-(cm - 10) / len)`` with the
amplitude fitted from labels (``scripts/fit_pole_bias.py``; length fixed at 2 cm, leave-one-out error is 0.21-0.29 cm
for any length from 0.5 to 6 cm, against 0.39 cm uncorrected). Colour frames need no correction.

Choosing the signal by lighting was a judgement made on the same labels that score it: edge strength
0.12 cm vs 0.51 cm in colour, pole-vs-background 0.38 cm vs 2.09 cm in IR.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .gage import GageGeometry

COLOR_SAT = 40               # mean HSV saturation above which a frame counts as colour
SEARCH_CM = (19.0, 7.0)      # (top, bottom) of the snow line search window
REF_CM = (39.0, 31.0)        # clean white band used to normalise both signals
BG_COLS, BG_GAP = 12, 4      # background strips beside the pole: width and gap
SMOOTH = 9                   # row smoothing kernel (taps, sigma = taps / 4)
MIN_SEG = 5                  # rows on each side of a step
EDGE_PAD = 8                 # a step within this many rows of the window edge is suspect
BAND_EDGE_CM = 10.0          # white -> black band edge below the lowest white band
IR_BIAS_LEN_CM = 2.0         # default decay length of the IR bias above that edge


@dataclass
class PoleLine:
    cm: float
    evidence: float          # R^2 of the step fit, 0-1
    kind: str                # "colour" or "IR" (which signal was used)
    ref: float               # level of the used signal on the reference band (before normalising)
    at_edge: bool            # step sits on the search window edge
    raw_cm: float = float("nan")   # depth before the IR bias correction (== cm for colour frames)


def ir_bias(cm: float, amp: float, length: float = IR_BIAS_LEN_CM) -> float:
    """Bias (cm, detected - true) of an uncorrected IR detection at ``cm``; ``amp`` is its size at the band edge."""
    return amp * float(np.exp(-max(cm - BAND_EDGE_CM, 0.0) / length))


def _step_down(p: np.ndarray, lo: int, hi: int, min_seg: int = MIN_SEG) -> tuple[int | None, float]:
    """Row in [lo, hi) of the best high -> low step of ``p`` and its R^2."""
    seg = p[lo:hi + min_seg]
    n = len(seg)
    if n < 2 * min_seg + 1:
        return None, 0.0
    c1, c2 = np.cumsum(seg), np.cumsum(seg ** 2)
    tot = c2[-1] - c1[-1] ** 2 / n
    if tot <= 1e-9:
        return None, 0.0
    best, best_r2 = None, 0.0
    for k in range(min_seg, n - min_seg):
        ma, mb = c1[k - 1] / k, (c1[-1] - c1[k - 1]) / (n - k)
        if mb >= ma:
            continue
        sse = (c2[k - 1] - k * ma ** 2) + ((c2[-1] - c2[k - 1]) - (n - k) * mb ** 2)
        r2 = 1.0 - sse / tot
        if r2 > best_r2:
            best, best_r2 = lo + k, r2
    return best, float(best_r2)


def is_colour(roi_img: np.ndarray) -> bool:
    return bool(cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)[..., 1].mean() > COLOR_SAT)


def signals(geom: GageGeometry, roi_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pole-vs-background, edge strength) per rectified row, smoothed."""
    lo, hi = geom.face_band
    c0, c1 = lo + (hi - lo) // 4, hi - (hi - lo) // 4 + 1
    gray = cv2.cvtColor(geom.rectify_roi(roi_img), cv2.COLOR_BGR2GRAY).astype(np.float32)
    pole = gray[:, c0:c1].mean(1)
    bg = (gray[:, max(0, lo - BG_GAP - BG_COLS):lo - BG_GAP].mean(1) + gray[:, hi + BG_GAP:hi + BG_GAP + BG_COLS].mean(1)) / 2
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    edge = (gx[:, lo - 2:lo + 3].max(1) + gx[:, hi - 2:hi + 3].max(1)) / 2
    k = cv2.getGaussianKernel(SMOOTH, SMOOTH / 4)[:, 0]
    return np.convolve(np.abs(pole - bg), k, "same"), np.convolve(edge, k, "same")


def detect_pole(geom: GageGeometry, roi_img: np.ndarray) -> PoleLine:
    colour = is_colour(roi_img)
    s_bg, s_edge = signals(geom, roi_img)
    s = s_edge if colour else s_bg
    cy = lambda cm: int(round(float(geom.cm_to_y(cm))))
    ref = float(np.median(s[cy(REF_CM[0]):cy(REF_CM[1])]))
    top, bot = cy(SEARCH_CM[0]), min(cy(SEARCH_CM[1]), len(s) - MIN_SEG - 1)
    row, r2 = _step_down(s / max(abs(ref), 1e-3), top, bot)
    kind = "colour" if colour else "IR"
    if row is None:
        return PoleLine(float("nan"), 0.0, kind, ref, False)
    raw = float(geom.y_to_cm(row))
    cm = raw
    if not colour and geom.ir_bias_amp_cm is not None:
        cm = raw - ir_bias(raw, geom.ir_bias_amp_cm, geom.ir_bias_len_cm or IR_BIAS_LEN_CM)
    return PoleLine(cm, r2, kind, ref, bool(row <= top + EDGE_PAD or row >= bot - EDGE_PAD), raw)

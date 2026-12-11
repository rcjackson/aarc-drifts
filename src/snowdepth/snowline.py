"""Snow-line detection on a rectified gage strip.

Two complementary row-wise signals are computed on the rectified ROI:

``face_dist``
    How far the row's "face colour" (a high percentile across the gage width, so
    dark marks are ignored) is from the same frame's face colour on a stretch of
    gage that is certainly above the snow. Rises where snow replaces the face.
    Very sharp in IR (bright face vs dark snow); weak on overcast colour frames.

``edge``
    Contrast between the gage face and the dark strip just left of it (the post
    edge line in colour frames, dark background in IR). Falls to ~0 where the
    gage is buried. Works in colour, but a numeral can mimic a step in IR.

Each signal is fit with a one-step model along the gage; the fraction of
variance a step at row ``y`` explains (R^2) is a per-row evidence curve. The
snow line is the row that maximises the summed evidence, so a spurious step that
only one signal sees (e.g. a numeral) is out-voted by the other.

Both signals are brightness-based, so an illumination step on the gage face (a
shadow edge, sunset light, IR falloff) can mimic the snow line. The 2 cm squares
printed on the gage are structural, not brightness-based: they stay visible down to
the snow. ``marks_estimate`` fits how many squares are visible and gives a coarse
snow height; ``detect`` then caps the search at that height plus a margin, which
removes every spurious step above the true line. The cap is applied only where the
squares are clear enough to trust (see ``MARK_MIN_REF``).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .gage import GageGeometry

# Columns of the rectified ROI (calibrated for gamecameraN/typeM_1; see GageGeometry).
FACE_COLS = (71, 114)     # whole gage face, for the face-colour percentile
EDGE_LINE = (64, 72)      # dark post line / background just left of the face
EDGE_FACE = (73, 114)     # face used as the bright side of the edge contrast
FACE_PCT = 85
REF_CM = (85.0, 35.0)     # stretch of gage always above the snow (reference face colour)
SEARCH_TOP_CM = 45.0      # deepest snow (gage reading, cm) the search will consider
MIN_SEG = 6               # rows required on each side of the step

# Square-visibility ("marks") constraint. Columns hold only the 2 cm squares (and the 10 cm bars).
MARK_COLS = (103, 110)
MARK_HALF_CM = 0.36       # half-height of the window measured on each square
MARK_CMS = np.arange(40.0, 5.0, -2.0)   # square centres searched (even cm), top to bottom
MARK_REF_CMS = np.arange(88.0, 58.0, -2.0)  # squares always above the snow: reference contrast
MARK_MIN_REF = 30.0       # min reference contrast (gray levels) before the cap is trusted
MARK_MARGIN_CM = 2.0      # snow may be this far above the marks estimate; tuned on 36 labels (1.5-3.0 all similar)


@dataclass
class SnowLine:
    y_rect: float          # snow-line row in the rectified ROI
    cm: float              # snow depth (gage reading at the snow line)
    evidence: float        # summed R^2 of the two signals (0..2)
    evidence_face: float   # R^2 of the face-colour signal at the chosen row
    evidence_edge: float   # R^2 of the edge signal at the chosen row
    y_face: float          # row each signal alone would pick (disagreement => low trust)
    y_edge: float
    marks_cm: float = float("nan")      # snow height implied by which squares are visible
    marks_ref: float = float("nan")     # contrast of squares known to be visible (0 = no marks)
    marks_used: bool = False            # whether the marks cap was applied


def signals(geom: GageGeometry, roi_img: np.ndarray) -> dict[str, np.ndarray]:
    """Row-wise signals, oriented so both *increase* going down through the snow line."""
    rect = geom.rectify_roi(roi_img)
    lab = cv2.cvtColor(rect.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    face = np.percentile(lab[:, FACE_COLS[0]:FACE_COLS[1]], FACE_PCT, axis=1)
    face = cv2.GaussianBlur(face, (1, 0), 1.5)
    r0, r1 = int(geom.cm_to_y(REF_CM[0])), int(geom.cm_to_y(REF_CM[1]))
    face_dist = np.linalg.norm(face - np.median(face[r0:r1], axis=0), axis=1)

    L = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge = np.median(L[:, EDGE_FACE[0]:EDGE_FACE[1]], axis=1) - L[:, EDGE_LINE[0]:EDGE_LINE[1]].min(axis=1)
    edge = -cv2.GaussianBlur(edge.reshape(-1, 1), (1, 0), 1.5).ravel()   # negate: rises downward
    return {"face": face_dist, "edge": edge}


def step_r2(p: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """R^2 of a one-step (upward) fit for each candidate step row in [lo, hi); 0 elsewhere."""
    out = np.zeros(len(p))
    seg = p[lo:]
    n = len(seg)
    c1, c2 = np.cumsum(seg), np.cumsum(seg ** 2)
    tot = c2[-1] - c1[-1] ** 2 / n
    if tot <= 1e-9:
        return out
    for k in range(MIN_SEG, n - MIN_SEG):
        ya = lo + k
        if not (lo <= ya < hi):
            continue
        na, nb = k, n - k
        ma, mb = c1[k - 1] / na, (c1[-1] - c1[k - 1]) / nb
        if mb <= ma:                      # only an upward step counts
            continue
        sse = (c2[k - 1] - na * ma ** 2) + ((c2[-1] - c2[k - 1]) - nb * mb ** 2)
        out[ya] = 1.0 - sse / tot
    return out


def marks_estimate(geom: GageGeometry, roi_img: np.ndarray) -> tuple[float, float, float]:
    """Snow height (cm) implied by which 2 cm squares are visible.

    Returns ``(cm, residual, ref)``. ``ref`` is the median square contrast on the
    always-visible upper gage; it says how much the marks can be trusted.
    """
    L = cv2.cvtColor(geom.rectify_roi(roi_img), cv2.COLOR_BGR2GRAY).astype(np.float32)
    h = L.shape[0]

    def band(cm: float) -> float:
        a = int(round(float(geom.cm_to_y(cm + MARK_HALF_CM))))
        b = int(round(float(geom.cm_to_y(cm - MARK_HALF_CM)))) + 1
        a, b = min(a, b), max(a, b)
        return float(L[a:b, MARK_COLS[0]:MARK_COLS[1]].mean()) if 0 <= a < b <= h else float("nan")

    def contrast(c: float) -> float:   # brighter neighbouring gap minus the square itself
        return max(band(c - 1), band(c + 1)) - band(c)

    ref = float(np.nanmedian([contrast(c) for c in MARK_REF_CMS]))
    v = np.array([contrast(c) for c in MARK_CMS])
    ok = ~np.isnan(v)
    if ref <= 1e-3 or ok.sum() < 5:
        return float("nan"), float("nan"), max(ref, 0.0)
    f = np.clip(v / ref, -0.5, 1.0)   # let noise go below 0 so buried squares don't bias the fit deep
    zs = np.arange(MARK_CMS.min() - 1, MARK_CMS.max() + 1, 0.05)
    # Expected visible fraction of each square for snow at height z (1 above the snow, 0 below).
    e = np.clip((MARK_CMS[None, :] + MARK_HALF_CM - zs[:, None]) / (2 * MARK_HALF_CM), 0, 1)
    sse = ((f[None, ok] - e[:, ok]) ** 2).sum(1)
    i = int(np.argmin(sse))
    return float(zs[i]), float(sse[i] / ok.sum()), ref


MIN_EVIDENCE = 0.6        # below this the step is weak (all hand-labelled frames were >= 0.64)
OUTLIER_CM = 1.5          # max deviation from neighbouring frames before a frame is suspect
OUTLIER_NEIGHBOURS = 3    # frames each side used for the neighbour median


def flag_suspect(depth_cm: np.ndarray, evidence: np.ndarray) -> np.ndarray:
    """Boolean mask of frames whose detection should not be trusted.

    ``depth_cm`` / ``evidence`` must be in time order. A frame is suspect if its
    step evidence is weak, or it sits more than ``OUTLIER_CM`` from the median of
    its neighbours (snow depth changes slowly, ~1 cm/h at most in this data set).
    This cannot catch runs of consecutive wrong frames, only isolated outliers.
    """
    z = np.asarray(depth_cm, dtype=float)
    k = OUTLIER_NEIGHBOURS
    dev = np.array([z[i] - np.median(np.r_[z[max(0, i - k):i], z[i + 1:i + k + 1]]) for i in range(len(z))])
    return (np.asarray(evidence) < MIN_EVIDENCE) | (np.abs(dev) > OUTLIER_CM)


def detect(geom: GageGeometry, roi_img: np.ndarray, use_marks: bool = True) -> SnowLine:
    sig = signals(geom, roi_img)
    h = roi_img.shape[0]
    top_cm = SEARCH_TOP_CM
    marks_cm, _, marks_ref = marks_estimate(geom, roi_img)
    marks_used = bool(use_marks and marks_ref >= MARK_MIN_REF and np.isfinite(marks_cm))
    if marks_used:
        top_cm = min(top_cm, marks_cm + MARK_MARGIN_CM)   # a spurious step cannot lie above this
    lo, hi = int(geom.cm_to_y(top_cm)), h - MIN_SEG
    ev = {k: step_r2(v, lo, hi) for k, v in sig.items()}
    total = ev["face"] + ev["edge"]
    y = int(np.argmax(total))
    return SnowLine(
        y_rect=float(y), cm=float(geom.y_to_cm(y)), evidence=float(total[y]),
        evidence_face=float(ev["face"][y]), evidence_edge=float(ev["edge"][y]),
        y_face=float(np.argmax(ev["face"])), y_edge=float(np.argmax(ev["edge"])),
        marks_cm=marks_cm, marks_ref=marks_ref, marks_used=marks_used,
    )

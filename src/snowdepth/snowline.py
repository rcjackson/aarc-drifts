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


@dataclass
class SnowLine:
    y_rect: float          # snow-line row in the rectified ROI
    cm: float              # snow depth (gage reading at the snow line)
    evidence: float        # summed R^2 of the two signals (0..2)
    evidence_face: float   # R^2 of the face-colour signal at the chosen row
    evidence_edge: float   # R^2 of the edge signal at the chosen row
    y_face: float          # row each signal alone would pick (disagreement => low trust)
    y_edge: float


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


def detect(geom: GageGeometry, roi_img: np.ndarray) -> SnowLine:
    sig = signals(geom, roi_img)
    h = roi_img.shape[0]
    lo, hi = int(geom.cm_to_y(SEARCH_TOP_CM)), h - MIN_SEG
    ev = {k: step_r2(v, lo, hi) for k, v in sig.items()}
    total = ev["face"] + ev["edge"]
    y = int(np.argmax(total))
    return SnowLine(
        y_rect=float(y), cm=float(geom.y_to_cm(y)), evidence=float(total[y]),
        evidence_face=float(ev["face"][y]), evidence_edge=float(ev["edge"][y]),
        y_face=float(np.argmax(ev["face"])), y_edge=float(np.argmax(ev["edge"])),
    )

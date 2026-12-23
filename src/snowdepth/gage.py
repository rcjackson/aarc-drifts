"""Gage geometry: ROI rectification and pixel -> cm scale calibration.

A fixed camera sees a (slightly tilted) staff gage. We

1. rotate the user-drawn ROI so the gage is vertical (``estimate_rotation``),
2. locate the 10 cm bars of a USGS Type M gage along the vertical axis
   (``locate_bars``), and
3. fit a 1-D projective map between rectified row ``y`` and gage height ``z``
   (cm above the gage zero)::

       y = (a*z + b) / (1 + c*z)

   The projective form is the exact image of a vertical line under a pinhole
   camera, so it captures the ~4 % scale drift along the gage caused by
   perspective and extrapolates sensibly below the lowest visible bar.

Since the camera and gage are fixed, the geometry is calibrated once on clean
daylight frames and reused for every frame, including night/IR ones.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

CALIB_DIR = Path("calibration")


# --------------------------------------------------------------------------
# Rotation
# --------------------------------------------------------------------------
def _rotate(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _verticality(gray: np.ndarray, angle_deg: float, margin: int = 60) -> float:
    """Sharpness of the column-mean profile: maximal when gage edges are vertical."""
    r = _rotate(gray, angle_deg)
    prof = r[margin:-margin].astype(np.float32).mean(0)
    d = np.diff(cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 1.0)[0])
    return float((d ** 2).sum())


def estimate_rotation(gray_rois: list[np.ndarray], limit: float = 6.0) -> tuple[float, float]:
    """Rotation (deg, cv2 convention) that makes the gage vertical.

    Searches each frame on a coarse then fine angle grid and returns the median
    and std of the per-frame optima.
    """
    coarse = np.arange(-limit, limit + 1e-6, 0.25)
    best = []
    for g in gray_rois:
        a0 = coarse[int(np.argmax([_verticality(g, a) for a in coarse]))]
        fine = np.arange(a0 - 0.25, a0 + 0.25 + 1e-6, 0.05)
        best.append(fine[int(np.argmax([_verticality(g, a) for a in fine]))])
    return float(np.median(best)), float(np.std(best))


# --------------------------------------------------------------------------
# Bars and scale
# --------------------------------------------------------------------------
def normalise_face(rect: np.ndarray, face_band: tuple[int, int], rows: tuple[int, int]) -> np.ndarray:
    """Divide by the gage-face brightness so frames are comparable (face ~ 1)."""
    face = np.median(rect[rows[0]:rows[1], face_band[0]:face_band[1]])
    return rect / max(float(face), 1.0)


def locate_bars(norm_stack: list[np.ndarray], bar_band: tuple[int, int],
                min_bars: int = 6) -> np.ndarray:
    """Sub-pixel rows of the 10 cm bars, top to bottom, from face-normalised frames.

    ``bar_band`` must cover columns where only the long 10 cm bars (and the
    weaker 5 cm wedges) are dark: not the numerals, the round dots or the 2 cm
    squares. Bars are told apart from wedges by peak height.
    """
    avg = np.mean(norm_stack, axis=0)
    prof = 1.0 - avg[:, bar_band[0]:bar_band[1]].mean(1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), 1.0).ravel()
    pk, _ = find_peaks(prof, prominence=0.12, distance=15)
    if len(pk) == 0:
        raise RuntimeError("no marks found in bar band")
    bars = pk[prof[pk] >= 0.6 * prof[pk].max()]
    if len(bars) < min_bars:
        raise RuntimeError(f"only {len(bars)} bars found (need {min_bars}); check bar_band")
    out = []
    for p in bars:  # parabolic sub-pixel refinement
        y0, y1, y2 = prof[p - 1], prof[p], prof[p + 1]
        den = y0 - 2 * y1 + y2
        out.append(p + (0.5 * (y0 - y2) / den if den != 0 else 0.0))
    return np.array(out)


def find_bar_band(norm_stack: list[np.ndarray], spacing_px: float, width: int = 4,
                  tol: float = 0.15) -> tuple[tuple[int, int], float]:
    """Find the column strip where the 10 cm bars repeat at ``spacing_px``.

    Scores every ``width``-column window by the autocorrelation of its (high-passed)
    row profile at lags within ``tol`` of the expected bar spacing, penalising windows
    that repeat equally strongly at half that spacing (the 5 cm wedges / 2 cm squares),
    and weights by signal strength. Returns ``((x0, x1), score)``.
    """
    avg = np.mean(norm_stack, axis=0)
    H, W = avg.shape
    k = max(3, int(2 * spacing_px) | 1)
    lags = np.arange(int(spacing_px * (1 - tol)), int(np.ceil(spacing_px * (1 + tol))) + 1)
    half = np.arange(max(2, int(spacing_px * 0.5 * (1 - tol))), int(np.ceil(spacing_px * 0.5 * (1 + tol))) + 1)

    def ac(p: np.ndarray, L: np.ndarray) -> float:
        d = float((p * p).sum()) or 1.0
        return max(float((p[:-l] * p[l:]).sum()) / d for l in L if 0 < l < len(p))

    best = ((0, width), -1.0)
    for x0 in range(0, W - width + 1):
        p = 1.0 - avg[:, x0:x0 + width].mean(1)
        p = p - cv2.blur(p.reshape(-1, 1), (1, k)).ravel()
        score = (ac(p, lags) - 0.5 * max(ac(p, half), 0.0)) * float(p.std())
        if score > best[1]:
            best = ((x0, x0 + width), score)
    return best


def find_mark_cols(geom: "GageGeometry", rect_gray: list[np.ndarray], rng_cm: tuple[float, float] = (22, 64),
                   half_cm: float = 0.4) -> tuple[int, int]:
    """Columns holding the 2 cm squares: where predicted-square rows are darkest vs the rows between.

    Uses the calibrated scale to place squares at even cm, scores each column by
    (brighter neighbouring gap - square) averaged over the squares and frames, and
    returns the contiguous run around the peak that stays above half the peak.
    """
    W = rect_gray[0].shape[1]
    acc, n = np.zeros(W), 0
    cms = np.arange(rng_cm[0], rng_cm[1] + 1, 2.0)

    def rows(m: float) -> slice:
        a, b = sorted((float(geom.cm_to_y(m + half_cm)), float(geom.cm_to_y(m - half_cm))))
        return slice(int(round(a)), int(round(b)) + 1)

    for g in rect_gray:
        L = g / max(float(np.median(g)), 1.0)
        a = np.zeros(W)
        for cm in cms:
            gaps = np.maximum(L[rows(cm - 1)].mean(0), L[rows(cm + 1)].mean(0))
            a += gaps - L[rows(cm)].mean(0)
        acc += a / len(cms)
        n += 1
    c = acc / n
    pk = int(np.argmax(c))
    lo = hi = pk
    while lo > 0 and c[lo - 1] >= 0.5 * c[pk]:
        lo -= 1
    while hi < W - 1 and c[hi + 1] >= 0.5 * c[pk]:
        hi += 1
    return lo, hi + 1


def fit_projective(z: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least-squares (a, b, c) for y = (a z + b)/(1 + c z); linear in (a, b, c)."""
    A = np.column_stack([z, np.ones_like(z), -z * y])
    (a, b, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(a), float(b), float(c)


# --------------------------------------------------------------------------
# Geometry container
# --------------------------------------------------------------------------
@dataclass
class GageGeometry:
    camera: str
    gage: str
    roi: tuple[int, int, int, int]          # x, y, w, h in the full image
    rotation_deg: float                      # cv2.getRotationMatrix2D angle about ROI centre
    face_band: tuple[int, int]               # columns of plain gage face (rectified ROI)
    bar_band: tuple[int, int]                # columns where only 10 cm bars are dark
    bar_cm: list[float]                      # gage height of each detected bar
    bar_y: list[float]                       # rectified-ROI row of each bar
    proj: tuple[float, float, float]         # (a, b, c)
    rms_px: float                            # fit residual
    n_frames: int                            # frames used for calibration
    mark_cols: tuple[int, int] | None = None  # columns of the 2 cm squares; None = game-camera defaults
    mark_min_ref: float | None = None         # min square contrast (gray levels) to trust the marks; None = default
    mark_bias_cm: float | None = None         # set => low-res gage: marks estimate (minus this bias) is the detector
    ir_bias_amp_cm: float | None = None       # barber pole, IR frames: bias of the detected depth at the 10 cm band edge
    ir_bias_len_cm: float | None = None       # ... and the height over which it decays (see pole.py)

    # -- image transforms ---------------------------------------------------
    def _M(self) -> np.ndarray:
        _, _, w, h = self.roi
        return cv2.getRotationMatrix2D((w / 2, h / 2), self.rotation_deg, 1.0)

    def crop(self, img: np.ndarray) -> np.ndarray:
        x, y, w, h = self.roi
        return img[y:y + h, x:x + w]

    def rectify_roi(self, roi_img: np.ndarray) -> np.ndarray:
        """Rotate an already-cropped ROI so the gage is vertical."""
        h, w = roi_img.shape[:2]
        return cv2.warpAffine(roi_img, self._M(), (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    def rectify(self, img: np.ndarray) -> np.ndarray:
        """Crop the ROI from a full frame and rotate it so the gage is vertical."""
        return self.rectify_roi(self.crop(img))

    def to_rect(self, x: float, y: float) -> tuple[float, float]:
        """Full-image pixel -> rectified-ROI pixel."""
        rx, ry = self.roi[:2]
        u, v = self._M() @ np.array([x - rx, y - ry, 1.0])
        return float(u), float(v)

    # -- scale ---------------------------------------------------------------
    def y_to_cm(self, y_rect):
        """Rectified row -> gage height in cm (inverse of the projective map)."""
        a, b, c = self.proj
        y_rect = np.asarray(y_rect, dtype=float)
        return (y_rect - b) / (a - c * y_rect)

    def cm_to_y(self, cm):
        a, b, c = self.proj
        cm = np.asarray(cm, dtype=float)
        return (a * cm + b) / (1 + c * cm)

    # -- persistence ---------------------------------------------------------
    def path(self) -> Path:
        return CALIB_DIR / f"{self.camera}_{self.gage}.json"

    def save(self) -> Path:
        CALIB_DIR.mkdir(exist_ok=True)
        p = self.path()
        p.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return p

    @classmethod
    def load(cls, camera: str, gage: str) -> "GageGeometry":
        d = json.loads((CALIB_DIR / f"{camera}_{gage}.json").read_text())
        for k in ("roi", "face_band", "bar_band", "proj", "mark_cols"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)

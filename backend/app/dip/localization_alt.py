"""
Alternative classical DIP localization methods for defect detection.

Three approaches designed for the KolektorSDD2 dataset (~638×229 steel surface images,
defect area median ~1.7% of image, ranging from tiny scratches (23 px) to large patches).

All functions accept a uint8 BGR or grayscale ndarray and return a dict with:
  candidate_mask : uint8 binary array (0/255), same H×W as input
  overlay        : BGR overlay image for visualization
  method         : str label for logging

None of these functions modify the existing localize_defects() baseline.
"""
import cv2
import numpy as np
from .segmentation import detect_contours, draw_bounding_boxes


# ── shared helpers ────────────────────────────────────────────────────────────

def _to_gray(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.copy()


def _clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return obj.apply(gray)


def _binarize(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.uint8) * 255


def _morph_refine(mask: np.ndarray, open_k: int = 3, close_k: int = 7) -> np.ndarray:
    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)
    m = cv2.morphologyEx(m,    cv2.MORPH_CLOSE, k_close)
    return m


def _build_overlay(img: np.ndarray, candidate_mask: np.ndarray,
                   min_region_area: int = 50) -> np.ndarray:
    if len(img.shape) == 2:
        overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        overlay = img.copy()
    regions = detect_contours(candidate_mask, min_area=min_region_area)
    overlay = draw_bounding_boxes(overlay, regions, color=(0, 0, 255))
    tint = np.zeros_like(overlay)
    tint[candidate_mask > 0] = (0, 0, 180)
    overlay = cv2.addWeighted(overlay, 0.85, tint, 0.15, 0)
    return overlay


# ── Method A: local mean deviation ───────────────────────────────────────────

def localize_local_mean_deviation(
    img: np.ndarray,
    clip_limit: float = 2.0,
    local_kernel: int = 31,
    threshold_pct: float = 95.0,
    open_k: int = 3,
    close_k: int = 7,
    min_region_area: int = 50,
) -> dict:
    """
    Detect defects as pixels whose intensity deviates significantly from
    their local neighbourhood mean.

    Technical rationale: defect-free steel surfaces have slowly-varying
    intensity.  Defects (scratches, inclusions) create sharp local deviations.
    A large box-filter models the local background; the absolute difference
    highlights anomalies.

    Parameters
    ----------
    local_kernel   : size of the box filter (must be odd; ~10–15% of image width)
    threshold_pct  : percentile of the deviation image used as the threshold
                     (95 → keep top 5% most-deviant pixels)
    """
    gray = _to_gray(img)
    enhanced = _clahe(gray, clip_limit=clip_limit)

    # Local mean background model
    k = local_kernel if local_kernel % 2 == 1 else local_kernel + 1
    local_mean = cv2.boxFilter(enhanced.astype(np.float32), -1, (k, k))

    # Absolute deviation from local mean
    deviation = np.abs(enhanced.astype(np.float32) - local_mean)

    # Threshold at a high percentile (keep the most deviant pixels)
    thr = np.percentile(deviation, threshold_pct)
    raw_mask = (deviation >= thr).astype(np.uint8) * 255

    # Morphological refinement
    candidate_mask = _morph_refine(raw_mask, open_k=open_k, close_k=close_k)
    overlay = _build_overlay(img, candidate_mask, min_region_area)

    return {
        "candidate_mask": candidate_mask,
        "overlay": overlay,
        "method": "local_mean_deviation",
        "deviation_image": cv2.normalize(
            deviation, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        ),
    }


# ── Method B: Gaussian residual (high-pass) ──────────────────────────────────

def localize_gaussian_residual(
    img: np.ndarray,
    clip_limit: float = 2.0,
    sigma: float = 25.0,
    threshold_pct: float = 95.0,
    open_k: int = 3,
    close_k: int = 7,
    min_region_area: int = 50,
) -> dict:
    """
    Detect defects via a Gaussian high-pass filter.

    Technical rationale: convolving with a large Gaussian produces a smooth
    background estimate.  Subtracting it from the CLAHE-enhanced image leaves
    only high-frequency content — scratches and defect edges — while suppressing
    the rolled-metal texture and illumination gradient.

    Parameters
    ----------
    sigma          : standard deviation of the background Gaussian
                     (~10–15% of image width is a reasonable starting point)
    threshold_pct  : percentile of the residual used as threshold
    """
    gray = _to_gray(img)
    enhanced = _clahe(gray, clip_limit=clip_limit)

    # Build smooth background estimate
    k_size = int(6 * sigma) | 1  # ensure odd; covers ±3σ
    background = cv2.GaussianBlur(
        enhanced.astype(np.float32), (k_size, k_size), sigma
    )

    # High-pass residual
    residual = np.abs(enhanced.astype(np.float32) - background)

    # Normalise to [0, 1] then threshold at percentile
    thr = np.percentile(residual, threshold_pct)
    raw_mask = (residual >= thr).astype(np.uint8) * 255

    # Morphological refinement
    candidate_mask = _morph_refine(raw_mask, open_k=open_k, close_k=close_k)
    overlay = _build_overlay(img, candidate_mask, min_region_area)

    return {
        "candidate_mask": candidate_mask,
        "overlay": overlay,
        "method": "gaussian_residual",
        "residual_image": cv2.normalize(
            residual, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        ),
    }


# ── Method C: adaptive thresholding ──────────────────────────────────────────

def localize_adaptive_threshold(
    img: np.ndarray,
    clip_limit: float = 2.0,
    gauss_k: int = 5,
    block_size: int = 71,
    C: int = 5,
    open_k: int = 3,
    close_k: int = 7,
    min_region_area: int = 50,
) -> dict:
    """
    Detect defects using Gaussian adaptive thresholding.

    Technical rationale: adaptive thresholding computes a local threshold for
    each pixel based on a neighbourhood mean (or Gaussian-weighted mean), then
    marks pixels that are significantly darker than their neighbourhood.
    For industrial surfaces the defects (scratches, dark inclusions) are darker
    than the surrounding steel, so THRESH_BINARY_INV is used to highlight them.
    CLAHE normalises global illumination variation first.

    Parameters
    ----------
    block_size : size of the neighbourhood (must be odd; large → less noise, may miss small defects)
    C          : constant subtracted from the neighbourhood mean (larger → fewer detections)
    """
    gray = _to_gray(img)
    enhanced = _clahe(gray, clip_limit=clip_limit)

    # Light Gaussian smoothing to suppress single-pixel noise before adaptive threshold
    k = gauss_k if gauss_k % 2 == 1 else gauss_k + 1
    smoothed = cv2.GaussianBlur(enhanced, (k, k), 0)

    # Adaptive threshold: pixels darker than local neighbourhood → foreground
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(3, bs)
    raw_mask = cv2.adaptiveThreshold(
        smoothed, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bs, C
    )

    # Morphological refinement
    candidate_mask = _morph_refine(raw_mask, open_k=open_k, close_k=close_k)
    overlay = _build_overlay(img, candidate_mask, min_region_area)

    return {
        "candidate_mask": candidate_mask,
        "overlay": overlay,
        "method": "adaptive_threshold",
    }

"""Classical defect localization pipeline."""
import cv2
import numpy as np
from ..preprocessing.enhancement import clahe
from ..preprocessing.filters import gaussian_filter
from .edge_detection import canny
from .thresholding import otsu_threshold, adaptive_threshold
from .morphology import opening, closing
from .segmentation import detect_contours, draw_bounding_boxes, Region


def localize_defects(img: np.ndarray, min_region_area: int = 100) -> dict:
    """
    Returns candidate mask, overlay image, and detected regions.
    Uses a classical pipeline: enhance → edge/threshold → morphology → contours.
    """
    # Grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Contrast enhancement
    enhanced = clahe(gray, clip_limit=3.0)

    # Noise reduction
    blurred = gaussian_filter(enhanced, kernel_size=5)

    # Edge detection
    edges = canny(blurred, threshold1=30, threshold2=100)

    # Thresholding on enhanced image
    thresh = otsu_threshold(blurred)

    # Combine edge and threshold signals
    combined = cv2.bitwise_or(edges, thresh)

    # Morphological refinement: remove small noise first, then close gaps
    candidate_mask = opening(combined, kernel_size=3)
    candidate_mask = closing(candidate_mask, kernel_size=5)

    # Region extraction
    regions = detect_contours(candidate_mask, min_area=min_region_area)

    # Overlay on original
    if len(img.shape) == 2:
        overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        overlay = img.copy()

    overlay = draw_bounding_boxes(overlay, regions, color=(0, 0, 255))

    # Colour-tint the mask area
    mask_colored = np.zeros_like(overlay)
    mask_colored[candidate_mask > 0] = (0, 0, 180)
    overlay = cv2.addWeighted(overlay, 0.85, mask_colored, 0.15, 0)

    return {
        "candidate_mask": candidate_mask,
        "overlay": overlay,
        "regions": regions,
        "edge_image": edges,
        "threshold_image": thresh,
        "morphology_image": candidate_mask,
    }

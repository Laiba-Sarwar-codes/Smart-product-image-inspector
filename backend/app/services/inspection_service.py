"""Orchestrates the full inspection pipeline."""
import numpy as np
import cv2
from datetime import datetime

from ..preprocessing.image_loader import load_image_from_bytes, validate_image_size
from ..preprocessing.grayscale import to_grayscale
from ..preprocessing.filters import gaussian_filter
from ..preprocessing.enhancement import clahe
from ..dip.edge_detection import canny
from ..dip.thresholding import otsu_threshold
from ..dip.morphology import closing, opening
from ..dip.localization import localize_defects
from ..dip.localization_alt import localize_gaussian_residual as _localize_improved
from ..dip.segmentation import detect_contours, draw_bounding_boxes
from ..features.hog_extractor import extract_hog_features
from ..models.predictor import predict
from ..utils.image_utils import encode_to_base64

# Gaussian residual, params frozen after stratified split validation (seed=42, val=25%)
# sigma=45, threshold_pct=95 selected by stratified val F1; original localize_defects preserved
def _run_localization(img):
    return _localize_improved(img, sigma=45.0, threshold_pct=95.0)


def run_inspection(image_bytes: bytes, filename: str, model: str = "both") -> dict:
    img = load_image_from_bytes(image_bytes)
    validate_image_size(img)

    # Preprocessing stages
    gray = to_grayscale(img)
    filtered = gaussian_filter(gray, kernel_size=5)
    enhanced = clahe(filtered, clip_limit=2.0)
    edges = canny(enhanced, threshold1=50, threshold2=150)
    thresh = otsu_threshold(enhanced)
    morph = closing(opening(thresh, kernel_size=3), kernel_size=5)

    # Feature extraction & classification
    features = extract_hog_features(img)
    prediction = predict(features, model=model)

    # Localization only when defective
    bounding_boxes = []
    num_regions = 0
    overlay = img.copy()
    candidate_mask = np.zeros_like(gray)

    if prediction["final_classification"] == "defective":
        loc = _run_localization(img)
        candidate_mask = loc["candidate_mask"]
        # gaussian_residual returns candidate_mask and overlay but not regions —
        # extract bounding boxes by running contour detection on the mask
        regions = detect_contours(candidate_mask, min_area=50)
        overlay = draw_bounding_boxes(loc["overlay"], regions, color=(0, 0, 255))
        bounding_boxes = [
            {"x": r.x, "y": r.y, "width": r.width, "height": r.height, "area": r.area}
            for r in regions
        ]
        num_regions = len(bounding_boxes)

    return {
        "filename": filename,
        "timestamp": datetime.utcnow().isoformat(),
        **prediction,
        "bounding_boxes": bounding_boxes,
        "num_regions": num_regions,
        "original_image": encode_to_base64(img),
        "grayscale_image": encode_to_base64(gray),
        "enhanced_image": encode_to_base64(enhanced),
        "edge_image": encode_to_base64(edges),
        "threshold_image": encode_to_base64(thresh),
        "morphology_image": encode_to_base64(morph),
        "overlay_image": encode_to_base64(overlay),
        "candidate_mask": encode_to_base64(candidate_mask),
    }

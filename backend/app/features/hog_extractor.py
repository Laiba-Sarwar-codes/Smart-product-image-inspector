"""HOG feature extraction with consistent configuration."""
import numpy as np
import cv2
from skimage.feature import hog

# Fixed configuration — must be identical at training and inference time
HOG_CONFIG = {
    "image_size": (128, 128),
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def extract_hog_features(img: np.ndarray) -> np.ndarray:
    """Extract HOG features from a BGR or grayscale image."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    resized = cv2.resize(gray, HOG_CONFIG["image_size"], interpolation=cv2.INTER_AREA)

    features = hog(
        resized,
        orientations=HOG_CONFIG["orientations"],
        pixels_per_cell=HOG_CONFIG["pixels_per_cell"],
        cells_per_block=HOG_CONFIG["cells_per_block"],
        block_norm=HOG_CONFIG["block_norm"],
        feature_vector=True,
    )
    return features.astype(np.float32)


def expected_feature_length() -> int:
    h, w = HOG_CONFIG["image_size"]
    pc = HOG_CONFIG["pixels_per_cell"][0]
    cb = HOG_CONFIG["cells_per_block"][0]
    cells_x = w // pc
    cells_y = h // pc
    blocks_x = cells_x - cb + 1
    blocks_y = cells_y - cb + 1
    return blocks_x * blocks_y * cb * cb * HOG_CONFIG["orientations"]

import cv2
import numpy as np


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    gray = _ensure_gray(img)
    return cv2.equalizeHist(gray)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    gray = _ensure_gray(img)
    obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return obj.apply(gray)


def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

import cv2
import numpy as np


def binary_threshold(img: np.ndarray, threshold: int = 127) -> np.ndarray:
    gray = _gray(img)
    _, result = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return result


def inverse_binary_threshold(img: np.ndarray, threshold: int = 127) -> np.ndarray:
    gray = _gray(img)
    _, result = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    return result


def otsu_threshold(img: np.ndarray) -> np.ndarray:
    gray = _gray(img)
    _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result


def adaptive_threshold(img: np.ndarray, block_size: int = 11, c: int = 2) -> np.ndarray:
    gray = _gray(img)
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(3, bs)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c)


def _gray(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

import cv2
import numpy as np


def sobel(img: np.ndarray) -> np.ndarray:
    gray = _gray(img)
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx**2 + sy**2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def prewitt(img: np.ndarray) -> np.ndarray:
    gray = _gray(img).astype(np.float32)
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    px = cv2.filter2D(gray, -1, kx)
    py = cv2.filter2D(gray, -1, ky)
    mag = np.sqrt(px**2 + py**2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def laplacian(img: np.ndarray) -> np.ndarray:
    gray = _gray(img)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny(img: np.ndarray, threshold1: float = 50, threshold2: float = 150) -> np.ndarray:
    gray = _gray(img)
    return cv2.Canny(gray, threshold1, threshold2)


def _gray(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

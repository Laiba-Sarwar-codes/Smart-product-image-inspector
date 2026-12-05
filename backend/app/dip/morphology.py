import cv2
import numpy as np


def erosion(img: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    k = _kernel(kernel_size)
    return cv2.erode(img, k, iterations=iterations)


def dilation(img: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    k = _kernel(kernel_size)
    return cv2.dilate(img, k, iterations=iterations)


def opening(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    k = _kernel(kernel_size)
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, k)


def closing(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    k = _kernel(kernel_size)
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)


def _kernel(size: int) -> np.ndarray:
    s = max(1, int(size))
    return cv2.getStructuringElement(cv2.MORPH_RECT, (s, s))

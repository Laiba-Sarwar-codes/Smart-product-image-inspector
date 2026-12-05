import cv2
import numpy as np


def mean_filter(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    k = _odd(kernel_size)
    return cv2.blur(img, (k, k))


def gaussian_filter(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    k = _odd(kernel_size)
    return cv2.GaussianBlur(img, (k, k), 0)


def median_filter(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    k = _odd(kernel_size)
    return cv2.medianBlur(img, k)


def _odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1

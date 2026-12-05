"""Image loading and validation utilities."""
import cv2
import numpy as np
from PIL import Image
import io


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode image bytes to BGR numpy array. Raises ValueError for invalid images."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Ensure it is a valid JPG or PNG.")
    return img


def load_image_from_path(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image from {path}")
    return img


def validate_image_size(img: np.ndarray, min_dim: int = 32, max_dim: int = 4096) -> None:
    h, w = img.shape[:2]
    if h < min_dim or w < min_dim:
        raise ValueError(f"Image too small: {w}x{h}. Minimum is {min_dim}px.")
    if h > max_dim or w > max_dim:
        raise ValueError(f"Image too large: {w}x{h}. Maximum is {max_dim}px.")


def resize_image(img: np.ndarray, target: tuple[int, int] = (256, 256)) -> np.ndarray:
    return cv2.resize(img, target, interpolation=cv2.INTER_AREA)

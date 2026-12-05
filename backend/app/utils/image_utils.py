"""Image encoding utilities."""
import base64
import cv2
import numpy as np


def encode_to_base64(img: np.ndarray) -> str:
    """Encode a numpy image (gray or BGR) to base64 PNG string."""
    success, buf = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError("Failed to encode image to PNG")
    return base64.b64encode(buf).decode("utf-8")


def gray_to_base64(img: np.ndarray) -> str:
    if len(img.shape) == 2:
        return encode_to_base64(img)
    return encode_to_base64(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

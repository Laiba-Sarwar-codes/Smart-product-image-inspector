"""Basic DIP pipeline tests."""
import numpy as np
import pytest
import cv2


def _gray_img(h=64, w=64):
    return np.random.randint(0, 256, (h, w), dtype=np.uint8)


def _bgr_img(h=64, w=64):
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


def test_grayscale_from_bgr():
    from backend.app.preprocessing.grayscale import to_grayscale
    img = _bgr_img()
    gray = to_grayscale(img)
    assert gray.ndim == 2


def test_grayscale_passthrough():
    from backend.app.preprocessing.grayscale import to_grayscale
    img = _gray_img()
    gray = to_grayscale(img)
    assert gray.shape == img.shape


def test_gaussian_filter():
    from backend.app.preprocessing.filters import gaussian_filter
    img = _gray_img()
    out = gaussian_filter(img, kernel_size=5)
    assert out.shape == img.shape


def test_median_filter():
    from backend.app.preprocessing.filters import median_filter
    img = _gray_img()
    out = median_filter(img, kernel_size=5)
    assert out.shape == img.shape


def test_mean_filter():
    from backend.app.preprocessing.filters import mean_filter
    img = _gray_img()
    out = mean_filter(img, kernel_size=5)
    assert out.shape == img.shape


def test_clahe():
    from backend.app.preprocessing.enhancement import clahe
    img = _gray_img()
    out = clahe(img)
    assert out.shape == img.shape


def test_sobel():
    from backend.app.dip.edge_detection import sobel
    img = _gray_img()
    out = sobel(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_canny():
    from backend.app.dip.edge_detection import canny
    img = _gray_img()
    out = canny(img)
    assert out.shape == img.shape


def test_binary_threshold():
    from backend.app.dip.thresholding import binary_threshold
    img = _gray_img()
    out = binary_threshold(img, 127)
    unique = np.unique(out)
    assert set(unique).issubset({0, 255})


def test_otsu_threshold():
    from backend.app.dip.thresholding import otsu_threshold
    img = _gray_img()
    out = otsu_threshold(img)
    unique = np.unique(out)
    assert set(unique).issubset({0, 255})


def test_morphology():
    from backend.app.dip.morphology import erosion, dilation, opening, closing
    img = _gray_img()
    for fn in (erosion, dilation, opening, closing):
        out = fn(img)
        assert out.shape == img.shape


def test_contours():
    from backend.app.dip.segmentation import detect_contours
    # Synthetic binary image with a white rectangle
    img = np.zeros((64, 64), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (30, 30), 255, -1)
    regions = detect_contours(img, min_area=10)
    assert len(regions) >= 1
    r = regions[0]
    assert r.area > 0


def test_hog_feature_length():
    from backend.app.features.hog_extractor import extract_hog_features, expected_feature_length
    img = _bgr_img(128, 128)
    feat = extract_hog_features(img)
    assert feat.ndim == 1
    assert len(feat) == expected_feature_length()


def test_bounding_box_generation():
    from backend.app.dip.localization import localize_defects
    img = _bgr_img(128, 128)
    result = localize_defects(img)
    assert "bounding_boxes" not in result  # returns regions, not dicts
    assert "regions" in result
    assert "overlay" in result
    assert "candidate_mask" in result


def test_invalid_image_bytes():
    from backend.app.preprocessing.image_loader import load_image_from_bytes
    with pytest.raises(ValueError):
        load_image_from_bytes(b"not an image")


def test_image_utils_encode():
    from backend.app.utils.image_utils import encode_to_base64
    import base64
    img = _gray_img()
    b64 = encode_to_base64(img)
    decoded = base64.b64decode(b64)
    assert len(decoded) > 0

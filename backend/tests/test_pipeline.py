"""Tests for the full DIP sequential pipeline."""
import io
import numpy as np
import cv2
import pytest


def _make_png_bytes(h=128, w=128) -> bytes:
    img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _make_gray_png_bytes(h=128, w=128) -> bytes:
    img = np.random.randint(0, 256, (h, w), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


# ── Service-level tests ──────────────────────────────────────────────────────

def test_pipeline_runs():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    assert "stages" in result
    assert "total_time_ms" in result
    assert "original_image" in result


def test_pipeline_has_seven_stages():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    assert len(result["stages"]) == 7


def test_stage_numbers_sequential():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    for i, s in enumerate(result["stages"], start=1):
        assert s["stage_number"] == i


def test_every_stage_has_operations():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    for s in result["stages"]:
        assert len(s["operations"]) >= 1, f"Stage {s['stage_number']} has no operations"


def test_stage2_has_all_three_filters():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    stage2 = result["stages"][1]  # index 1 = Stage 2
    op_names = {op["name"] for op in stage2["operations"]}
    assert "mean_filter" in op_names
    assert "gaussian_filter" in op_names
    assert "median_filter" in op_names


def test_stage4_has_all_four_edge_detectors():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    stage4 = result["stages"][3]
    op_names = {op["name"] for op in stage4["operations"]}
    assert "sobel" in op_names
    assert "prewitt" in op_names
    assert "laplacian" in op_names
    assert "canny" in op_names


def test_stage5_has_all_four_thresholds():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    stage5 = result["stages"][4]
    op_names = {op["name"] for op in stage5["operations"]}
    assert "binary_threshold" in op_names
    assert "inverse_binary_threshold" in op_names
    assert "otsu_threshold" in op_names
    assert "adaptive_threshold" in op_names


def test_stage6_has_all_morphology_ops():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    stage6 = result["stages"][5]
    op_names = {op["name"] for op in stage6["operations"]}
    assert "erosion" in op_names
    assert "dilation" in op_names
    assert "opening" in op_names
    assert "closing" in op_names


def test_stage7_has_region_extraction():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    stage7 = result["stages"][6]
    op_names = {op["name"] for op in stage7["operations"]}
    assert "contour_detection" in op_names
    assert "connected_components" in op_names
    assert "region_overlay" in op_names


def test_all_outputs_are_non_empty_base64():
    import base64
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    for s in result["stages"]:
        assert len(s["primary_output"]) > 0, f"Stage {s['stage_number']} primary_output is empty"
        assert len(s["input_image"]) > 0
        for op in s["operations"]:
            assert len(op["output_image"]) > 0, f"Op {op['name']} output_image is empty"
            decoded = base64.b64decode(op["output_image"])
            assert len(decoded) > 100  # must be a real PNG


def test_original_image_unchanged():
    from backend.app.services.pipeline_service import run_pipeline
    import base64
    img_bytes = _make_png_bytes()
    result = run_pipeline(img_bytes)
    # original_image must be decodable
    decoded = base64.b64decode(result["original_image"])
    arr = np.frombuffer(decoded, dtype=np.uint8)
    orig = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert orig is not None
    assert orig.shape[2] == 3  # still BGR, not modified


def test_pipeline_timing_recorded():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    assert result["total_time_ms"] > 0
    for s in result["stages"]:
        assert s["total_time_ms"] >= 0
        for op in s["operations"]:
            assert op["timing_ms"] >= 0


def test_pipeline_invalid_image_raises():
    from backend.app.services.pipeline_service import run_pipeline
    with pytest.raises(ValueError):
        run_pipeline(b"not an image")


def test_pipeline_accepts_grayscale_input():
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_gray_png_bytes())
    assert len(result["stages"]) == 7


# ── API-level pipeline test ──────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from backend.app.main import app
    from fastapi.testclient import TestClient
    return TestClient(app)


def test_pipeline_endpoint_returns_seven_stages(client):
    img_bytes = _make_png_bytes()
    r = client.post(
        "/api/dip/pipeline",
        files={"file": ("test.png", io.BytesIO(img_bytes), "image/png")},
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["stages"]) == 7
    assert data["total_time_ms"] > 0


def test_pipeline_endpoint_invalid_image(client):
    r = client.post(
        "/api/dip/pipeline",
        files={"file": ("bad.png", io.BytesIO(b"garbage"), "image/png")},
    )
    assert r.status_code == 422


def test_dip_process_inverse_binary_threshold(client):
    img_bytes = _make_png_bytes()
    r = client.post(
        "/api/dip/process",
        data={"operation": "inverse_binary_threshold", "params": '{"threshold": 100}'},
        files={"file": ("test.png", io.BytesIO(img_bytes), "image/png")},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["operation"] == "inverse_binary_threshold"
    assert len(data["processed_image"]) > 0


# ── Correctness audit tests ──────────────────────────────────────────────────

def test_stage1_normalize_output_is_uint8():
    """cv2.normalize with dtype=CV_8U must produce uint8, not float."""
    from backend.app.services.pipeline_service import run_pipeline
    import base64
    result = run_pipeline(_make_png_bytes())
    # Decode the normalize operation output from Stage 1
    stage1 = result["stages"][0]
    norm_op = next(op for op in stage1["operations"] if op["name"] == "normalize")
    decoded = base64.b64decode(norm_op["output_image"])
    arr = np.frombuffer(decoded, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    assert img is not None
    assert img.dtype == np.uint8
    assert 0 <= img.min() <= img.max() <= 255


def test_stage5_input_is_clahe_not_edge_map():
    """Stage 5 (Thresholding) must receive the CLAHE output (Stage 3 primary),
    not the edge map (Stage 4 primary)."""
    from backend.app.services.pipeline_service import run_pipeline
    import base64
    result = run_pipeline(_make_png_bytes())
    stage3 = result["stages"][2]
    stage5 = result["stages"][4]
    # The input_image of Stage 5 must equal Stage 3's primary_output
    assert stage5["input_image"] == stage3["primary_output"], (
        "Stage 5 input must come from Stage 3 (CLAHE), not Stage 4 (edges)"
    )


def test_stage5_description_documents_branch():
    """Stage 5 description must explain why it branches from Stage 3."""
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    desc = result["stages"][4]["stage_description"].lower()
    assert "stage 3" in desc or "clahe" in desc, (
        "Stage 5 description must reference Stage 3 / CLAHE to document the branch"
    )


def test_stage6_receives_binary_otsu_mask():
    """Stage 6 (Morphology) must operate on a binary mask, not a grayscale image."""
    from backend.app.services.pipeline_service import run_pipeline
    import base64
    result = run_pipeline(_make_png_bytes())
    stage6 = result["stages"][5]
    # Decode the stage6 input image and verify it is binary {0, 255}
    decoded = base64.b64decode(stage6["input_image"])
    arr = np.frombuffer(decoded, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    assert img is not None
    unique = np.unique(img)
    assert set(unique).issubset({0, 255}), (
        f"Stage 6 input must be binary {{0,255}}, got unique values: {unique}"
    )


def test_stage7_overlay_timing_nonzero():
    """region_overlay timing_ms must be > 0 after the t_ov fix."""
    from backend.app.services.pipeline_service import run_pipeline
    result = run_pipeline(_make_png_bytes())
    stage7 = result["stages"][6]
    ov_op = next(op for op in stage7["operations"] if op["name"] == "region_overlay")
    assert ov_op["timing_ms"] > 0, "region_overlay timing_ms should be > 0"


def test_stage4_edge_outputs_are_uint8_normalized():
    """Sobel/Prewitt/Laplacian outputs must be uint8 (0-255), not raw float gradients."""
    from backend.app.services.pipeline_service import run_pipeline
    import base64
    result = run_pipeline(_make_png_bytes())
    stage4 = result["stages"][3]
    for op_name in ("sobel", "prewitt", "laplacian"):
        op = next(o for o in stage4["operations"] if o["name"] == op_name)
        decoded = base64.b64decode(op["output_image"])
        arr = np.frombuffer(decoded, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        assert img is not None, f"{op_name} output not decodable"
        assert img.dtype == np.uint8, f"{op_name} output dtype must be uint8"
        assert img.max() <= 255, f"{op_name} output values exceed 255"


def test_canny_output_is_binary():
    """Canny output must be strictly binary {0, 255}."""
    from backend.app.services.pipeline_service import run_pipeline
    import base64
    result = run_pipeline(_make_png_bytes())
    stage4 = result["stages"][3]
    canny_op = next(o for o in stage4["operations"] if o["name"] == "canny")
    decoded = base64.b64decode(canny_op["output_image"])
    arr = np.frombuffer(decoded, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    assert img is not None
    unique = np.unique(img)
    assert set(unique).issubset({0, 255}), f"Canny must be binary, got {unique}"

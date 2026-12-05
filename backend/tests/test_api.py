"""API endpoint tests (no trained models required for health check)."""
import io
import numpy as np
import cv2
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from backend.app.main import app
    return TestClient(app)


def _make_png_bytes(h=64, w=64) -> bytes:
    img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "svm_ready" in data
    assert "rf_ready" in data


def test_dip_grayscale(client):
    img_bytes = _make_png_bytes()
    r = client.post(
        "/api/dip/process",
        data={"operation": "grayscale"},
        files={"file": ("test.png", io.BytesIO(img_bytes), "image/png")},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["operation"] == "grayscale"
    assert len(data["processed_image"]) > 0


def test_dip_invalid_operation(client):
    img_bytes = _make_png_bytes()
    r = client.post(
        "/api/dip/process",
        data={"operation": "nonexistent_op"},
        files={"file": ("test.png", io.BytesIO(img_bytes), "image/png")},
    )
    assert r.status_code == 400


def test_history_empty(client):
    r = client.get("/api/history")
    assert r.status_code == 200
    assert isinstance(r.json(), list)

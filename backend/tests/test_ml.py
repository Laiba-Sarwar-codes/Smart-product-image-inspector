"""
Tests for ML classification pipeline:
- HOG feature extraction consistency
- Feature vector length
- Label loading from SDD2
- Validation/test separation
- Model serialization and loading
- Predictor output format
- Missing model behavior
- Metric calculations
- API integration

Tests that require trained models are skipped when models are absent.
"""
import numpy as np
import cv2
import pytest
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent.parent / "saved_models"
MODELS_AVAILABLE = (MODELS_DIR / "svm_pipeline.joblib").exists() and \
                   (MODELS_DIR / "random_forest_pipeline.joblib").exists()

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd2"
DATASET_AVAILABLE = (DATA_DIR / "train").exists() and any((DATA_DIR / "train").iterdir())


def _make_bgr(h=256, w=256):
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


def _make_gray(h=256, w=256):
    return np.random.randint(0, 256, (h, w), dtype=np.uint8)


# ── HOG feature extraction ────────────────────────────────────────────────────

class TestHOGExtraction:
    def test_feature_vector_is_1d(self):
        from backend.app.features.hog_extractor import extract_hog_features
        feat = extract_hog_features(_make_bgr())
        assert feat.ndim == 1

    def test_feature_vector_dtype_float32(self):
        from backend.app.features.hog_extractor import extract_hog_features
        feat = extract_hog_features(_make_bgr())
        assert feat.dtype == np.float32

    def test_feature_length_matches_config(self):
        from backend.app.features.hog_extractor import extract_hog_features, expected_feature_length
        feat = extract_hog_features(_make_bgr())
        assert len(feat) == expected_feature_length()

    def test_expected_feature_length_value(self):
        from backend.app.features.hog_extractor import expected_feature_length
        # 128x128, 8x8 cells, 2x2 blocks, 9 orientations
        # cells: 16x16, blocks: 15x15, features: 15*15*2*2*9 = 8100
        assert expected_feature_length() == 8100

    def test_grayscale_input_same_length(self):
        from backend.app.features.hog_extractor import extract_hog_features, expected_feature_length
        feat = extract_hog_features(_make_gray())
        assert len(feat) == expected_feature_length()

    def test_different_input_sizes_same_length(self):
        from backend.app.features.hog_extractor import extract_hog_features
        small = extract_hog_features(_make_bgr(64, 64))
        large = extract_hog_features(_make_bgr(512, 512))
        assert len(small) == len(large)

    def test_deterministic_on_same_input(self):
        from backend.app.features.hog_extractor import extract_hog_features
        img = _make_bgr()
        f1 = extract_hog_features(img)
        f2 = extract_hog_features(img)
        np.testing.assert_array_equal(f1, f2)

    def test_different_images_different_features(self):
        """Two random images should almost certainly produce different HOG vectors."""
        from backend.app.features.hog_extractor import extract_hog_features
        np.random.seed(0)
        f1 = extract_hog_features(_make_bgr())
        np.random.seed(999)
        f2 = extract_hog_features(_make_bgr())
        assert not np.allclose(f1, f2)

    def test_hog_values_are_finite(self):
        from backend.app.features.hog_extractor import extract_hog_features
        feat = extract_hog_features(_make_bgr())
        assert np.all(np.isfinite(feat))

    def test_hog_values_non_negative(self):
        """L2-Hys normalized HOG features are always non-negative."""
        from backend.app.features.hog_extractor import extract_hog_features
        feat = extract_hog_features(_make_bgr())
        assert np.all(feat >= 0.0)


# ── Predictor with missing models ─────────────────────────────────────────────

class TestPredictorMissingModels:
    def test_predict_raises_when_svm_not_loaded(self, monkeypatch):
        """predict() must raise RuntimeError when SVM is not loaded."""
        import backend.app.models.predictor as pred_module
        monkeypatch.setattr(pred_module, "_svm", None)
        monkeypatch.setattr(pred_module, "_rf", None)
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        with pytest.raises(RuntimeError, match="SVM model is not loaded"):
            pred_module.predict(feat, model="svm")

    def test_predict_raises_when_rf_not_loaded(self, monkeypatch):
        import backend.app.models.predictor as pred_module
        monkeypatch.setattr(pred_module, "_svm", None)
        monkeypatch.setattr(pred_module, "_rf", None)
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        with pytest.raises(RuntimeError, match="Random Forest model is not loaded"):
            pred_module.predict(feat, model="rf")

    def test_models_status_false_when_not_loaded(self, monkeypatch):
        import backend.app.models.predictor as pred_module
        monkeypatch.setattr(pred_module, "_svm", None)
        monkeypatch.setattr(pred_module, "_rf", None)
        status = pred_module.models_status()
        assert status["svm_ready"] is False
        assert status["rf_ready"] is False


# ── Predictor output format (requires trained models) ─────────────────────────

@pytest.mark.skipif(not MODELS_AVAILABLE, reason="Models not trained yet")
class TestPredictorWithModels:
    @pytest.fixture(autouse=True, scope="class")
    def load(self):
        from backend.app.models.predictor import load_models
        load_models()

    def test_predict_returns_expected_keys(self):
        from backend.app.models.predictor import predict
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        result = predict(feat, model="both")
        assert "svm_prediction" in result
        assert "rf_prediction" in result
        assert "svm_score" in result
        assert "rf_score" in result
        assert "final_classification" in result
        assert "models_agree" in result

    def test_predict_svm_only(self):
        from backend.app.models.predictor import predict
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        result = predict(feat, model="svm")
        assert result["svm_prediction"] in ("normal", "defective")
        assert result["rf_prediction"] == "n/a"

    def test_predict_rf_only(self):
        from backend.app.models.predictor import predict
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        result = predict(feat, model="rf")
        assert result["rf_prediction"] in ("normal", "defective")
        assert result["svm_prediction"] == "n/a"

    def test_svm_score_is_float(self):
        from backend.app.models.predictor import predict
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        result = predict(feat, model="svm")
        assert isinstance(result["svm_score"], float)

    def test_rf_score_between_0_and_1(self):
        """RF score is a probability — must be in [0, 1]."""
        from backend.app.models.predictor import predict
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        result = predict(feat, model="rf")
        assert 0.0 <= result["rf_score"] <= 1.0

    def test_final_classification_is_valid_label(self):
        from backend.app.models.predictor import predict
        from backend.app.features.hog_extractor import expected_feature_length
        feat = np.zeros(expected_feature_length(), dtype=np.float32)
        result = predict(feat, model="both")
        assert result["final_classification"] in ("normal", "defective")

    def test_model_serialization_roundtrip(self, tmp_path):
        """joblib dump/load must preserve prediction output."""
        import joblib
        from backend.app.models.predictor import _svm
        from backend.app.features.hog_extractor import expected_feature_length
        path = tmp_path / "svm_test.joblib"
        joblib.dump(_svm, path)
        loaded = joblib.load(path)
        feat = np.zeros((1, expected_feature_length()), dtype=np.float32)
        pred_orig = _svm.predict(feat)
        pred_loaded = loaded.predict(feat)
        np.testing.assert_array_equal(pred_orig, pred_loaded)


# ── Validation/test separation ────────────────────────────────────────────────

@pytest.mark.skipif(not DATASET_AVAILABLE, reason="Dataset not available")
class TestSplitSeparation:
    def test_no_test_ids_in_train_features(self):
        """Feature extraction on train and test must use disjoint part IDs."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split, check_leakage
        samples = load_dataset_sdd2()
        check_leakage(samples)
        train = get_split(samples, "train")
        test = get_split(samples, "test")
        train_ids = {s.part_id for s in train}
        test_ids = {s.part_id for s in test}
        assert train_ids.isdisjoint(test_ids)

    def test_val_subset_from_train_only(self):
        """Validation indices must only index into the train split."""
        from sklearn.model_selection import StratifiedShuffleSplit
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = load_dataset_sdd2()
        train_samples = get_split(samples, "train")
        X_dummy = np.zeros((len(train_samples), 2))
        y = np.array([s.label for s in train_samples])
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        tr_idx, val_idx = next(sss.split(X_dummy, y))
        # All indices must be within [0, len(train_samples))
        assert max(tr_idx) < len(train_samples)
        assert max(val_idx) < len(train_samples)
        # No overlap
        assert set(tr_idx).isdisjoint(set(val_idx))

    def test_val_is_stratified(self):
        """Val set defective rate should be close to train defective rate."""
        from sklearn.model_selection import StratifiedShuffleSplit
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = load_dataset_sdd2()
        train_samples = get_split(samples, "train")
        y = np.array([s.label for s in train_samples])
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        tr_idx, val_idx = next(sss.split(np.zeros((len(y), 1)), y))
        train_rate = y[tr_idx].mean()
        val_rate = y[val_idx].mean()
        # Rates should be within 2 percentage points
        assert abs(train_rate - val_rate) < 0.02


# ── Metrics file integrity (requires trained models) ─────────────────────────

@pytest.mark.skipif(not MODELS_AVAILABLE, reason="Models not trained yet")
class TestMetricsFile:
    @pytest.fixture(autouse=True, scope="class")
    def metrics(self):
        import json
        path = Path(__file__).parent.parent.parent / "results" / "metrics" / "evaluation_results.json"
        assert path.exists(), "evaluation_results.json not found"
        with open(path) as f:
            return json.load(f)

    def test_has_svm_and_rf(self, metrics):
        assert "svm" in metrics
        assert "random_forest" in metrics

    def test_svm_metrics_range(self, metrics):
        m = metrics["svm"]
        for key in ("accuracy", "precision", "recall", "f1_score"):
            assert 0.0 <= m[key] <= 1.0, f"svm.{key} out of range: {m[key]}"

    def test_rf_metrics_range(self, metrics):
        m = metrics["random_forest"]
        for key in ("accuracy", "precision", "recall", "f1_score"):
            assert 0.0 <= m[key] <= 1.0

    def test_confusion_matrix_shape(self, metrics):
        for key in ("svm", "random_forest"):
            cm = metrics[key]["confusion_matrix"]
            assert len(cm) == 2 and len(cm[0]) == 2

    def test_confusion_matrix_sums_to_test_count(self, metrics):
        for key in ("svm", "random_forest"):
            cm = metrics[key]["confusion_matrix"]
            total = cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1]
            assert 900 <= total <= 1100, f"{key} CM sum unexpected: {total}"

    def test_roc_auc_in_range(self, metrics):
        for key in ("svm", "random_forest"):
            auc = metrics[key].get("roc_auc")
            if auc is not None:
                assert 0.0 <= auc <= 1.0

    def test_dataset_info_present(self, metrics):
        assert "dataset_info" in metrics
        di = metrics["dataset_info"]
        assert di["train_total"] > 0
        assert di["test_total"] > 0

    def test_label_map_in_metadata(self):
        import json
        path = Path(__file__).parent.parent.parent / "saved_models" / "model_metadata.json"
        assert path.exists()
        with open(path) as f:
            meta = json.load(f)
        assert meta["label_map"]["0"] == "normal"
        assert meta["label_map"]["1"] == "defective"
        assert meta["positive_class"] == 1


# ── API endpoint integration ──────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from backend.app.main import app
    from fastapi.testclient import TestClient
    return TestClient(app)


def test_metrics_endpoint_503_when_no_metrics(tmp_path, monkeypatch):
    """Metrics endpoint returns 503 when evaluation_results.json is absent."""
    import backend.app.api.metrics as metrics_mod
    monkeypatch.setattr(metrics_mod, "METRICS_PATH",
                        tmp_path / "nonexistent.json")
    from backend.app.main import app
    from fastapi.testclient import TestClient
    client = TestClient(app)
    r = client.get("/api/metrics")
    assert r.status_code == 503


@pytest.mark.skipif(not MODELS_AVAILABLE, reason="Models not trained yet")
def test_metrics_endpoint_200(client):
    r = client.get("/api/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "svm" in data
    assert "random_forest" in data


@pytest.mark.skipif(not MODELS_AVAILABLE, reason="Models not trained yet")
def test_inspect_endpoint_with_model_loaded(client):
    """POST /inspect must return a valid classification when models are loaded."""
    import io
    img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    r = client.post(
        "/api/inspect",
        data={"model": "svm"},
        files={"file": ("test.png", io.BytesIO(buf.tobytes()), "image/png")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["final_classification"] in ("normal", "defective")
    assert body["svm_prediction"] in ("normal", "defective")

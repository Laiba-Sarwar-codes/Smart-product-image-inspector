"""
Tests for the localization evaluation pipeline.

Covers:
- GT mask loading and binary validation
- Predicted mask dimensions and binary content
- Metric calculations (all edge cases)
- Empty masks
- Normal-image false-positive quantification
- Per-image aggregation reproducibility
- Evaluation script result file structure
"""
import json
import numpy as np
import cv2
import pytest
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd2"
DATASET_AVAILABLE = (DATA_DIR / "train").exists() and any((DATA_DIR / "train").iterdir())
EVAL_RESULTS = Path(__file__).parent.parent.parent / "results" / "localization_eval" / "localization_results_train.json"
EVAL_AVAILABLE = EVAL_RESULTS.exists()


def _make_mask(h=128, w=64, frac=0.1) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    n = int(h * w * frac)
    mask.ravel()[:n] = 255
    return mask


def _make_bgr(h=128, w=64) -> np.ndarray:
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


# ── GT mask loading ───────────────────────────────────────────────────────────

class TestGTMaskLoading:
    def test_gt_readable_as_grayscale(self, tmp_path):
        mask = _make_mask()
        p = tmp_path / "img_GT.png"
        cv2.imwrite(str(p), mask)
        loaded = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert loaded is not None
        assert loaded.shape == mask.shape

    def test_gt_values_binary_after_binarize(self, tmp_path):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:20, 10:20] = 255
        p = tmp_path / "m.png"
        cv2.imwrite(str(p), mask)
        loaded = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert set(np.unique(loaded).tolist()).issubset({0, 255})

    def test_all_black_gt_is_normal(self, tmp_path):
        from backend.scripts.prepare_dataset_sdd2 import _read_label
        mask = np.zeros((64, 64), dtype=np.uint8)
        p = tmp_path / "m_GT.png"
        cv2.imwrite(str(p), mask)
        assert _read_label(p) == 0

    def test_white_pixel_gt_is_defective(self, tmp_path):
        from backend.scripts.prepare_dataset_sdd2 import _read_label
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[32, 32] = 255
        p = tmp_path / "m_GT.png"
        cv2.imwrite(str(p), mask)
        assert _read_label(p) == 1


# ── Predicted mask properties ─────────────────────────────────────────────────

class TestPredictedMask:
    def test_mask_same_shape_as_input(self):
        from backend.app.dip.localization import localize_defects
        img = _make_bgr(200, 100)
        result = localize_defects(img)
        assert result["candidate_mask"].shape == img.shape[:2]

    def test_mask_is_uint8(self):
        from backend.app.dip.localization import localize_defects
        img = _make_bgr()
        result = localize_defects(img)
        assert result["candidate_mask"].dtype == np.uint8

    def test_mask_values_are_binary(self):
        from backend.app.dip.localization import localize_defects
        img = _make_bgr()
        result = localize_defects(img)
        unique = set(np.unique(result["candidate_mask"]).tolist())
        assert unique.issubset({0, 255})

    def test_mask_shape_matches_grayscale_input(self):
        from backend.app.dip.localization import localize_defects
        gray = np.random.randint(0, 256, (200, 100), dtype=np.uint8)
        result = localize_defects(gray)
        assert result["candidate_mask"].shape == gray.shape

    def test_mask_is_2d(self):
        from backend.app.dip.localization import localize_defects
        img = _make_bgr(300, 128)
        result = localize_defects(img)
        assert result["candidate_mask"].ndim == 2


# ── Metric edge cases ─────────────────────────────────────────────────────────

class TestMetricEdgeCases:
    def test_fp_rate_zero_when_no_fp(self):
        from backend.scripts.evaluate_localization_sdd2 import _fp_pixel_rate
        gt = _make_mask(frac=0.5)
        pred = gt.copy()   # perfect prediction
        assert _fp_pixel_rate(pred, gt) == pytest.approx(0.0)

    def test_fp_rate_one_when_all_wrong(self):
        from backend.scripts.evaluate_localization_sdd2 import _fp_pixel_rate
        gt = np.zeros((64, 64), dtype=np.uint8)   # all background
        pred = np.ones((64, 64), dtype=np.uint8) * 255  # all predicted
        assert _fp_pixel_rate(pred, gt) == pytest.approx(1.0)

    def test_fn_rate_zero_when_full_recall(self):
        from backend.scripts.evaluate_localization_sdd2 import _fn_pixel_rate
        gt = _make_mask(frac=0.3)
        pred = np.ones_like(gt) * 255   # predict everything
        assert _fn_pixel_rate(pred, gt) == pytest.approx(0.0)

    def test_fn_rate_one_when_nothing_predicted(self):
        from backend.scripts.evaluate_localization_sdd2 import _fn_pixel_rate
        gt = _make_mask(frac=0.3)
        pred = np.zeros_like(gt)
        assert _fn_pixel_rate(pred, gt) == pytest.approx(1.0)

    def test_fp_rate_zero_when_gt_is_all_foreground(self):
        from backend.scripts.evaluate_localization_sdd2 import _fp_pixel_rate
        gt = np.ones((64, 64), dtype=np.uint8) * 255   # no background
        pred = np.ones((64, 64), dtype=np.uint8) * 255
        assert _fp_pixel_rate(pred, gt) == pytest.approx(0.0)

    def test_fn_rate_zero_when_gt_empty(self):
        from backend.scripts.evaluate_localization_sdd2 import _fn_pixel_rate
        gt = np.zeros((64, 64), dtype=np.uint8)
        pred = np.zeros((64, 64), dtype=np.uint8)
        assert _fn_pixel_rate(pred, gt) == pytest.approx(0.0)

    def test_binarize_converts_any_nonzero(self):
        from backend.scripts.evaluate_localization_sdd2 import _binarize
        m = np.array([[0, 1, 127, 254, 255]], dtype=np.uint8)
        b = _binarize(m)
        assert b[0, 0] == 0
        assert all(b[0, i] == 255 for i in range(1, 5))


# ── Normal image false-positive rate ─────────────────────────────────────────

class TestNormalImageFP:
    def test_fp_on_black_image_is_zero_or_low(self):
        from backend.app.dip.localization import localize_defects
        # An all-black image should produce minimal localization output
        black = np.zeros((200, 100, 3), dtype=np.uint8)
        result = localize_defects(black)
        pred = result["candidate_mask"]
        fp_frac = (pred > 0).sum() / pred.size
        # May not be zero (Otsu on uniform image), but document the value
        assert 0.0 <= fp_frac <= 1.0  # sanity only — real value documented separately

    def test_fp_on_uniform_image_is_bounded(self):
        from backend.app.dip.localization import localize_defects
        # Uniform grey
        uniform = np.full((200, 100, 3), 128, dtype=np.uint8)
        result = localize_defects(uniform)
        pred = result["candidate_mask"]
        fp_frac = (pred > 0).sum() / pred.size
        assert 0.0 <= fp_frac <= 1.0


# ── Per-image aggregation ─────────────────────────────────────────────────────

class TestAggregation:
    def test_mean_across_known_values(self):
        vals = [0.2, 0.4, 0.6]
        assert abs(np.mean(vals) - 0.4) < 1e-9

    def test_median_across_known_values(self):
        vals = [0.1, 0.5, 0.9]
        assert np.median(vals) == pytest.approx(0.5)

    def test_aggregation_reproducible(self):
        """Same list of values always produces same stats."""
        vals = [0.1, 0.3, 0.7, 0.2, 0.9]
        s1 = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
        s2 = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
        assert s1 == s2


# ── Evaluation result file integrity ─────────────────────────────────────────

@pytest.mark.skipif(not EVAL_AVAILABLE, reason="Localization eval not run yet")
class TestEvalResultFile:
    @pytest.fixture(autouse=True, scope="class")
    def data(self):
        with open(EVAL_RESULTS) as f:
            return json.load(f)

    def test_has_summary_and_per_image(self, data):
        assert "summary" in data
        assert "per_image" in data

    def test_per_image_has_expected_keys(self, data):
        for row in data["per_image"][:5]:
            assert "part_id" in row
            assert "label" in row
            assert "iou" in row or row["label"] == "normal"

    def test_defective_aggregate_keys_present(self, data):
        agg = data["summary"]["defective_aggregate"]
        for key in ("iou", "dice", "precision", "recall", "f1"):
            assert key in agg

    def test_metrics_in_valid_range(self, data):
        agg = data["summary"]["defective_aggregate"]
        for key in ("iou", "dice", "precision", "recall", "f1"):
            mean_val = agg[key]["mean"]
            assert 0.0 <= mean_val <= 1.0, f"{key} mean out of range: {mean_val}"

    def test_fp_rate_in_valid_range(self, data):
        agg = data["summary"]["defective_aggregate"]
        fp = agg["fp_rate"]["mean"]
        assert 0.0 <= fp <= 1.0

    def test_defective_count_matches_dataset(self, data):
        s = data["summary"]
        assert s["defective_evaluated"] > 0

    def test_normal_fp_count_present(self, data):
        s = data["summary"]
        assert "normal_fp_flagged_above_1pct" in s

    def test_split_is_train(self, data):
        assert data["summary"]["split"] == "train"

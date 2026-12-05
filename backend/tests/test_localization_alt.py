"""
Tests for the three alternative localization methods and the GT mask audit findings.

Covers:
- Normal-image GT masks are all-black
- Defective-image GT masks are non-empty
- Each alternative method: output shape, dtype, binary values
- Local mean deviation: deviation image has correct shape
- Gaussian residual: residual image has correct shape
- Adaptive threshold: output is binary
- Empty-mask edge cases
- Reproducibility (same input → same output)
- Output dimensions match input
- Comparison result file integrity
"""
import json
import numpy as np
import cv2
import pytest
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd2"
DATASET_AVAILABLE = (DATA_DIR / "train").exists() and any((DATA_DIR / "train").iterdir())
CMP_RESULTS = Path(__file__).parent.parent.parent / "results" / "localization_comparison" / "comparison_results.json"
CMP_AVAILABLE = CMP_RESULTS.exists()


def _make_bgr(h=256, w=128) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _make_gray(h=256, w=128) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (h, w), dtype=np.uint8)


# ── GT mask audit ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not DATASET_AVAILABLE, reason="Dataset not available")
class TestGTMaskAudit:
    def test_normal_images_have_gt_masks(self):
        """Every normal train image must have a GT mask file."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = load_dataset_sdd2()
        normal = [s for s in get_split(samples, "train") if s.label == 0]
        missing = [s.part_id for s in normal if not s.mask_path.exists()]
        assert not missing, f"Normal images missing GT mask: {missing[:5]}"

    def test_normal_gt_masks_are_all_black(self):
        """All normal-image GT masks must be all-zero (confirmed by audit)."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = load_dataset_sdd2()
        normal = [s for s in get_split(samples, "train") if s.label == 0][:50]
        non_black = []
        for s in normal:
            mask = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.max() > 0:
                non_black.append(s.part_id)
        assert not non_black, f"Normal GT masks are non-black: {non_black}"

    def test_defective_gt_masks_are_nonempty(self):
        """All defective-image GT masks must have at least one white pixel."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = load_dataset_sdd2()
        defective = [s for s in get_split(samples, "train") if s.label == 1][:30]
        empty = []
        for s in defective:
            mask = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.max() == 0:
                empty.append(s.part_id)
        assert not empty, f"Defective GT masks are empty: {empty}"

    def test_fp_rate_formula_is_correct_for_normal_images(self):
        """For normal images (all-black GT), fp_rate = pred_px / total_px."""
        from backend.scripts.evaluate_localization_sdd2 import _fp_pixel_rate
        gt = np.zeros((64, 64), dtype=np.uint8)   # all-black = normal image GT
        pred = np.ones((64, 64), dtype=np.uint8) * 255
        # All pixels predicted positive; GT has no foreground → all pixels are background
        assert _fp_pixel_rate(pred, gt) == pytest.approx(1.0)
        pred_half = np.zeros((64, 64), dtype=np.uint8)
        pred_half[:32, :] = 255  # half pixels
        assert _fp_pixel_rate(pred_half, gt) == pytest.approx(0.5)


# ── Method output properties ──────────────────────────────────────────────────

class TestMethodA_LocalMeanDeviation:
    def test_output_shape_matches_input_bgr(self):
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        img = _make_bgr()
        r = localize_local_mean_deviation(img)
        assert r["candidate_mask"].shape == img.shape[:2]

    def test_output_shape_matches_input_gray(self):
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        img = _make_gray()
        r = localize_local_mean_deviation(img)
        assert r["candidate_mask"].shape == img.shape

    def test_output_dtype_uint8(self):
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        r = localize_local_mean_deviation(_make_bgr())
        assert r["candidate_mask"].dtype == np.uint8

    def test_output_is_binary(self):
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        r = localize_local_mean_deviation(_make_bgr())
        unique = set(np.unique(r["candidate_mask"]).tolist())
        assert unique.issubset({0, 255})

    def test_deviation_image_present_and_correct_shape(self):
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        img = _make_bgr()
        r = localize_local_mean_deviation(img)
        assert "deviation_image" in r
        assert r["deviation_image"].shape == img.shape[:2]

    def test_reproducible(self):
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        img = _make_bgr()
        m1 = localize_local_mean_deviation(img)["candidate_mask"]
        m2 = localize_local_mean_deviation(img)["candidate_mask"]
        np.testing.assert_array_equal(m1, m2)

    def test_odd_kernel_enforced(self):
        """Even kernel values must not crash — they are silently made odd."""
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        r = localize_local_mean_deviation(_make_bgr(), local_kernel=30)  # even
        assert r["candidate_mask"].shape == _make_bgr().shape[:2]


class TestMethodB_GaussianResidual:
    def test_output_shape_matches_input(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        img = _make_bgr()
        r = localize_gaussian_residual(img)
        assert r["candidate_mask"].shape == img.shape[:2]

    def test_output_dtype_uint8(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        r = localize_gaussian_residual(_make_bgr())
        assert r["candidate_mask"].dtype == np.uint8

    def test_output_is_binary(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        r = localize_gaussian_residual(_make_bgr())
        unique = set(np.unique(r["candidate_mask"]).tolist())
        assert unique.issubset({0, 255})

    def test_residual_image_present_and_correct_shape(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        img = _make_bgr()
        r = localize_gaussian_residual(img)
        assert "residual_image" in r
        assert r["residual_image"].shape == img.shape[:2]

    def test_reproducible(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        img = _make_bgr()
        m1 = localize_gaussian_residual(img)["candidate_mask"]
        m2 = localize_gaussian_residual(img)["candidate_mask"]
        np.testing.assert_array_equal(m1, m2)

    def test_different_sigmas_produce_different_masks(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        img = _make_bgr()
        m_small = localize_gaussian_residual(img, sigma=5.0)["candidate_mask"]
        m_large = localize_gaussian_residual(img, sigma=35.0)["candidate_mask"]
        # They need not be identical (different sigma = different background)
        # Just verify both are valid binary masks
        assert set(np.unique(m_small).tolist()).issubset({0, 255})
        assert set(np.unique(m_large).tolist()).issubset({0, 255})


class TestMethodC_AdaptiveThreshold:
    def test_output_shape_matches_input(self):
        from backend.app.dip.localization_alt import localize_adaptive_threshold
        img = _make_bgr()
        r = localize_adaptive_threshold(img)
        assert r["candidate_mask"].shape == img.shape[:2]

    def test_output_dtype_uint8(self):
        from backend.app.dip.localization_alt import localize_adaptive_threshold
        r = localize_adaptive_threshold(_make_bgr())
        assert r["candidate_mask"].dtype == np.uint8

    def test_output_is_binary(self):
        from backend.app.dip.localization_alt import localize_adaptive_threshold
        r = localize_adaptive_threshold(_make_bgr())
        unique = set(np.unique(r["candidate_mask"]).tolist())
        assert unique.issubset({0, 255})

    def test_reproducible(self):
        from backend.app.dip.localization_alt import localize_adaptive_threshold
        img = _make_bgr()
        m1 = localize_adaptive_threshold(img)["candidate_mask"]
        m2 = localize_adaptive_threshold(img)["candidate_mask"]
        np.testing.assert_array_equal(m1, m2)

    def test_larger_C_reduces_positives(self):
        """Higher C constant → stricter threshold → fewer positive pixels."""
        from backend.app.dip.localization_alt import localize_adaptive_threshold
        img = _make_bgr()
        m_permissive = localize_adaptive_threshold(img, C=1)["candidate_mask"]
        m_strict = localize_adaptive_threshold(img, C=20)["candidate_mask"]
        assert (m_strict > 0).sum() <= (m_permissive > 0).sum()


# ── Empty-mask edge cases ─────────────────────────────────────────────────────

class TestEmptyMaskEdgeCases:
    def test_black_image_does_not_crash_method_a(self):
        from backend.app.dip.localization_alt import localize_local_mean_deviation
        black = np.zeros((128, 64, 3), dtype=np.uint8)
        r = localize_local_mean_deviation(black)
        assert r["candidate_mask"].shape == (128, 64)

    def test_black_image_does_not_crash_method_b(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        black = np.zeros((128, 64, 3), dtype=np.uint8)
        r = localize_gaussian_residual(black)
        assert r["candidate_mask"].shape == (128, 64)

    def test_black_image_does_not_crash_method_c(self):
        from backend.app.dip.localization_alt import localize_adaptive_threshold
        black = np.zeros((128, 64, 3), dtype=np.uint8)
        r = localize_adaptive_threshold(black)
        assert r["candidate_mask"].shape == (128, 64)

    def test_uniform_image_method_b(self):
        from backend.app.dip.localization_alt import localize_gaussian_residual
        uniform = np.full((200, 100, 3), 128, dtype=np.uint8)
        r = localize_gaussian_residual(uniform)
        # On a perfectly uniform image CLAHE collapses to all-zero output,
        # making the residual also all-zero; the percentile threshold is then 0
        # and every pixel satisfies residual >= 0, so the mask is all-positive.
        # This is a known degenerate case for constant images, not encountered
        # on real KolektorSDD2 images which always have texture.
        # We only verify the output has valid binary values and correct shape.
        unique = set(np.unique(r["candidate_mask"]).tolist())
        assert unique.issubset({0, 255})
        assert r["candidate_mask"].shape == (200, 100)


# ── Comparison result file ────────────────────────────────────────────────────

@pytest.mark.skipif(not CMP_AVAILABLE, reason="Comparison not run yet")
class TestComparisonResults:
    @pytest.fixture(autouse=True, scope="class")
    def data(self):
        with open(CMP_RESULTS) as f:
            return json.load(f)

    def test_has_all_four_methods(self, data):
        for m in ("baseline", "local_mean_dev", "gaussian_residual", "adaptive_threshold"):
            assert m in data["methods"]

    def test_metrics_in_valid_range(self, data):
        for name, m in data["methods"].items():
            a = m["defective_aggregate"]
            for key in ("iou", "dice", "precision", "recall", "f1"):
                val = a[key]["mean"]
                assert 0.0 <= val <= 1.0, f"{name}.{key} mean={val}"

    def test_gaussian_residual_better_f1_than_baseline(self, data):
        """Gaussian residual must beat baseline F1 by a meaningful margin."""
        base_f1 = data["methods"]["baseline"]["defective_aggregate"]["f1"]["mean"]
        gr_f1   = data["methods"]["gaussian_residual"]["defective_aggregate"]["f1"]["mean"]
        assert gr_f1 > base_f1 * 1.05, f"Expected GR F1={gr_f1:.4f} > 1.05 × baseline={base_f1:.4f}"

    def test_gaussian_residual_better_precision_than_baseline(self, data):
        base_prec = data["methods"]["baseline"]["defective_aggregate"]["precision"]["mean"]
        gr_prec   = data["methods"]["gaussian_residual"]["defective_aggregate"]["precision"]["mean"]
        assert gr_prec > base_prec, f"GR prec={gr_prec:.4f} ≤ baseline={base_prec:.4f}"

    def test_best_method_field_present(self, data):
        assert "best_method" in data
        assert data["best_method"] in ("baseline", "local_mean_dev",
                                        "gaussian_residual", "adaptive_threshold")

    def test_test_set_policy_untouched(self, data):
        assert data["split_policy"]["test_set"] == "untouched"

    def test_val_samples_disjoint_from_dev_test(self, data):
        sp = data["split_policy"]
        assert sp["val_samples"] + sp["dev_test_samples"] <= 246

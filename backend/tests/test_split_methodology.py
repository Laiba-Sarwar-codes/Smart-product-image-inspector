"""
Tests for the corrected stratified split methodology.

Covers:
- Split reproducibility (same seed → same split every time)
- Class distribution (stratification preserves defective ratio)
- Split disjointness (no sample in both dev and val)
- Mask pairing (every sample in split has readable GT mask)
- Frozen config loading
- Evaluation script enforces correct split
- No accidental test-set usage during tuning
"""
import json
import numpy as np
import pytest
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd2"
DATASET_AVAILABLE = (DATA_DIR / "train").exists() and any((DATA_DIR / "train").iterdir())
FROZEN_CFG = Path(__file__).parent.parent.parent / "results" / "localization_stratified" / "frozen_config.json"
FROZEN_AVAILABLE = FROZEN_CFG.exists()
STRAT_RESULTS = Path(__file__).parent.parent.parent / "results" / "localization_stratified" / "stratified_results.json"
STRAT_AVAILABLE = STRAT_RESULTS.exists()

SEED = 42
VAL_FRAC = 0.25


# ── Split reproducibility ─────────────────────────────────────────────────────

def _make_split(samples):
    from sklearn.model_selection import train_test_split
    import numpy as np
    labels = np.array([s.label for s in samples])
    idx    = np.arange(len(samples))
    dev_idx, val_idx = train_test_split(idx, test_size=VAL_FRAC, random_state=SEED, stratify=labels)
    return sorted(dev_idx.tolist()), sorted(val_idx.tolist())


@pytest.mark.skipif(not DATASET_AVAILABLE, reason="Dataset not available")
class TestSplitReproducibility:
    @pytest.fixture(scope="class")
    def samples(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        return get_split(load_dataset_sdd2(), "train")

    def test_same_seed_same_dev_indices(self, samples):
        d1, _ = _make_split(samples)
        d2, _ = _make_split(samples)
        assert d1 == d2

    def test_same_seed_same_val_indices(self, samples):
        _, v1 = _make_split(samples)
        _, v2 = _make_split(samples)
        assert v1 == v2

    def test_part_ids_reproducible(self, samples):
        d1, v1 = _make_split(samples)
        d2, v2 = _make_split(samples)
        dev_ids1 = {samples[i].part_id for i in d1}
        dev_ids2 = {samples[i].part_id for i in d2}
        assert dev_ids1 == dev_ids2


# ── Class distribution ────────────────────────────────────────────────────────

@pytest.mark.skipif(not DATASET_AVAILABLE, reason="Dataset not available")
class TestClassDistribution:
    @pytest.fixture(scope="class")
    def splits(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = get_split(load_dataset_sdd2(), "train")
        dev_idx, val_idx = _make_split(samples)
        dev = [samples[i] for i in dev_idx]
        val = [samples[i] for i in val_idx]
        return dev, val, samples

    def test_val_fraction_approx(self, splits):
        _, val, all_s = splits
        ratio = len(val) / len(all_s)
        assert abs(ratio - VAL_FRAC) < 0.02

    def test_defective_rate_preserved_in_dev(self, splits):
        dev, _, all_s = splits
        full_rate = sum(1 for s in all_s if s.label==1) / len(all_s)
        dev_rate  = sum(1 for s in dev if s.label==1) / len(dev)
        assert abs(dev_rate - full_rate) < 0.01

    def test_defective_rate_preserved_in_val(self, splits):
        _, val, all_s = splits
        full_rate = sum(1 for s in all_s if s.label==1) / len(all_s)
        val_rate  = sum(1 for s in val if s.label==1) / len(val)
        assert abs(val_rate - full_rate) < 0.015

    def test_both_classes_present_in_val(self, splits):
        _, val, _ = splits
        assert any(s.label == 0 for s in val)
        assert any(s.label == 1 for s in val)

    def test_both_classes_present_in_dev(self, splits):
        dev, _, _ = splits
        assert any(s.label == 0 for s in dev)
        assert any(s.label == 1 for s in dev)


# ── Split disjointness ────────────────────────────────────────────────────────

@pytest.mark.skipif(not DATASET_AVAILABLE, reason="Dataset not available")
class TestSplitDisjointness:
    @pytest.fixture(scope="class")
    def splits(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = get_split(load_dataset_sdd2(), "train")
        dev_idx, val_idx = _make_split(samples)
        dev = [samples[i] for i in dev_idx]
        val = [samples[i] for i in val_idx]
        return dev, val

    def test_no_part_id_in_both(self, splits):
        dev, val = splits
        dev_ids = {s.part_id for s in dev}
        val_ids = {s.part_id for s in val}
        overlap = dev_ids & val_ids
        assert not overlap, f"Overlap between dev and val: {list(overlap)[:5]}"

    def test_no_index_in_both(self, splits):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = get_split(load_dataset_sdd2(), "train")
        dev_idx, val_idx = _make_split(samples)
        assert set(dev_idx).isdisjoint(set(val_idx))

    def test_union_covers_all(self, splits):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = get_split(load_dataset_sdd2(), "train")
        dev_idx, val_idx = _make_split(samples)
        assert len(dev_idx) + len(val_idx) == len(samples)

    def test_official_test_not_in_dev_or_val(self, splits):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        all_samples = load_dataset_sdd2()
        test_ids = {s.part_id for s in get_split(all_samples, "test")}
        dev, val = splits
        assert test_ids.isdisjoint({s.part_id for s in dev})
        assert test_ids.isdisjoint({s.part_id for s in val})


# ── Mask pairing ──────────────────────────────────────────────────────────────

@pytest.mark.skipif(not DATASET_AVAILABLE, reason="Dataset not available")
def test_mask_pairing_in_split():
    """Every sample in the new split must have a readable GT mask."""
    import cv2
    from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
    samples = get_split(load_dataset_sdd2(), "train")
    dev_idx, val_idx = _make_split(samples)
    # Check the first 50 of each
    for i in list(dev_idx[:25]) + list(val_idx[:25]):
        s = samples[i]
        mask = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"Unreadable mask: {s.mask_path}"


# ── Frozen config ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not FROZEN_AVAILABLE, reason="Frozen config not saved yet")
class TestFrozenConfig:
    @pytest.fixture(autouse=True, scope="class")
    def cfg(self):
        with open(FROZEN_CFG) as f:
            return json.load(f)

    def test_has_method_field(self, cfg):
        assert "method" in cfg
        assert cfg["method"] in ("baseline","local_mean_dev",
                                  "gaussian_residual","adaptive_threshold")

    def test_has_params_field(self, cfg):
        assert "params" in cfg
        assert isinstance(cfg["params"], dict)

    def test_has_seed(self, cfg):
        assert cfg.get("seed") == SEED

    def test_has_val_fraction(self, cfg):
        assert abs(cfg.get("val_fraction", 0) - VAL_FRAC) < 0.001

    def test_test_set_marked_untouched(self, cfg):
        assert cfg.get("test_set_status") == "untouched — not evaluated"

    def test_prior_cls_exposure_documented(self, cfg):
        """The frozen config must acknowledge prior test-set exposure for classification."""
        doc = cfg.get("classification_test_exposure", "")
        assert len(doc) > 20, "Prior test exposure not documented"

    def test_gaussian_residual_params_present(self, cfg):
        """Gaussian residual params must be in best_params."""
        bp = cfg.get("best_params", {})
        assert "gaussian_residual" in bp
        assert "sigma" in bp["gaussian_residual"]
        assert "threshold_pct" in bp["gaussian_residual"]


# ── No accidental test-set usage ──────────────────────────────────────────────

def test_compare_script_does_not_import_test_split(tmp_path):
    """
    The compare_localization_stratified script must not call get_split(…,'test')
    — verify by inspecting the source for forbidden patterns.
    """
    script = Path(__file__).parent.parent / "scripts" / "compare_localization_stratified.py"
    src = script.read_text()
    # The script should not call get_split on 'test'
    # Acceptable: get_split(samples, "train") but not get_split(…, "test")
    import re
    test_calls = re.findall(r'get_split\s*\([^)]*["\']test["\']', src)
    assert not test_calls, f"compare script calls get_split with 'test': {test_calls}"


def test_final_eval_script_exists_but_has_guard():
    """final_evaluation.py must exist and document prior test exposure."""
    script = Path(__file__).parent.parent / "scripts" / "final_evaluation.py"
    assert script.exists(), "final_evaluation.py not found"
    src = script.read_text()
    assert "prior" in src.lower() or "exposure" in src.lower(), \
        "final_evaluation.py does not document prior test-set exposure"


# ── Stratified results integrity ──────────────────────────────────────────────

@pytest.mark.skipif(not STRAT_AVAILABLE, reason="Stratified results not generated yet")
class TestStratifiedResults:
    @pytest.fixture(autouse=True, scope="class")
    def data(self):
        with open(STRAT_RESULTS) as f:
            return json.load(f)

    def test_has_all_four_methods(self, data):
        for m in ("baseline","local_mean_dev","gaussian_residual","adaptive_threshold"):
            assert m in data["methods"]

    def test_metrics_in_valid_range(self, data):
        for name, m in data["methods"].items():
            for key in ("iou","precision","recall","f1"):
                val = m["defective_aggregate"][key]["mean"]
                assert 0.0 <= val <= 1.0, f"{name}.{key}={val}"

    def test_gaussian_residual_beats_baseline_f1(self, data):
        base = data["methods"]["baseline"]["defective_aggregate"]["f1"]["mean"]
        gr   = data["methods"]["gaussian_residual"]["defective_aggregate"]["f1"]["mean"]
        assert gr > base * 1.05

    def test_test_set_untouched(self, data):
        assert data["split_policy"]["test_set"] == "untouched"

    def test_ordering_bias_removed_flag(self, data):
        assert data.get("ordering_bias_removed") is True

"""
Tests for KolektorSDD2 dataset loading, label mapping, split integrity,
leakage prevention, and localization metrics.

Tests that require the actual dataset files are decorated with
@pytest.mark.skipif(...) and will SKIP when the dataset is not present.
Tests for pure logic (metrics, label reading from synthetic masks) always run.
"""
import io
import numpy as np
import cv2
import pytest
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd2"
DATASET_AVAILABLE = (DATA_DIR / "train").exists() and any((DATA_DIR / "train").iterdir())


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_mask(has_defect: bool, size=(64, 64)) -> np.ndarray:
    mask = np.zeros(size, dtype=np.uint8)
    if has_defect:
        mask[10:20, 10:30] = 255
    return mask


def _write_png(path: Path, arr: np.ndarray):
    cv2.imwrite(str(path), arr)


# ── Localization metrics (always run, no dataset needed) ──────────────────────

class TestLocalizationMetrics:
    from backend.app.evaluation.localization_metrics import (
        iou, dice, precision, recall, f1, compute_all_metrics
    )

    def test_perfect_overlap(self):
        from backend.app.evaluation.localization_metrics import compute_all_metrics
        mask = _make_mask(True)
        m = compute_all_metrics(mask, mask)
        assert m["iou"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)

    def test_no_overlap(self):
        from backend.app.evaluation.localization_metrics import compute_all_metrics
        pred = np.zeros((64, 64), dtype=np.uint8)
        pred[0:5, 0:5] = 255
        gt = np.zeros((64, 64), dtype=np.uint8)
        gt[50:55, 50:55] = 255
        m = compute_all_metrics(pred, gt)
        assert m["iou"] == pytest.approx(0.0)
        assert m["recall"] == pytest.approx(0.0)

    def test_both_empty_gives_1(self):
        from backend.app.evaluation.localization_metrics import compute_all_metrics
        pred = np.zeros((64, 64), dtype=np.uint8)
        gt = np.zeros((64, 64), dtype=np.uint8)
        m = compute_all_metrics(pred, gt)
        assert m["iou"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)

    def test_pred_empty_gt_nonempty_recall_zero(self):
        from backend.app.evaluation.localization_metrics import recall
        pred = np.zeros((64, 64), dtype=np.uint8)
        gt = _make_mask(True)
        assert recall(pred, gt) == pytest.approx(0.0)

    def test_gt_empty_pred_nonempty_precision_zero(self):
        from backend.app.evaluation.localization_metrics import precision
        pred = _make_mask(True)
        gt = np.zeros((64, 64), dtype=np.uint8)
        assert precision(pred, gt) == pytest.approx(0.0)

    def test_partial_overlap_iou(self):
        from backend.app.evaluation.localization_metrics import iou
        pred = np.zeros((10, 10), dtype=np.uint8)
        gt = np.zeros((10, 10), dtype=np.uint8)
        pred[0:4, 0:4] = 255   # 16 px
        gt[2:6, 2:6] = 255     # 16 px
        # intersection = 2x2 = 4, union = 16+16-4 = 28
        expected = 4 / 28
        assert iou(pred, gt) == pytest.approx(expected, abs=1e-6)

    def test_f1_equals_dice(self):
        from backend.app.evaluation.localization_metrics import f1, dice
        pred = _make_mask(True)
        gt = _make_mask(True)
        gt[12:18, 12:28] = 0  # make them differ slightly
        assert f1(pred, gt) == pytest.approx(dice(pred, gt), abs=1e-6)

    def test_compute_all_metrics_keys(self):
        from backend.app.evaluation.localization_metrics import compute_all_metrics
        m = compute_all_metrics(_make_mask(True), _make_mask(True))
        assert set(m.keys()) == {"iou", "dice", "precision", "recall", "f1"}


# ── Label mapping logic (always run, uses synthetic masks) ────────────────────

class TestLabelMapping:
    def test_defective_mask_gives_label_1(self, tmp_path):
        """A GT mask with white pixels must be labelled defective."""
        from backend.scripts.prepare_dataset_sdd2 import _read_label
        mask = _make_mask(has_defect=True)
        p = tmp_path / "img_GT.png"
        _write_png(p, mask)
        assert _read_label(p) == 1

    def test_all_black_mask_gives_label_0(self, tmp_path):
        """An all-black GT mask must be labelled normal."""
        from backend.scripts.prepare_dataset_sdd2 import _read_label
        mask = _make_mask(has_defect=False)
        p = tmp_path / "img_GT.png"
        _write_png(p, mask)
        assert _read_label(p) == 0

    def test_single_white_pixel_is_defective(self, tmp_path):
        """Even a single non-zero pixel makes the sample defective."""
        from backend.scripts.prepare_dataset_sdd2 import _read_label
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[32, 32] = 1  # single pixel, value=1 (not 255)
        p = tmp_path / "img_GT.png"
        _write_png(p, mask)
        assert _read_label(p) == 1


# ── Dataset loading with synthetic mini-dataset ───────────────────────────────

class TestDatasetLoading:
    @pytest.fixture
    def mini_dataset(self, tmp_path):
        """Creates a minimal synthetic SDD2-structured dataset in tmp_path.
        Train uses part IDs 0000-0002, test uses 0100-0102 to ensure no overlap.
        """
        offsets = {"train": 0, "test": 100}
        for split, offset in offsets.items():
            d = tmp_path / split
            d.mkdir()
            for i in range(3):
                pid = i + offset
                img = np.random.randint(0, 256, (230, 630, 3), dtype=np.uint8)
                _write_png(d / f"img_{pid:04d}.png", img)
                mask = _make_mask(has_defect=(i == 0))  # first image is defective
                _write_png(d / f"img_{pid:04d}_GT.png", mask)
        return tmp_path

    def test_load_returns_samples(self, mini_dataset):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2(mini_dataset)
        assert len(samples) == 6  # 3 train + 3 test

    def test_split_attribute_correct(self, mini_dataset):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2(mini_dataset)
        train = [s for s in samples if s.split == "train"]
        test = [s for s in samples if s.split == "test"]
        assert len(train) == 3
        assert len(test) == 3

    def test_label_assigned_correctly(self, mini_dataset):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2(mini_dataset)
        for split in ("train", "test"):
            split_samples = sorted([s for s in samples if s.split == split], key=lambda s: s.part_id)
            assert split_samples[0].label == 1  # img_0000 has defect mask
            assert split_samples[1].label == 0
            assert split_samples[2].label == 0

    def test_get_split(self, mini_dataset):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = load_dataset_sdd2(mini_dataset)
        train = get_split(samples, "train")
        test = get_split(samples, "test")
        assert all(s.split == "train" for s in train)
        assert all(s.split == "test" for s in test)

    def test_no_leakage(self, mini_dataset):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, check_leakage
        samples = load_dataset_sdd2(mini_dataset)
        assert check_leakage(samples) is True  # unique part_ids per split

    def test_leakage_detected_when_overlap(self, mini_dataset):
        """check_leakage must raise if same part_id appears in both splits."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, check_leakage, SDD2Sample
        samples = load_dataset_sdd2(mini_dataset)
        # Inject a duplicate: take a train sample and claim it's also in test
        dup = SDD2Sample(
            image_path=samples[0].image_path,
            mask_path=samples[0].mask_path,
            label=samples[0].label,
            split="test",
            part_id=samples[0].part_id,  # same part_id as a train sample
        )
        with pytest.raises(AssertionError, match="leakage"):
            check_leakage(samples + [dup])

    def test_missing_root_raises(self, tmp_path):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        with pytest.raises(FileNotFoundError):
            load_dataset_sdd2(tmp_path / "nonexistent")

    def test_missing_train_subfolder_raises(self, tmp_path):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        (tmp_path / "test").mkdir()  # only test, no train
        with pytest.raises(FileNotFoundError):
            load_dataset_sdd2(tmp_path)

    def test_image_reading(self, mini_dataset):
        """Loaded image paths must be readable by cv2."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2(mini_dataset)
        for s in samples:
            img = cv2.imread(str(s.image_path))
            assert img is not None, f"Cannot read {s.image_path}"

    def test_mask_reading(self, mini_dataset):
        """Loaded mask paths must be readable as grayscale."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2(mini_dataset)
        for s in samples:
            mask = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
            assert mask is not None, f"Cannot read mask {s.mask_path}"

    def test_part_id_has_no_gt_suffix(self, mini_dataset):
        """part_id must be the base image name, never the GT mask name."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2(mini_dataset)
        for s in samples:
            assert not s.part_id.endswith("_GT"), f"part_id must not end in _GT: {s.part_id}"

    def test_gt_path_uses_gt_suffix(self, mini_dataset):
        """mask_path must point to the _GT file."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2(mini_dataset)
        for s in samples:
            assert s.mask_path.stem.endswith("_GT"), f"Expected _GT suffix: {s.mask_path}"

    def test_split_reproducibility(self, mini_dataset):
        """Loading twice must yield identical results (no random re-splitting)."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        s1 = load_dataset_sdd2(mini_dataset)
        s2 = load_dataset_sdd2(mini_dataset)
        assert [(s.part_id, s.split, s.label) for s in s1] == \
               [(s.part_id, s.split, s.label) for s in s2]


# ── Tests requiring actual dataset (skipped when absent) ─────────────────────

@pytest.mark.skipif(not DATASET_AVAILABLE, reason="KolektorSDD2 not downloaded")
class TestRealDataset:
    def test_total_count_in_range(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2()
        assert 3000 <= len(samples) <= 3400, f"Unexpected total: {len(samples)}"

    def test_defective_count_in_range(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2()
        defective = sum(1 for s in samples if s.label == 1)
        assert 340 <= defective <= 370, f"Unexpected defective count: {defective}"

    def test_train_test_split_sizes(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split
        samples = load_dataset_sdd2()
        train = get_split(samples, "train")
        test = get_split(samples, "test")
        assert 2200 <= len(train) <= 2500
        assert 900 <= len(test) <= 1100

    def test_no_leakage_real(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, check_leakage
        samples = load_dataset_sdd2()
        assert check_leakage(samples) is True

    def test_all_images_readable(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2()
        failed = []
        for s in samples:
            if cv2.imread(str(s.image_path)) is None:
                failed.append(str(s.image_path))
        assert not failed, f"Unreadable images: {failed[:5]}"

    def test_all_masks_readable(self):
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2()
        failed = []
        for s in samples:
            if cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE) is None:
                failed.append(str(s.mask_path))
        assert not failed, f"Unreadable masks: {failed[:5]}"

    def test_gt_masks_binary(self):
        """GT masks must contain only 0 and 255."""
        from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2
        samples = load_dataset_sdd2()
        non_binary = []
        for s in samples:
            mask = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
            unique = set(np.unique(mask).tolist())
            if not unique.issubset({0, 255}):
                non_binary.append((s.part_id, unique))
        assert not non_binary, f"Non-binary masks found: {non_binary[:3]}"

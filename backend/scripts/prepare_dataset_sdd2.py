"""
Load and validate the KolektorSDD2 dataset.

Confirmed structure (official loader: vicoslab/mixed-segdec-net-comind2021):
  KolektorSDD2/
    train/
      {part}.png       <- surface image (~230x630 px, RGB PNG)
      {part}_GT.png    <- binary GT mask (white = defect, black = normal area)
    test/
      {part}.png
      {part}_GT.png

A sample is defective (label=1) when its GT mask has at least one non-zero pixel.
Normal samples (label=0) have an all-black GT mask.

Leakage prevention:
  The train/test split is PRE-DEFINED by the dataset authors. This module
  respects that split and never mixes samples across splits.

Usage:
  python -m backend.scripts.prepare_dataset_sdd2
"""
import sys
from pathlib import Path
from dataclasses import dataclass
import cv2
import numpy as np

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd2"


@dataclass
class SDD2Sample:
    image_path: Path
    mask_path: Path          # GT mask path (always present in SDD2)
    label: int               # 0 = normal, 1 = defective
    split: str               # "train" or "test"
    part_id: str             # base filename without extension, e.g. "0001"


def load_dataset_sdd2(data_dir: Path = DATA_DIR) -> list[SDD2Sample]:
    """
    Load all samples from both train and test splits.
    Raises FileNotFoundError if the dataset root or expected subfolders are missing.
    """
    if not data_dir.exists():
        raise FileNotFoundError(
            f"KolektorSDD2 not found at {data_dir}. "
            "Download from https://go.vicos.si/kolektorsdd2 and extract to that path."
        )

    samples: list[SDD2Sample] = []
    for split in ("train", "test"):
        split_dir = data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Expected subfolder '{split}/' not found in {data_dir}. "
                "Verify the extracted archive contains 'train/' and 'test/' subfolders."
            )
        for img_path in sorted(split_dir.glob("*.png")):
            if img_path.stem.endswith("_GT"):
                continue  # skip GT masks
            part_id = img_path.stem
            mask_path = split_dir / f"{part_id}_GT.png"
            if not mask_path.exists():
                # Every image in SDD2 should have a GT mask; skip and warn
                print(f"WARNING: GT mask missing for {img_path} — skipping.")
                continue
            label = _read_label(mask_path)
            samples.append(SDD2Sample(
                image_path=img_path,
                mask_path=mask_path,
                label=label,
                split=split,
                part_id=part_id,
            ))
    return samples


def _read_label(mask_path: Path) -> int:
    """Return 1 if the GT mask has any non-zero pixel, else 0."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read GT mask: {mask_path}")
    return 1 if mask.max() > 0 else 0


def get_split(samples: list[SDD2Sample], split: str) -> list[SDD2Sample]:
    """Return only the samples belonging to the given split ('train' or 'test')."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got '{split}'")
    return [s for s in samples if s.split == split]


def check_leakage(samples: list[SDD2Sample]) -> bool:
    """
    Verify that no part_id appears in both train and test.
    Returns True if the dataset is clean (no leakage detected).
    """
    train_ids = {s.part_id for s in samples if s.split == "train"}
    test_ids = {s.part_id for s in samples if s.split == "test"}
    overlap = train_ids & test_ids
    if overlap:
        raise AssertionError(
            f"Data leakage detected: {len(overlap)} part(s) appear in both train and test: "
            + str(sorted(overlap)[:5])
        )
    return True


def summarize(samples: list[SDD2Sample]):
    """Print a human-readable summary of the loaded dataset."""
    for split in ("train", "test"):
        split_samples = get_split(samples, split)
        defective = sum(1 for s in split_samples if s.label == 1)
        normal = sum(1 for s in split_samples if s.label == 0)
        print(f"{split:5s}: total={len(split_samples):4d}  defective={defective:3d}  normal={normal:4d}")
    total_def = sum(1 for s in samples if s.label == 1)
    total_norm = sum(1 for s in samples if s.label == 0)
    print(f"{'ALL':5s}: total={len(samples):4d}  defective={total_def:3d}  normal={total_norm:4d}")


if __name__ == "__main__":
    try:
        samples = load_dataset_sdd2()
        summarize(samples)
        check_leakage(samples)
        print("Leakage check: PASS")
    except (FileNotFoundError, AssertionError) as e:
        print(e)
        sys.exit(1)

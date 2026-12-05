"""
Explore and validate the KolektorSDD2 dataset.

Confirmed structure (from official vicoslab/mixed-segdec-net-comind2021 loader):
  KolektorSDD2/
    train/
      {part}.png       <- surface image
      {part}_GT.png    <- binary GT mask (white pixels = defect area)
    test/
      {part}.png
      {part}_GT.png

A sample is defective when its _GT mask contains at least one non-zero pixel.
Normal samples have an all-black GT mask.

Expected counts (from https://www.vicos.si/resources/kolektorsdd2/):
  Total: 3335   Defective: 356   Normal: 2979
  Train: 2331 (246 def + 2085 norm)   Test: 1004 (110 def + 894 norm)

Usage:
  python -m backend.scripts.explore_dataset_sdd2
"""
import sys
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd2"
RESULTS_DIR = Path(__file__).parent.parent.parent / "results"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    h.update(path.read_bytes())
    return h.hexdigest()


def explore_split(split_dir: Path, split_name: str) -> dict:
    """Inspect one split (train/ or test/) and return a stats dict."""
    if not split_dir.exists():
        return {"error": f"Directory not found: {split_dir}"}

    all_files = sorted(split_dir.iterdir())
    image_files = [f for f in all_files if f.suffix.lower() == ".png" and not f.stem.endswith("_GT")]
    gt_files = {f.stem[:-3]: f for f in all_files if f.stem.endswith("_GT") and f.suffix.lower() == ".png"}

    total = len(image_files)
    defective = 0
    normal = 0
    missing_gt = []
    corrupted = []
    dimensions = {}   # (h, w) -> count
    channels_seen = set()
    hashes = {}
    duplicates = []
    extra_gt = set(gt_files.keys()) - {f.stem for f in image_files}

    for img_path in image_files:
        part = img_path.stem

        # Check GT exists
        if part not in gt_files:
            missing_gt.append(part)
            # Can't determine label without mask
            continue

        # Read image
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            corrupted.append(str(img_path))
            continue

        h_img, w_img = img.shape[:2]
        channels = 1 if img.ndim == 2 else img.shape[2]
        dim_key = f"{h_img}x{w_img}"
        dimensions[dim_key] = dimensions.get(dim_key, 0) + 1
        channels_seen.add(channels)

        # Duplicate detection via MD5
        digest = _md5(img_path)
        if digest in hashes:
            duplicates.append((part, hashes[digest]))
        else:
            hashes[digest] = part

        # Read GT mask and determine label
        gt_path = gt_files[part]
        mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            corrupted.append(str(gt_path))
            continue

        if mask.max() > 0:
            defective += 1
        else:
            normal += 1

    return {
        "split": split_name,
        "total_images": total,
        "defective": defective,
        "normal": normal,
        "missing_gt_masks": missing_gt,
        "extra_gt_without_image": list(extra_gt),
        "corrupted_files": corrupted,
        "duplicate_images": duplicates,
        "image_dimensions_distribution": dimensions,
        "channels_seen": list(channels_seen),
    }


def main():
    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        print("=" * 60)
        print("KolektorSDD2 dataset NOT found.")
        print()
        print("DOWNLOAD INSTRUCTIONS:")
        print("  1. Go to: https://go.vicos.si/kolektorsdd2")
        print("     (official download from https://www.vicos.si/resources/kolektorsdd2/)")
        print("  2. Extract the archive.")
        print("  3. Place the extracted contents so the structure is:")
        print()
        print("     data/raw/kolektor_sdd2/")
        print("       train/")
        print("         0001.png")
        print("         0001_GT.png")
        print("         ...")
        print("       test/")
        print("         ...")
        print()
        print("  4. Re-run: python -m backend.scripts.explore_dataset_sdd2")
        print()
        print("License: CC BY-NC-SA 4.0 (non-commercial use only)")
        print("Citation: Božič et al., Computers in Industry, 2021")
        print("=" * 60)
        sys.exit(1)

    print(f"Dataset root: {DATA_DIR}")
    report = {"dataset": "KolektorSDD2", "root": str(DATA_DIR), "splits": {}}

    for split_name in ("train", "test"):
        split_dir = DATA_DIR / split_name
        print(f"\nInspecting {split_name}/ ...")
        stats = explore_split(split_dir, split_name)
        report["splits"][split_name] = stats

        print(f"  Total images:  {stats.get('total_images', 'N/A')}")
        print(f"  Defective:     {stats.get('defective', 'N/A')}")
        print(f"  Normal:        {stats.get('normal', 'N/A')}")
        if stats.get("missing_gt_masks"):
            print(f"  WARNING: {len(stats['missing_gt_masks'])} images missing GT mask")
        if stats.get("corrupted_files"):
            print(f"  WARNING: {len(stats['corrupted_files'])} corrupted files")
        if stats.get("duplicate_images"):
            print(f"  WARNING: {len(stats['duplicate_images'])} duplicate image(s)")
        if stats.get("image_dimensions_distribution"):
            print(f"  Dimension distribution: {stats['image_dimensions_distribution']}")

    # Cross-split leakage check
    train_parts = set()
    test_parts = set()
    train_dir = DATA_DIR / "train"
    test_dir = DATA_DIR / "test"
    if train_dir.exists():
        train_parts = {f.stem for f in train_dir.iterdir()
                       if f.suffix == ".png" and not f.stem.endswith("_GT")}
    if test_dir.exists():
        test_parts = {f.stem for f in test_dir.iterdir()
                      if f.suffix == ".png" and not f.stem.endswith("_GT")}
    overlap = train_parts & test_parts
    report["leakage_check"] = {
        "train_parts": len(train_parts),
        "test_parts": len(test_parts),
        "overlapping_parts": list(overlap),
        "leakage_detected": len(overlap) > 0,
    }
    if overlap:
        print(f"\nWARNING: {len(overlap)} part(s) appear in BOTH train and test — data leakage!")
    else:
        print(f"\nLeakage check: PASS — no overlap between train and test.")

    # Summary totals
    total_def = sum(report["splits"][s].get("defective", 0) for s in ("train", "test"))
    total_norm = sum(report["splits"][s].get("normal", 0) for s in ("train", "test"))
    report["totals"] = {"defective": total_def, "normal": total_norm, "all": total_def + total_norm}
    print(f"\nTotal — Defective: {total_def}  Normal: {total_norm}  All: {total_def + total_norm}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "dataset_sdd2_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved: {out_path}")


if __name__ == "__main__":
    main()

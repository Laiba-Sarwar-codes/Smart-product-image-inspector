"""
Load and validate the KolektorSDD dataset.
Returns image paths, labels, and mask paths.

KolektorSDD structure (verify after download):
  kolektor_sdd/
    kos01/ ... kos50/   (each is one physical object)
      Part*.jpg          (surface image)
      Part*_label.bmp    (annotation mask: white = defect, black = background)

Run: python -m backend.scripts.prepare_dataset
"""
import os
import sys
import numpy as np
import cv2
from pathlib import Path
from dataclasses import dataclass

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd"


@dataclass
class Sample:
    image_path: Path
    mask_path: Path | None
    label: int          # 0 = normal, 1 = defective
    object_id: str      # folder name, used for group-aware splits


def load_dataset(data_dir: Path = DATA_DIR) -> list[Sample]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset not found at {data_dir}. See README for setup.")

    samples = []
    for obj_dir in sorted(data_dir.iterdir()):
        if not obj_dir.is_dir():
            continue
        images = sorted([p for p in obj_dir.iterdir()
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
                         and "_label" not in p.stem.lower()])
        for img_path in images:
            # Look for matching label file
            mask_candidates = [
                img_path.with_name(img_path.stem + "_label.bmp"),
                img_path.with_name(img_path.stem + "_label.png"),
            ]
            mask_path = next((m for m in mask_candidates if m.exists()), None)

            # Determine label: mask exists AND has non-zero pixels → defective
            label = 0
            if mask_path:
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is not None and mask.max() > 0:
                    label = 1

            samples.append(Sample(
                image_path=img_path,
                mask_path=mask_path,
                label=label,
                object_id=obj_dir.name,
            ))

    return samples


def summarize(samples: list[Sample]):
    total = len(samples)
    normal = sum(1 for s in samples if s.label == 0)
    defective = sum(1 for s in samples if s.label == 1)
    print(f"Total samples:  {total}")
    print(f"Normal:         {normal}")
    print(f"Defective:      {defective}")
    print(f"Objects (groups): {len(set(s.object_id for s in samples))}")


if __name__ == "__main__":
    try:
        samples = load_dataset()
        summarize(samples)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

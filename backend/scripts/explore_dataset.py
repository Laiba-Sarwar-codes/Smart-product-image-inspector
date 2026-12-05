"""
Explore the downloaded KolektorSDD dataset structure.
Run: python -m backend.scripts.explore_dataset
"""
import os
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "kolektor_sdd"


def main():
    if not DATA_DIR.exists():
        print(f"Dataset directory not found: {DATA_DIR}")
        print("Download KolektorSDD from https://www.vicos.si/resources/kolektorsdd/")
        print("Extract it into data/raw/kolektor_sdd/")
        sys.exit(1)

    total = normal = defective = masks = 0
    extensions = set()

    for root, dirs, files in os.walk(DATA_DIR):
        for f in files:
            path = Path(root) / f
            extensions.add(path.suffix.lower())
            if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                # KolektorSDD uses '_label' suffix for annotation masks
                if "_label" in f.lower() or "mask" in f.lower():
                    masks += 1
                else:
                    total += 1
                    # A defective image has a corresponding non-empty mask
                    # Exact detection requires reading the mask — this is an approximation
            elif path.suffix.lower() == ".bmp" and "_label" not in f.lower():
                total += 1

    print(f"Dataset root: {DATA_DIR}")
    print(f"File extensions found: {extensions}")
    print(f"Approximate image count: {total}")
    print(f"Annotation mask files: {masks}")
    print()
    print("Top-level items:")
    for item in sorted(DATA_DIR.iterdir()):
        print(f"  {item.name}  ({'dir' if item.is_dir() else 'file'})")


if __name__ == "__main__":
    main()

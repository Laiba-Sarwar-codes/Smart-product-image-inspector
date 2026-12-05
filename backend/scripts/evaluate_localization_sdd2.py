"""
Evaluate the OpenCV localization pipeline against KolektorSDD2 ground-truth masks.

SPLIT POLICY
  - All parameter inspection and development uses the TRAIN split only.
  - The official TEST split is withheld and NOT evaluated here.
  - If parameters were ever to be changed based on what this script shows,
    those experiments must stay on the train split.  Run this script with
    --split test only after the localization algorithm and all parameters are
    frozen and committed.

Usage:
  python -m backend.scripts.evaluate_localization_sdd2          # train split
  python -m backend.scripts.evaluate_localization_sdd2 --split test   # test (frozen)
  python -m backend.scripts.evaluate_localization_sdd2 --max 50       # first 50 defective
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.dip.localization import localize_defects
from backend.app.evaluation.localization_metrics import compute_all_metrics
from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split

RESULTS_DIR = ROOT / "results" / "localization_eval"
VIS_DIR = RESULTS_DIR / "visuals"


# ── helpers ───────────────────────────────────────────────────────────────────

def _binarize(mask: np.ndarray) -> np.ndarray:
    """Return uint8 mask with values strictly in {0, 255}."""
    return (mask > 0).astype(np.uint8) * 255


def _fp_pixel_rate(pred: np.ndarray, gt: np.ndarray) -> float:
    """False-positive pixel rate: FP / (total background pixels in GT)."""
    pred_bin = pred > 0
    gt_bin = gt > 0
    bg = ~gt_bin
    if bg.sum() == 0:
        return 0.0
    fp = (pred_bin & bg).sum()
    return float(fp) / float(bg.sum())


def _fn_pixel_rate(pred: np.ndarray, gt: np.ndarray) -> float:
    """False-negative pixel rate: FN / (total foreground pixels in GT)."""
    pred_bin = pred > 0
    gt_bin = gt > 0
    if gt_bin.sum() == 0:
        return 0.0
    fn = (~pred_bin & gt_bin).sum()
    return float(fn) / float(gt_bin.sum())


def run_localization(img: np.ndarray) -> np.ndarray:
    """Run existing localize_defects and return binary candidate mask."""
    result = localize_defects(img)
    return _binarize(result["candidate_mask"])


def evaluate_one(img: np.ndarray, gt_mask: np.ndarray) -> dict:
    """Return per-image metric dict (all float, keys are metric names)."""
    pred = run_localization(img)
    gt = _binarize(gt_mask)
    metrics = compute_all_metrics(pred, gt)
    metrics["fp_rate"] = _fp_pixel_rate(pred, gt)
    metrics["fn_rate"] = _fn_pixel_rate(pred, gt)
    metrics["pred_px"] = int((pred > 0).sum())
    metrics["gt_px"] = int((gt > 0).sum())
    return metrics, pred


# ── visual output ─────────────────────────────────────────────────────────────

def save_visual(img: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray,
                part_id: str, tag: str):
    """Save 4-panel comparison: original | GT | predicted | overlay."""
    # Ensure BGR colour for all panels
    if len(img.shape) == 2:
        orig = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        orig = img.copy()

    h, w = orig.shape[:2]

    def _to_bgr_mask(m, colour):
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[m > 0] = colour
        return rgb

    gt_vis = _to_bgr_mask(gt_mask, (0, 255, 0))       # green = GT
    pred_vis = _to_bgr_mask(pred_mask, (0, 0, 255))   # red = predicted

    # Overlay: green = TP, red = FP, blue = FN
    overlay = orig.copy()
    gt_bin = gt_mask > 0
    pred_bin = pred_mask > 0
    overlay[gt_bin & pred_bin] = (0, 200, 0)    # TP
    overlay[pred_bin & ~gt_bin] = (0, 0, 200)   # FP
    overlay[~pred_bin & gt_bin] = (200, 0, 0)   # FN (blue in BGR)

    panel = np.hstack([orig, gt_vis, pred_vis, overlay])
    out = VIS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{part_id}.png"), panel)


# ── main evaluation loop ──────────────────────────────────────────────────────

def evaluate(split: str, max_defective: int | None = None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_dataset_sdd2()
    split_samples = get_split(samples, split)
    defective = [s for s in split_samples if s.label == 1]
    normal = [s for s in split_samples if s.label == 0]

    if max_defective:
        defective = defective[:max_defective]

    print(f"[eval] split={split}  defective={len(defective)}  normal={len(normal)}")
    print(f"[eval] NOTE: test split is held out for parameter tuning — "
          f"{'DO NOT use these results for tuning.' if split=='test' else 'train split in use.'}")

    per_image_results = []
    visuals_saved = {"high_iou": 0, "partial": 0, "miss": 0, "fp": 0}

    # ── defective images ──────────────────────────────────────────────────────
    print("Evaluating defective images…")
    for i, s in enumerate(defective):
        img = cv2.imread(str(s.image_path))
        gt_mask = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or gt_mask is None:
            continue

        t0 = time.perf_counter()
        metrics, pred_mask = evaluate_one(img, gt_mask)
        elapsed = (time.perf_counter() - t0) * 1000

        row = {
            "part_id": s.part_id,
            "split": s.split,
            "label": "defective",
            "timing_ms": round(elapsed, 2),
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
        }
        per_image_results.append(row)

        # Save visuals (stratified sample)
        iou = metrics["iou"]
        if iou >= 0.3 and visuals_saved["high_iou"] < 5:
            save_visual(img, gt_mask, pred_mask, s.part_id, "high_iou")
            visuals_saved["high_iou"] += 1
        elif 0.05 <= iou < 0.3 and visuals_saved["partial"] < 5:
            save_visual(img, gt_mask, pred_mask, s.part_id, "partial")
            visuals_saved["partial"] += 1
        elif iou < 0.05 and visuals_saved["miss"] < 5:
            save_visual(img, gt_mask, pred_mask, s.part_id, "miss")
            visuals_saved["miss"] += 1

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(defective)} defective done")

    # ── normal images (false-positive check) ─────────────────────────────────
    print("Evaluating normal images (false-positive check)…")
    sample_normal = normal[:200]  # first 200 is enough to characterise FP behaviour
    for i, s in enumerate(sample_normal):
        img = cv2.imread(str(s.image_path))
        if img is None:
            continue

        pred_mask = run_localization(img)
        pred_px = int((pred_mask > 0).sum())
        total_px = pred_mask.size
        fp_frac = pred_px / total_px

        row = {
            "part_id": s.part_id,
            "split": s.split,
            "label": "normal",
            "timing_ms": 0,
            "iou": None,
            "dice": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "fp_rate": round(fp_frac, 6),
            "fn_rate": None,
            "pred_px": pred_px,
            "gt_px": 0,
        }
        per_image_results.append(row)

        if fp_frac > 0.05 and visuals_saved["fp"] < 5:
            gt_empty = np.zeros(img.shape[:2], dtype=np.uint8)
            save_visual(img, gt_empty, pred_mask, s.part_id, "false_positive")
            visuals_saved["fp"] += 1

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(sample_normal)} normal done")

    # ── aggregate statistics ──────────────────────────────────────────────────
    def_rows = [r for r in per_image_results if r["label"] == "defective"]
    norm_rows = [r for r in per_image_results if r["label"] == "normal"]

    def _agg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return {}
        return {
            "mean": round(float(np.mean(vals)), 6),
            "median": round(float(np.median(vals)), 6),
            "std": round(float(np.std(vals)), 6),
            "min": round(float(np.min(vals)), 6),
            "max": round(float(np.max(vals)), 6),
        }

    agg_def = {k: _agg(def_rows, k) for k in
               ("iou", "dice", "precision", "recall", "f1", "fp_rate", "fn_rate")}
    fp_on_normal = _agg(norm_rows, "fp_rate")
    fp_flag_count = sum(1 for r in norm_rows if r["fp_rate"] > 0.01)

    summary = {
        "split": split,
        "evaluation_policy": (
            "Official test set withheld for tuning. "
            "All development done on train split only."
            if split == "train"
            else "CAUTION: test split evaluated — no parameter changes allowed after this."
        ),
        "defective_evaluated": len(def_rows),
        "normal_evaluated": len(norm_rows),
        "defective_aggregate": agg_def,
        "normal_fp_aggregate": fp_on_normal,
        "normal_fp_flagged_above_1pct": fp_flag_count,
        "visuals_saved": visuals_saved,
        "visuals_dir": str(VIS_DIR),
    }

    # Print summary to stdout
    print("\n── Defective image localization (aggregate) ──────────────")
    for metric in ("iou", "dice", "precision", "recall", "f1"):
        a = agg_def[metric]
        if a:
            print(f"  {metric:12s}: mean={a['mean']:.4f}  median={a['median']:.4f}  "
                  f"std={a['std']:.4f}  min={a['min']:.4f}  max={a['max']:.4f}")
    print(f"\n── Normal image false-positive pixel rate ────────────────")
    if fp_on_normal:
        print(f"  mean={fp_on_normal['mean']:.5f}  median={fp_on_normal['median']:.5f}  "
              f"max={fp_on_normal['max']:.5f}")
    print(f"  images with FP > 1% of pixels: {fp_flag_count}/{len(norm_rows)}")

    # Save results
    out_json = RESULTS_DIR / f"localization_results_{split}.json"
    with open(out_json, "w") as f:
        json.dump({"summary": summary, "per_image": per_image_results}, f, indent=2)
    print(f"\nResults saved to {out_json}")
    return summary, per_image_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--max", type=int, default=None,
                        help="Max defective images to evaluate (None = all)")
    args = parser.parse_args()
    evaluate(args.split, args.max)

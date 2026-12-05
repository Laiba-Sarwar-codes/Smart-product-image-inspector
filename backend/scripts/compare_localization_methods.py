"""
Compare all four localization methods on KolektorSDD2 training data.

SPLIT POLICY
  Official test set: NEVER touched here.
  Development split (from train only):
    - Validation   : first 25% of defective train samples (seed-fixed order)
                     used ONLY for parameter selection
    - Dev-test     : remaining 75% used to report final development metrics
  Normal images    : first 200 normal train samples, evaluated for FP rate

Usage:
  python -m backend.scripts.compare_localization_methods
  python -m backend.scripts.compare_localization_methods --max-defective 50
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.dip.localization import localize_defects
from backend.app.dip.localization_alt import (
    localize_local_mean_deviation,
    localize_gaussian_residual,
    localize_adaptive_threshold,
)
from backend.app.evaluation.localization_metrics import compute_all_metrics
from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split

OUT_DIR  = ROOT / "results" / "localization_comparison"
VIS_DIR  = OUT_DIR / "visuals"
SEED     = 42
VAL_FRAC = 0.25           # first 25% of sorted defective train → val (param selection)


# ── metric helpers ────────────────────────────────────────────────────────────

def _binarize(m):
    return (m > 0).astype(np.uint8) * 255


def _fp_rate(pred, gt):
    pred_bin, gt_bin = pred > 0, gt > 0
    bg = ~gt_bin
    if not bg.any():
        return 0.0
    return float((pred_bin & bg).sum()) / float(bg.sum())


def _fn_rate(pred, gt):
    pred_bin, gt_bin = pred > 0, gt > 0
    if not gt_bin.any():
        return 0.0
    return float((~pred_bin & gt_bin).sum()) / float(gt_bin.sum())


def _full_metrics(pred, gt):
    m = compute_all_metrics(pred, gt)
    m["fp_rate"] = _fp_rate(pred, gt)
    m["fn_rate"] = _fn_rate(pred, gt)
    m["pred_px"] = int((pred > 0).sum())
    m["gt_px"]   = int((gt > 0).sum())
    return m


# ── methods registry ─────────────────────────────────────────────────────────

METHODS = {
    "baseline": lambda img: localize_defects(img),
    "local_mean_dev": lambda img: localize_local_mean_deviation(
        img, clip_limit=2.0, local_kernel=31, threshold_pct=95.0,
        open_k=3, close_k=7
    ),
    "gaussian_residual": lambda img: localize_gaussian_residual(
        img, clip_limit=2.0, sigma=25.0, threshold_pct=95.0,
        open_k=3, close_k=7
    ),
    "adaptive_threshold": lambda img: localize_adaptive_threshold(
        img, clip_limit=2.0, gauss_k=5, block_size=71, C=5,
        open_k=3, close_k=7
    ),
}


# ── parameter grid search on validation split ─────────────────────────────────

def _search_params(val_samples):
    """Select best parameter for each alternative method using validation split only."""
    best = {}

    # Method A: search local_kernel
    print("  [param search] Method A: local_mean_dev")
    best_f1_a, best_params_a = -1, {}
    for lk in (21, 31, 41, 61):
        for pct in (93.0, 95.0, 97.0):
            f1s = []
            for s in val_samples:
                img = cv2.imread(str(s.image_path))
                gt  = _binarize(cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE))
                res = localize_local_mean_deviation(img, local_kernel=lk, threshold_pct=pct)
                pred = _binarize(res["candidate_mask"])
                f1s.append(compute_all_metrics(pred, gt)["f1"])
            mean_f1 = float(np.mean(f1s))
            if mean_f1 > best_f1_a:
                best_f1_a = mean_f1
                best_params_a = {"local_kernel": lk, "threshold_pct": pct}
    print(f"    best params: {best_params_a}  val_F1={best_f1_a:.4f}")
    best["local_mean_dev"] = best_params_a

    # Method B: search sigma
    print("  [param search] Method B: gaussian_residual")
    best_f1_b, best_params_b = -1, {}
    for sigma in (15.0, 20.0, 25.0, 35.0):
        for pct in (93.0, 95.0, 97.0):
            f1s = []
            for s in val_samples:
                img = cv2.imread(str(s.image_path))
                gt  = _binarize(cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE))
                res = localize_gaussian_residual(img, sigma=sigma, threshold_pct=pct)
                pred = _binarize(res["candidate_mask"])
                f1s.append(compute_all_metrics(pred, gt)["f1"])
            mean_f1 = float(np.mean(f1s))
            if mean_f1 > best_f1_b:
                best_f1_b = mean_f1
                best_params_b = {"sigma": sigma, "threshold_pct": pct}
    print(f"    best params: {best_params_b}  val_F1={best_f1_b:.4f}")
    best["gaussian_residual"] = best_params_b

    # Method C: search block_size and C
    print("  [param search] Method C: adaptive_threshold")
    best_f1_c, best_params_c = -1, {}
    for bs in (51, 71, 101):
        for c_val in (3, 5, 8):
            f1s = []
            for s in val_samples:
                img = cv2.imread(str(s.image_path))
                gt  = _binarize(cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE))
                res = localize_adaptive_threshold(img, block_size=bs, C=c_val)
                pred = _binarize(res["candidate_mask"])
                f1s.append(compute_all_metrics(pred, gt)["f1"])
            mean_f1 = float(np.mean(f1s))
            if mean_f1 > best_f1_c:
                best_f1_c = mean_f1
                best_params_c = {"block_size": bs, "C": c_val}
    print(f"    best params: {best_params_c}  val_F1={best_f1_c:.4f}")
    best["adaptive_threshold"] = best_params_c

    return best


# ── visual output ─────────────────────────────────────────────────────────────

def _save_visual(img, gt_mask, pred_mask, method_name, part_id, tag):
    if len(img.shape) == 2:
        orig = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        orig = img.copy()
    h, w = orig.shape[:2]
    gt_vis   = np.zeros((h, w, 3), dtype=np.uint8)
    pred_vis = np.zeros((h, w, 3), dtype=np.uint8)
    gt_vis[gt_mask > 0]   = (0, 255, 0)
    pred_vis[pred_mask > 0] = (0, 0, 255)
    overlay = orig.copy()
    gt_bin, pred_bin = gt_mask > 0, pred_mask > 0
    overlay[gt_bin & pred_bin]  = (0, 200, 0)   # TP
    overlay[pred_bin & ~gt_bin] = (0, 0, 200)   # FP
    overlay[~pred_bin & gt_bin] = (200, 0, 0)   # FN
    panel = np.hstack([orig, gt_vis, pred_vis, overlay])
    out = VIS_DIR / method_name / tag
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{part_id}.png"), panel)


# ── evaluation loop ───────────────────────────────────────────────────────────

def _agg(vals):
    if not vals:
        return {}
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "std": float(a.std()), "min": float(a.min()), "max": float(a.max())}


def evaluate_method(name, fn, dev_samples, normal_samples, vis_quota=5):
    """Run one method on dev and normal samples; return per-image results + aggregate."""
    per_image = []
    vis_counts = {"high_iou": 0, "partial": 0, "miss": 0}

    for s in dev_samples:
        img = cv2.imread(str(s.image_path))
        gt_raw = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or gt_raw is None:
            continue
        gt = _binarize(gt_raw)
        t0 = time.perf_counter()
        res = fn(img)
        pred = _binarize(res["candidate_mask"])
        ms = (time.perf_counter() - t0) * 1000
        m = _full_metrics(pred, gt)
        per_image.append({"part_id": s.part_id, "label": "defective",
                          "timing_ms": round(ms, 2),
                          **{k: round(v, 6) if isinstance(v, float) else v
                             for k, v in m.items()}})
        # visuals
        iou = m["iou"]
        if iou >= 0.3 and vis_counts["high_iou"] < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "high_iou")
            vis_counts["high_iou"] += 1
        elif 0.05 <= iou < 0.3 and vis_counts["partial"] < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "partial")
            vis_counts["partial"] += 1
        elif iou < 0.05 and vis_counts["miss"] < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "miss")
            vis_counts["miss"] += 1

    # Normal images FP check
    fp_rows = []
    fp_vis_count = 0
    for s in normal_samples:
        img = cv2.imread(str(s.image_path))
        gt_raw = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        gt = _binarize(gt_raw) if gt_raw is not None else np.zeros(img.shape[:2], np.uint8)
        res = fn(img)
        pred = _binarize(res["candidate_mask"])
        fp = _fp_rate(pred, gt)
        pred_px = int((pred > 0).sum())
        fp_rows.append({"part_id": s.part_id, "fp_rate": round(fp, 6), "pred_px": pred_px})
        if fp > 0.05 and fp_vis_count < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "false_positive")
            fp_vis_count += 1

    keys = ("iou", "dice", "precision", "recall", "f1", "fp_rate", "fn_rate")
    agg_def = {k: _agg([r[k] for r in per_image]) for k in keys}
    agg_fp  = _agg([r["fp_rate"] for r in fp_rows])
    fp_flagged = sum(1 for r in fp_rows if r["fp_rate"] > 0.01)

    return {
        "method": name,
        "defective_aggregate": agg_def,
        "normal_fp_aggregate": agg_fp,
        "normal_fp_flagged_above_1pct": fp_flagged,
        "normal_checked": len(fp_rows),
        "defective_evaluated": len(per_image),
        "visuals_saved": vis_counts,
        "per_image_defective": per_image,
        "per_image_normal_fp": fp_rows,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def compare(max_defective=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    samples  = load_dataset_sdd2()
    train    = get_split(samples, "train")
    defective = sorted([s for s in train if s.label == 1], key=lambda s: s.part_id)
    normal    = sorted([s for s in train if s.label == 0], key=lambda s: s.part_id)

    n_val = max(1, int(len(defective) * VAL_FRAC))
    val_samples = defective[:n_val]
    dev_samples = defective[n_val:]
    if max_defective:
        dev_samples = dev_samples[:max_defective]

    normal_samples = normal[:200]

    print(f"[compare] defective: {len(defective)} total, "
          f"{len(val_samples)} val, {len(dev_samples)} dev-test")
    print(f"[compare] normal checked: {len(normal_samples)}")
    print(f"[compare] Official test set: NOT touched\n")

    # Parameter selection on val_samples
    print("── Parameter selection (val split only) ────────────────────")
    best_params = _search_params(val_samples)

    # Update method registry with tuned params
    tuned_methods = {
        "baseline": METHODS["baseline"],
        "local_mean_dev": lambda img, p=best_params["local_mean_dev"]: localize_local_mean_deviation(img, **p),
        "gaussian_residual": lambda img, p=best_params["gaussian_residual"]: localize_gaussian_residual(img, **p),
        "adaptive_threshold": lambda img, p=best_params["adaptive_threshold"]: localize_adaptive_threshold(img, **p),
    }

    # Evaluate all methods on dev-test samples
    print("\n── Dev-test evaluation ─────────────────────────────────────")
    all_results = {}
    for name, fn in tuned_methods.items():
        print(f"  Evaluating {name} on {len(dev_samples)} defective + {len(normal_samples)} normal…")
        result = evaluate_method(name, fn, dev_samples, normal_samples)
        all_results[name] = result
        a = result["defective_aggregate"]
        print(f"    IoU={a['iou']['mean']:.4f}  Prec={a['precision']['mean']:.4f}  "
              f"Rec={a['recall']['mean']:.4f}  F1={a['f1']['mean']:.4f}  "
              f"FP_px_rate={a['fp_rate']['mean']:.4f}")

    # Select best method by F1 (not recall alone)
    candidate_names = [k for k in all_results if k != "baseline"]
    best_name = max(candidate_names,
                    key=lambda k: all_results[k]["defective_aggregate"]["f1"]["mean"])
    best_f1   = all_results[best_name]["defective_aggregate"]["f1"]["mean"]
    base_f1   = all_results["baseline"]["defective_aggregate"]["f1"]["mean"]
    improved  = best_f1 > base_f1 * 1.05  # at least 5% relative improvement

    print(f"\n── Selection ───────────────────────────────────────────────")
    print(f"  Baseline F1: {base_f1:.4f}")
    print(f"  Best alternative ({best_name}) F1: {best_f1:.4f}")
    if improved:
        print(f"  → {best_name} selected (meaningful improvement over baseline)")
    else:
        print(f"  → No alternative shows ≥5% F1 improvement; baseline remains default")

    # Save results
    output = {
        "split_policy": {
            "test_set": "untouched",
            "val_samples": n_val,
            "dev_test_samples": len(dev_samples),
            "val_fraction": VAL_FRAC,
        },
        "best_params": best_params,
        "best_method": best_name if improved else "baseline",
        "baseline_f1": base_f1,
        "best_alternative_f1": best_f1,
        "meaningful_improvement": improved,
        "methods": {k: {kk: vv for kk, vv in v.items()
                        if kk != "per_image_defective" and kk != "per_image_normal_fp"}
                    for k, v in all_results.items()},
        "per_image": {k: {"defective": v["per_image_defective"],
                          "normal_fp": v["per_image_normal_fp"]}
                      for k, v in all_results.items()},
    }
    out_path = OUT_DIR / "comparison_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-defective", type=int, default=None)
    args = parser.parse_args()
    compare(args.max_defective)

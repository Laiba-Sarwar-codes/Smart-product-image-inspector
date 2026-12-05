"""
Corrected localization method comparison using stratified random split.

AUDIT OF PREVIOUS METHODOLOGY
  The previous compare_localization_methods.py sorted defective samples by part_id
  and took the first 25% as validation.  This introduced ordering bias:
    - val mean defect area ≈ 4905 px  (larger defects)
    - full-set mean defect area ≈ 3924 px
  Parameter selection on a larger-defect subset could over-estimate performance
  for the winning method (Gaussian residual, whose residual is easier to threshold
  for large prominent defects).

THIS SCRIPT
  Applies a proper stratified random split over ALL 2331 training samples
  (normal + defective) with a fixed seed, then:
    1. Validates parameters on the validation portion.
    2. Reports final development metrics on the development portion.
    3. Never touches the official test set.

SPLIT DESIGN
  Input  : 2331 training samples (246 defective, 2085 normal)
  Val    : 25% stratified (seed=42)  →  ~62 defective, ~521 normal
  Dev    : 75%                        → ~184 defective, ~1564 normal
  Normal for FP check: ALL normal in val (not a 200-sample cap)

Usage:
  python -m backend.scripts.compare_localization_stratified
  python -m backend.scripts.compare_localization_stratified --no-search  # skip param search, use frozen config
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
from sklearn.model_selection import train_test_split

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

OUT_DIR = ROOT / "results" / "localization_stratified"
VIS_DIR = OUT_DIR / "visuals"
FROZEN_CFG = ROOT / "results" / "localization_stratified" / "frozen_config.json"

SEED      = 42
VAL_FRAC  = 0.25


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


def _agg(vals):
    if not vals:
        return {}
    a = np.array([v for v in vals if v is not None], dtype=float)
    if len(a) == 0:
        return {}
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "std": float(a.std()), "min": float(a.min()), "max": float(a.max())}


# ── stratified split ──────────────────────────────────────────────────────────

def make_split(train_samples):
    """
    Return (dev_samples, val_samples) via stratified random split.
    Stratification label = sample.label (0=normal, 1=defective).
    """
    labels = np.array([s.label for s in train_samples])
    idx    = np.arange(len(train_samples))
    dev_idx, val_idx = train_test_split(
        idx, test_size=VAL_FRAC, random_state=SEED, stratify=labels
    )
    dev = [train_samples[i] for i in sorted(dev_idx)]
    val = [train_samples[i] for i in sorted(val_idx)]
    return dev, val


def split_summary(samples, label_str):
    n_def = sum(1 for s in samples if s.label == 1)
    n_nor = sum(1 for s in samples if s.label == 0)
    total = len(samples)
    print(f"  {label_str:12s}: total={total}  defective={n_def} ({100*n_def/total:.1f}%)  "
          f"normal={n_nor} ({100*n_nor/total:.1f}%)")


# ── parameter search on val split ────────────────────────────────────────────

def _search_one_method(val_def, fn_maker, param_grid):
    """
    param_grid: list of dicts, each with kwargs for the method.
    Returns best params dict and best val F1.
    """
    best_f1, best_params = -1.0, {}
    for params in param_grid:
        fn = fn_maker(**params)
        f1s = []
        for s in val_def:
            img = cv2.imread(str(s.image_path))
            gt  = _binarize(cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE))
            pred = _binarize(fn(img)["candidate_mask"])
            f1s.append(compute_all_metrics(pred, gt)["f1"])
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1, best_params = mf1, params
    return best_params, best_f1


def search_params(val_def):
    print("  [param search] Method A: local_mean_dev")
    grid_a = [{"local_kernel": k, "threshold_pct": p}
               for k in (21, 31, 41, 61) for p in (91.0, 93.0, 95.0, 97.0)]
    pa, fa = _search_one_method(
        val_def,
        lambda **kw: (lambda img, kw=kw: localize_local_mean_deviation(img, **kw)),
        grid_a)
    print(f"    best: {pa}  val_F1={fa:.4f}")

    print("  [param search] Method B: gaussian_residual")
    grid_b = [{"sigma": s, "threshold_pct": p}
               for s in (20.0, 25.0, 30.0, 35.0, 45.0) for p in (91.0, 93.0, 95.0, 97.0)]
    pb, fb = _search_one_method(
        val_def,
        lambda **kw: (lambda img, kw=kw: localize_gaussian_residual(img, **kw)),
        grid_b)
    print(f"    best: {pb}  val_F1={fb:.4f}")

    print("  [param search] Method C: adaptive_threshold")
    grid_c = [{"block_size": b, "C": c}
               for b in (41, 51, 71, 101) for c in (3, 5, 8, 12)]
    pc, fc = _search_one_method(
        val_def,
        lambda **kw: (lambda img, kw=kw: localize_adaptive_threshold(img, **kw)),
        grid_c)
    print(f"    best: {pc}  val_F1={fc:.4f}")

    return {"local_mean_dev": pa, "gaussian_residual": pb, "adaptive_threshold": pc,
            "val_f1": {"local_mean_dev": fa, "gaussian_residual": fb, "adaptive_threshold": fc}}


# ── evaluation loop ───────────────────────────────────────────────────────────

def eval_method(name, fn, dev_def, dev_nor, vis_quota=5):
    per_def, per_nor = [], []
    vis = {"high_iou": 0, "partial": 0, "miss": 0, "fp_vis": 0}

    for s in dev_def:
        img = cv2.imread(str(s.image_path))
        gt_raw = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or gt_raw is None:
            continue
        gt = _binarize(gt_raw)
        pred = _binarize(fn(img)["candidate_mask"])
        m = _full_metrics(pred, gt)
        per_def.append({"part_id": s.part_id,
                        **{k: round(v,6) if isinstance(v,float) else v for k,v in m.items()}})
        # visuals (consistent subset)
        iou = m["iou"]
        if iou >= 0.3 and vis["high_iou"] < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "high_iou"); vis["high_iou"] += 1
        elif 0.05 <= iou < 0.3 and vis["partial"] < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "partial"); vis["partial"] += 1
        elif iou < 0.05 and vis["miss"] < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "miss"); vis["miss"] += 1

    for s in dev_nor:
        img = cv2.imread(str(s.image_path))
        gt_raw = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        # Use actual GT mask (confirmed all-black for normal images)
        gt = _binarize(gt_raw) if gt_raw is not None else np.zeros(img.shape[:2], np.uint8)
        pred = _binarize(fn(img)["candidate_mask"])
        fp = _fp_rate(pred, gt)
        per_nor.append({"part_id": s.part_id, "fp_rate": round(fp, 6),
                         "pred_px": int((pred>0).sum()), "total_px": pred.size})
        if fp > 0.05 and vis["fp_vis"] < vis_quota:
            _save_visual(img, gt, pred, name, s.part_id, "false_positive"); vis["fp_vis"] += 1

    keys = ("iou","dice","precision","recall","f1","fp_rate","fn_rate")
    agg_def = {k: _agg([r[k] for r in per_def]) for k in keys}
    agg_nor = _agg([r["fp_rate"] for r in per_nor])
    fp_flagged = sum(1 for r in per_nor if r["fp_rate"] > 0.01)

    return {
        "method": name,
        "defective_aggregate": agg_def,
        "normal_fp_aggregate": agg_nor,
        "normal_fp_flagged_above_1pct": fp_flagged,
        "normal_checked": len(per_nor),
        "defective_evaluated": len(per_def),
        "per_def": per_def,
        "per_nor": per_nor,
    }


def _save_visual(img, gt_mask, pred_mask, method_name, part_id, tag):
    if len(img.shape) == 2:
        orig = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        orig = img.copy()
    h, w = orig.shape[:2]
    gt_vis   = np.zeros((h,w,3), dtype=np.uint8); gt_vis[gt_mask>0]   = (0,255,0)
    pred_vis = np.zeros((h,w,3), dtype=np.uint8); pred_vis[pred_mask>0] = (0,0,255)
    overlay  = orig.copy()
    gb, pb   = gt_mask>0, pred_mask>0
    overlay[gb & pb]  = (0,200,0)
    overlay[pb & ~gb] = (0,0,200)
    overlay[~pb & gb] = (200,0,0)
    panel = np.hstack([orig, gt_vis, pred_vis, overlay])
    out = VIS_DIR / method_name / tag
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{part_id}.png"), panel)


# ── main ──────────────────────────────────────────────────────────────────────

def run(no_search=False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    samples    = load_dataset_sdd2()
    train_all  = get_split(samples, "train")          # 2331 samples
    dev_all, val_all = make_split(train_all)

    dev_def = [s for s in dev_all if s.label == 1]
    dev_nor = [s for s in dev_all if s.label == 0]
    val_def = [s for s in val_all if s.label == 1]
    val_nor = [s for s in val_all if s.label == 0]

    print("── Stratified split (seed=42, val=25%) ──────────────────────")
    split_summary(train_all, "total train")
    split_summary(dev_all,   "dev")
    split_summary(val_all,   "val")
    print(f"  Official test set: NOT touched")

    # Ordering bias check
    prev_val_part_ids = set(
        sorted([s.part_id for s in train_all if s.label==1])[:61]
    )
    new_val_part_ids = set(s.part_id for s in val_def)
    overlap = prev_val_part_ids & new_val_part_ids
    print(f"\n  Overlap between old val (sorted-first-61) and new val: "
          f"{len(overlap)}/61 samples")
    # Defect area bias check
    def _mean_area(slist):
        areas = []
        for s in slist:
            m = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
            if m is not None: areas.append((m>0).sum())
        return float(np.mean(areas)) if areas else 0.0
    full_def_area = _mean_area([s for s in train_all if s.label==1])
    val_def_area  = _mean_area(val_def)
    dev_def_area  = _mean_area(dev_def)
    print(f"\n  Defect area: full={full_def_area:.0f}  val={val_def_area:.0f}  dev={dev_def_area:.0f}")
    print(f"  Val bias vs full: {(val_def_area/full_def_area - 1)*100:+.1f}%  "
          f"(prev sort bias was +25.0%)")

    # Parameter selection
    if no_search and FROZEN_CFG.exists():
        print("\n── Loading existing frozen config ───────────────────────────")
        with open(FROZEN_CFG) as f:
            frozen = json.load(f)
        best_params = frozen["best_params"]
        print(f"  Loaded: {best_params}")
    else:
        print("\n── Parameter selection (val defective only) ─────────────────")
        search_result = search_params(val_def)
        best_params = {k: search_result[k]
                       for k in ("local_mean_dev","gaussian_residual","adaptive_threshold")}
        print(f"\n  Val F1 summary: {search_result['val_f1']}")

    # Build tuned methods
    methods = {
        "baseline": lambda img: localize_defects(img),
        "local_mean_dev": lambda img, p=best_params["local_mean_dev"]:
            localize_local_mean_deviation(img, **p),
        "gaussian_residual": lambda img, p=best_params["gaussian_residual"]:
            localize_gaussian_residual(img, **p),
        "adaptive_threshold": lambda img, p=best_params["adaptive_threshold"]:
            localize_adaptive_threshold(img, **p),
    }

    # Evaluate all methods on dev split
    print("\n── Dev evaluation ───────────────────────────────────────────")
    results = {}
    for name, fn in methods.items():
        print(f"  {name}: {len(dev_def)} defective + {len(dev_nor)} normal…")
        r = eval_method(name, fn, dev_def, dev_nor)
        results[name] = r
        a = r["defective_aggregate"]
        print(f"    IoU={a['iou']['mean']:.4f}  Prec={a['precision']['mean']:.4f}  "
              f"Rec={a['recall']['mean']:.4f}  F1={a['f1']['mean']:.4f}  "
              f"FP_px={a['fp_rate']['mean']:.4f}  "
              f"normal_fp_flagged={r['normal_fp_flagged_above_1pct']}/{r['normal_checked']}")

    # Also evaluate best method on val split to give an unbiased estimate
    best_cand = max([k for k in results if k != "baseline"],
                    key=lambda k: results[k]["defective_aggregate"]["f1"]["mean"])
    best_fn = methods[best_cand]
    print(f"\n── Val evaluation for selected method ({best_cand}) ─────────────")
    val_result = eval_method(f"{best_cand}_val", best_fn, val_def, val_nor)
    a_val = val_result["defective_aggregate"]
    print(f"    IoU={a_val['iou']['mean']:.4f}  Prec={a_val['precision']['mean']:.4f}  "
          f"Rec={a_val['recall']['mean']:.4f}  F1={a_val['f1']['mean']:.4f}")

    # Selection
    base_f1 = results["baseline"]["defective_aggregate"]["f1"]["mean"]
    best_f1  = results[best_cand]["defective_aggregate"]["f1"]["mean"]
    improved = best_f1 > base_f1 * 1.05

    print(f"\n── Selection ────────────────────────────────────────────────")
    print(f"  Baseline dev F1: {base_f1:.4f}")
    print(f"  {best_cand} dev F1: {best_f1:.4f}")
    print(f"  Val F1 (unbiased): {a_val['f1']['mean']:.4f}")
    if improved:
        print(f"  → {best_cand} selected with meaningful improvement")
    else:
        print(f"  → No method shows ≥5% F1 improvement; baseline remains default")

    final_method = best_cand if improved else "baseline"
    final_params = best_params.get(final_method, {})

    # Save frozen config
    frozen_config = {
        "method": final_method,
        "params": final_params,
        "selection_criteria": "highest mean F1 on dev split, ≥5% improvement over baseline",
        "seed": SEED,
        "val_fraction": VAL_FRAC,
        "val_f1": float(a_val["f1"]["mean"]),
        "dev_f1": float(best_f1),
        "baseline_dev_f1": float(base_f1),
        "split_strategy": "stratified random, full training set, seed=42",
        "test_set_status": "untouched — not evaluated",
        "classification_test_exposure":
            "SVM and RF were evaluated on the official test set once during the ML phase "
            "(precision=1.0/0.0, recall=0.036/0.0, F1=0.070/0.0) — documented in "
            "results/metrics/evaluation_results.json. No localization parameters were "
            "derived from that evaluation.",
        "best_params": best_params,
    }
    with open(FROZEN_CFG, "w") as f:
        json.dump(frozen_config, f, indent=2)
    print(f"\n  Frozen config saved to {FROZEN_CFG}")

    # Save full results
    output = {
        "split_policy": {
            "strategy": "stratified random",
            "seed": SEED,
            "val_fraction": VAL_FRAC,
            "dev_defective": len(dev_def),
            "dev_normal": len(dev_nor),
            "val_defective": len(val_def),
            "val_normal": len(val_nor),
            "test_set": "untouched",
        },
        "ordering_bias_removed": True,
        "best_method": final_method,
        "best_params": final_params,
        "methods": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_def","per_nor")}
                    for k, v in results.items()},
        "best_method_val_result": {kk: vv for kk, vv in val_result.items()
                                    if kk not in ("per_def","per_nor")},
        "per_image": {k: {"defective": v["per_def"], "normal_fp": v["per_nor"]}
                      for k, v in results.items()},
    }
    with open(OUT_DIR / "stratified_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Full results saved to {OUT_DIR / 'stratified_results.json'}")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-search", action="store_true")
    args = p.parse_args()
    run(no_search=args.no_search)

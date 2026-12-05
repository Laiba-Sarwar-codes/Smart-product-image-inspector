"""
Final held-out test evaluation.

USAGE
  python -m backend.scripts.final_evaluation

STATUS
  NOT YET EXECUTED.  Run only after the localization configuration is frozen
  and no further parameter changes are planned.

PRIOR TEST-SET EXPOSURE
  The official KolektorSDD2 test split (1004 images) was used ONCE during the
  ML classification phase to report SVM and Random Forest metrics:
    SVM:  accuracy=0.894, precision=1.000, recall=0.036, F1=0.070
    RF:   accuracy=0.890, precision=0.000, recall=0.000, F1=0.000
  Those results are stored in results/metrics/evaluation_results.json.
  No localization parameters were derived from that evaluation.
  This script will evaluate the SAME test split for localization performance.
  Since the test set was previously seen for classification, there is a risk of
  indirect leakage (e.g. if classification results influenced the choice of
  localization method). This was NOT the case: localization parameter selection
  used ONLY training-split validation data.  But this limitation is documented.

WHAT THIS SCRIPT EVALUATES
  1. Classification metrics: re-read from frozen evaluation_results.json
  2. Localization (independent of classifier): run frozen localization on
     all 1004 test images using their GT masks
  3. Normal-image false-positive behavior on the 894 normal test images
  4. End-to-end: how many defective test images are (a) correctly classified,
     (b) have localization run, (c) have IoU > 0.1
  5. Timing: wall-clock ms per image for the full pipeline

FROZEN CONFIGURATION
  Loaded from results/localization_stratified/frozen_config.json
  Method: gaussian_residual
  Params: sigma=45.0, threshold_pct=95.0
"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.dip.localization_alt import localize_gaussian_residual
from backend.app.evaluation.localization_metrics import compute_all_metrics
from backend.app.features.hog_extractor import extract_hog_features
from backend.app.models.predictor import load_models, predict
from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split

FROZEN_CFG  = ROOT / "results" / "localization_stratified" / "frozen_config.json"
OUT_DIR     = ROOT / "results" / "final_evaluation"
CLS_RESULTS = ROOT / "results" / "metrics" / "evaluation_results.json"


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
    return m


def _agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {}
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "std": float(a.std()), "min": float(a.min()), "max": float(a.max())}


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen config
    if not FROZEN_CFG.exists():
        print("ERROR: frozen_config.json not found — run compare_localization_stratified.py first.")
        sys.exit(1)
    with open(FROZEN_CFG) as f:
        frozen = json.load(f)
    method_name = frozen["method"]
    params      = frozen["params"]
    print(f"Frozen method: {method_name}  params: {params}")
    print(f"Prior test-set exposure: classification metrics only (documented in frozen_config.json)")

    # Localization function
    def loc_fn(img):
        return localize_gaussian_residual(img, **params)

    # Load models
    load_models()

    # Load test split
    samples  = load_dataset_sdd2()
    test_all = get_split(samples, "test")
    test_def = [s for s in test_all if s.label == 1]
    test_nor = [s for s in test_all if s.label == 0]
    print(f"Test set: {len(test_all)} total, {len(test_def)} defective, {len(test_nor)} normal")

    # ── 1. Classification metrics (re-read from frozen JSON) ─────────────────
    cls_metrics = None
    if CLS_RESULTS.exists():
        with open(CLS_RESULTS) as f:
            cls_metrics = json.load(f)
        svm = cls_metrics["svm"]
        rf  = cls_metrics["random_forest"]
        print(f"\nClassification (from frozen ML evaluation):")
        print(f"  SVM:  acc={svm['accuracy']:.4f}  prec={svm['precision']:.4f}  "
              f"rec={svm['recall']:.4f}  F1={svm['f1_score']:.4f}")
        print(f"  RF:   acc={rf['accuracy']:.4f}   prec={rf['precision']:.4f}  "
              f"rec={rf['recall']:.4f}  F1={rf['f1_score']:.4f}")

    # ── 2. Localization (independent of classifier) ────────────────────────
    print("\nLocalization (independent, all defective test images)…")
    loc_per_def = []
    for s in test_def:
        img    = cv2.imread(str(s.image_path))
        gt_raw = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or gt_raw is None:
            continue
        gt   = _binarize(gt_raw)
        t0   = time.perf_counter()
        pred = _binarize(loc_fn(img)["candidate_mask"])
        ms   = (time.perf_counter() - t0) * 1000
        m    = _full_metrics(pred, gt)
        loc_per_def.append({"part_id": s.part_id, "timing_ms": round(ms, 2),
                             **{k: round(v,6) if isinstance(v,float) else v for k,v in m.items()}})

    loc_agg = {k: _agg([r[k] for r in loc_per_def])
               for k in ("iou","dice","precision","recall","f1","fp_rate","fn_rate")}
    print("  Defective localization:")
    for k in ("iou","precision","recall","f1","fp_rate"):
        a = loc_agg[k]
        if a:
            print(f"    {k:12s}: mean={a['mean']:.4f}  median={a['median']:.4f}")

    # ── 3. Normal-image FP check ────────────────────────────────────────────
    print("\nNormal-image FP check…")
    fp_rates_nor = []
    for s in test_nor:
        img    = cv2.imread(str(s.image_path))
        gt_raw = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        gt   = _binarize(gt_raw) if gt_raw is not None else np.zeros(img.shape[:2], np.uint8)
        pred = _binarize(loc_fn(img)["candidate_mask"])
        fp_rates_nor.append(_fp_rate(pred, gt))
    fp_nor_agg    = _agg(fp_rates_nor)
    fp_nor_flagged = sum(1 for r in fp_rates_nor if r > 0.01)
    print(f"  FP rate: mean={fp_nor_agg['mean']:.5f}  max={fp_nor_agg['max']:.5f}")
    print(f"  Images with FP>1%: {fp_nor_flagged}/{len(fp_rates_nor)}")

    # ── 4. End-to-end pipeline ──────────────────────────────────────────────
    print("\nEnd-to-end pipeline (classifier → localization)…")
    e2e = []
    timings = []
    for s in test_def:
        img    = cv2.imread(str(s.image_path))
        gt_raw = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or gt_raw is None:
            continue
        gt = _binarize(gt_raw)

        t0   = time.perf_counter()
        feat = extract_hog_features(img)
        cls  = predict(feat, model="both")
        classified_defective = cls["final_classification"] == "defective"
        if classified_defective:
            pred = _binarize(loc_fn(img)["candidate_mask"])
            loc_metrics = _full_metrics(pred, gt)
        else:
            loc_metrics = None
        total_ms = (time.perf_counter() - t0) * 1000
        timings.append(total_ms)

        e2e.append({
            "part_id": s.part_id,
            "classified_defective": classified_defective,
            "localization_run": classified_defective,
            "iou": round(loc_metrics["iou"], 6) if loc_metrics else None,
            "f1": round(loc_metrics["f1"], 6) if loc_metrics else None,
            "timing_ms": round(total_ms, 2),
        })

    cls_tp = sum(1 for r in e2e if r["classified_defective"])
    loc_good = sum(1 for r in e2e if r.get("iou") is not None and r["iou"] > 0.1)
    print(f"  Defective images: {len(e2e)} total")
    print(f"  Classified as defective (reached localization): {cls_tp} ({100*cls_tp/max(1,len(e2e)):.1f}%)")
    print(f"  Among those with localization: IoU>0.1 = {loc_good}")
    print(f"  End-to-end effective recall: {cls_tp}/{len(e2e)} × localization = "
          f"{cls_tp} / {len(e2e)} = {cls_tp/max(1,len(e2e)):.3f}")
    print(f"  Mean pipeline timing (defective): {np.mean(timings):.1f} ms")

    # ── Save results ────────────────────────────────────────────────────────
    output = {
        "frozen_method": method_name,
        "frozen_params": params,
        "prior_test_exposure": frozen.get("classification_test_exposure"),
        "test_split": {
            "total": len(test_all),
            "defective": len(test_def),
            "normal": len(test_nor),
        },
        "classification_metrics": {
            "svm": {k: cls_metrics["svm"][k]
                    for k in ("accuracy","precision","recall","f1_score","defective_recall")}
            if cls_metrics else None,
            "rf": {k: cls_metrics["random_forest"][k]
                   for k in ("accuracy","precision","recall","f1_score","defective_recall")}
            if cls_metrics else None,
        },
        "localization_independent": {
            "aggregate": loc_agg,
            "per_image": loc_per_def,
        },
        "normal_fp": {
            "aggregate": fp_nor_agg,
            "flagged_above_1pct": fp_nor_flagged,
            "total_checked": len(fp_rates_nor),
        },
        "end_to_end": {
            "defective_total": len(e2e),
            "classified_defective": cls_tp,
            "localization_reach_rate": cls_tp / max(1, len(e2e)),
            "loc_iou_above_0_1": loc_good,
            "mean_pipeline_ms": float(np.mean(timings)) if timings else None,
            "per_image": e2e,
        },
    }
    out_path = OUT_DIR / "final_test_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")
    return output


if __name__ == "__main__":
    run()

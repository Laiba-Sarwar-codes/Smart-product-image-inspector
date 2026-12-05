import json
from pathlib import Path
from fastapi import APIRouter, HTTPException
from ..schemas.responses import (MetricsResponse, ClassificationMetrics, LocalizationMetrics,
    DatasetInfo, LocalizationComparison, MethodMetrics, ImprovedSVMMetrics)

router = APIRouter()

METRICS_PATH    = Path(__file__).parent.parent.parent.parent / "results" / "metrics" / "evaluation_results.json"
LOC_PATH        = Path(__file__).parent.parent.parent.parent / "results" / "localization_eval" / "localization_results_train.json"
CMP_PATH        = Path(__file__).parent.parent.parent.parent / "results" / "localization_comparison" / "comparison_results.json"
IMPROVED_META   = Path(__file__).parent.parent.parent.parent / "saved_models" / "svm_improved_metadata.json"


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(
            503,
            "Evaluation results not found. Train models and run evaluation first "
            "(python -m backend.scripts.train_models)."
        )
    with open(METRICS_PATH) as f:
        data = json.load(f)

    def parse_cls(d: dict) -> ClassificationMetrics:
        return ClassificationMetrics(
            accuracy=d["accuracy"],
            precision=d["precision"],
            recall=d["recall"],
            f1_score=d["f1_score"],
            confusion_matrix=d["confusion_matrix"],
            report=d.get("report", ""),
            defective_recall=d.get("defective_recall", d["recall"]),
            roc_auc=d.get("roc_auc"),
            pr_auc=d.get("pr_auc"),
        )

    # Improved SVM — load from model metadata if available
    improved_svm = None
    if IMPROVED_META.exists():
        with open(IMPROVED_META) as f:
            im = json.load(f)
        tm = im.get("test_metrics", {})
        oof = im.get("oof_metrics", {})
        if tm and oof:
            improved_svm = ImprovedSVMMetrics(
                accuracy=tm["accuracy"],
                precision=tm["precision"],
                recall=tm["recall"],
                f1_score=tm["f1"],
                confusion_matrix=tm["confusion_matrix"],
                fp_rate=tm["fp_rate"],
                roc_auc=tm["roc_auc"],
                pr_auc=tm["pr_auc"],
                decision_threshold=tm["threshold_used"],
                oof_f1=oof["f1"],
                oof_precision=oof["precision"],
                oof_recall=oof["recall"],
                prior_test_exposure=tm.get("prior_exposure", ""),
            )

    loc = None
    if "localization" in data:
        ld = data["localization"]
        loc = LocalizationMetrics(
            mean_iou=ld["mean_iou"],
            mean_dice=ld["mean_dice"],
            evaluated_samples=ld["evaluated_samples"],
        )
    if loc is None and LOC_PATH.exists():
        with open(LOC_PATH) as _f:
            _loc = json.load(_f)["summary"]
        _da = _loc.get("defective_aggregate", {})
        loc = LocalizationMetrics(
            mean_iou=_da.get("iou", {}).get("mean", 0.0),
            mean_dice=_da.get("dice", {}).get("mean", 0.0),
            mean_precision=_da.get("precision", {}).get("mean"),
            mean_recall=_da.get("recall", {}).get("mean"),
            mean_f1=_da.get("f1", {}).get("mean"),
            mean_fp_rate=_da.get("fp_rate", {}).get("mean"),
            mean_fn_rate=_da.get("fn_rate", {}).get("mean"),
            median_iou=_da.get("iou", {}).get("median"),
            median_dice=_da.get("dice", {}).get("median"),
            evaluated_samples=_loc.get("defective_evaluated", 0),
            defective_samples=_loc.get("defective_evaluated"),
            normal_samples_checked=_loc.get("normal_evaluated"),
            normal_fp_flagged=_loc.get("normal_fp_flagged_above_1pct"),
            evaluation_split=_loc.get("split"),
        )

    di = None
    if "dataset_info" in data:
        d = data["dataset_info"]
        di = DatasetInfo(
            name=d.get("name", "KolektorSDD2"),
            train_total=d.get("train_total", 0),
            train_defective=d.get("train_defective", 0),
            train_normal=d.get("train_normal", 0),
            test_total=d.get("test_total", 0),
            test_defective=d.get("test_defective", 0),
            test_normal=d.get("test_normal", 0),
            val_total=d.get("val_total"),
            val_defective=d.get("val_defective"),
        )

    cmp = None
    if CMP_PATH.exists():
        with open(CMP_PATH) as _f:
            _cmp = json.load(_f)
        def _mm(name):
            m = _cmp["methods"].get(name)
            if not m:
                return None
            a = m["defective_aggregate"]
            return MethodMetrics(
                mean_iou=a["iou"]["mean"],
                mean_dice=a["dice"]["mean"],
                mean_precision=a["precision"]["mean"],
                mean_recall=a["recall"]["mean"],
                mean_f1=a["f1"]["mean"],
                mean_fp_rate=a["fp_rate"]["mean"],
                median_iou=a["iou"]["median"],
                median_f1=a["f1"]["median"],
                evaluated_samples=m["defective_evaluated"],
            )
        fp_flagged = {
            k: {"flagged": _cmp["methods"][k]["normal_fp_flagged_above_1pct"],
                "checked": _cmp["methods"][k]["normal_checked"]}
            for k in _cmp["methods"]
        }
        cmp = LocalizationComparison(
            baseline=_mm("baseline"),
            local_mean_dev=_mm("local_mean_dev"),
            gaussian_residual=_mm("gaussian_residual"),
            adaptive_threshold=_mm("adaptive_threshold"),
            best_method=_cmp.get("best_method"),
            normal_fp_flagged=fp_flagged,
            split_policy=_cmp.get("split_policy", {}).get("test_set"),
        )

    return MetricsResponse(
        svm=parse_cls(data["svm"]),
        random_forest=parse_cls(data["random_forest"]),
        improved_svm=improved_svm,
        localization=loc,
        localization_comparison=cmp,
        dataset_info=di,
    )

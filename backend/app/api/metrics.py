import json
from pathlib import Path
from fastapi import APIRouter, HTTPException
from ..schemas.responses import MetricsResponse, ClassificationMetrics, LocalizationMetrics, DatasetInfo

router = APIRouter()

METRICS_PATH = Path(__file__).parent.parent.parent.parent / "results" / "metrics" / "evaluation_results.json"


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

    loc = None
    if "localization" in data:
        ld = data["localization"]
        loc = LocalizationMetrics(
            mean_iou=ld["mean_iou"],
            mean_dice=ld["mean_dice"],
            evaluated_samples=ld["evaluated_samples"],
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

    return MetricsResponse(
        svm=parse_cls(data["svm"]),
        random_forest=parse_cls(data["random_forest"]),
        localization=loc,
        dataset_info=di,
    )

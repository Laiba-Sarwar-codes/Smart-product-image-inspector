from __future__ import annotations
from typing import Optional
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    svm_ready: bool
    rf_ready: bool


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area: int


class InspectionResponse(BaseModel):
    filename: str
    timestamp: str
    svm_prediction: str
    rf_prediction: str
    svm_score: Optional[float]
    rf_score: Optional[float]
    final_classification: str
    bounding_boxes: list[BoundingBox]
    num_regions: int
    original_image: str
    grayscale_image: str
    enhanced_image: str
    edge_image: str
    threshold_image: str
    morphology_image: str
    overlay_image: str
    candidate_mask: str
    models_agree: bool


class DIPResponse(BaseModel):
    operation: str
    processed_image: str
    parameters: dict


# ── Pipeline types ─────────────────────────────────────────────────────────────

class OperationResult(BaseModel):
    name: str
    display_name: str
    output_image: str       # base64 PNG
    parameters: dict
    timing_ms: float
    explanation: str


class PipelineStage(BaseModel):
    stage_number: int
    stage_name: str
    stage_description: str
    input_image: str        # base64 PNG — the image fed into this stage
    operations: list[OperationResult]
    primary_output: str     # base64 PNG — fed to next stage as input
    total_time_ms: float


class PipelineResponse(BaseModel):
    original_image: str     # base64 PNG
    stages: list[PipelineStage]
    total_time_ms: float


# ── Metrics types ──────────────────────────────────────────────────────────────

class ClassificationMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]
    report: str
    defective_recall: float
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None


class ImprovedSVMMetrics(BaseModel):
    """Test-set metrics for the improved SVM with OOF-selected threshold."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]
    fp_rate: float
    roc_auc: float
    pr_auc: float
    decision_threshold: float
    oof_f1: float
    oof_precision: float
    oof_recall: float
    prior_test_exposure: str


class LocalizationMetrics(BaseModel):
    mean_iou: float
    mean_dice: float
    mean_precision: Optional[float] = None
    mean_recall: Optional[float] = None
    mean_f1: Optional[float] = None
    mean_fp_rate: Optional[float] = None
    mean_fn_rate: Optional[float] = None
    median_iou: Optional[float] = None
    median_dice: Optional[float] = None
    evaluated_samples: int
    defective_samples: Optional[int] = None
    normal_samples_checked: Optional[int] = None
    normal_fp_flagged: Optional[int] = None
    evaluation_split: Optional[str] = None


class DatasetInfo(BaseModel):
    name: str
    train_total: int
    train_defective: int
    train_normal: int
    test_total: int
    test_defective: int
    test_normal: int
    val_total: Optional[int] = None
    val_defective: Optional[int] = None


class MethodMetrics(BaseModel):
    mean_iou: float
    mean_dice: float
    mean_precision: float
    mean_recall: float
    mean_f1: float
    mean_fp_rate: float
    median_iou: float
    median_f1: float
    evaluated_samples: int


class LocalizationComparison(BaseModel):
    baseline: Optional[MethodMetrics] = None
    local_mean_dev: Optional[MethodMetrics] = None
    gaussian_residual: Optional[MethodMetrics] = None
    adaptive_threshold: Optional[MethodMetrics] = None
    best_method: Optional[str] = None
    normal_fp_flagged: Optional[dict] = None
    split_policy: Optional[str] = None


class MetricsResponse(BaseModel):
    svm: ClassificationMetrics
    random_forest: ClassificationMetrics
    improved_svm: Optional[ImprovedSVMMetrics] = None
    localization: Optional[LocalizationMetrics] = None
    localization_comparison: Optional[LocalizationComparison] = None
    dataset_info: Optional[DatasetInfo] = None


class HistoryRecord(BaseModel):
    id: str
    filename: str
    timestamp: str
    svm_prediction: str
    rf_prediction: str
    final_classification: str
    localization_run: bool

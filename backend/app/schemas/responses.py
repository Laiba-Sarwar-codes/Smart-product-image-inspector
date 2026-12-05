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


class LocalizationMetrics(BaseModel):
    mean_iou: float
    mean_dice: float
    evaluated_samples: int


class MetricsResponse(BaseModel):
    svm: ClassificationMetrics
    random_forest: ClassificationMetrics
    localization: Optional[LocalizationMetrics] = None


class HistoryRecord(BaseModel):
    id: str
    filename: str
    timestamp: str
    svm_prediction: str
    rf_prediction: str
    final_classification: str
    localization_run: bool

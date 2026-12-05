export interface BoundingBox {
  x: number
  y: number
  width: number
  height: number
  area: number
}

export interface InspectionResult {
  filename: string
  timestamp: string
  svm_prediction: string
  rf_prediction: string
  svm_score: number | null
  rf_score: number | null
  final_classification: string
  bounding_boxes: BoundingBox[]
  num_regions: number
  original_image: string
  grayscale_image: string
  enhanced_image: string
  edge_image: string
  threshold_image: string
  morphology_image: string
  overlay_image: string
  candidate_mask: string
  models_agree: boolean
}

export interface DIPResult {
  operation: string
  processed_image: string
  parameters: Record<string, unknown>
}

// ── Pipeline types ──────────────────────────────────────────────────────────

export interface OperationResult {
  name: string
  display_name: string
  output_image: string        // base64 PNG
  parameters: Record<string, unknown>
  timing_ms: number
  explanation: string
}

export interface PipelineStage {
  stage_number: number
  stage_name: string
  stage_description: string
  input_image: string         // base64 PNG
  operations: OperationResult[]
  primary_output: string      // base64 PNG
  total_time_ms: number
}

export interface PipelineResult {
  original_image: string      // base64 PNG
  stages: PipelineStage[]
  total_time_ms: number
}

// ── Metrics types ───────────────────────────────────────────────────────────

export interface ModelMetrics {
  svm: ClassificationMetrics
  random_forest: ClassificationMetrics
  localization?: LocalizationMetrics
}

export interface ClassificationMetrics {
  accuracy: number
  precision: number
  recall: number
  f1_score: number
  confusion_matrix: number[][]
  report: string
  defective_recall: number
}

export interface LocalizationMetrics {
  mean_iou: number
  mean_dice: number
  mean_precision?: number
  mean_recall?: number
  mean_f1?: number
  mean_fp_rate?: number
  mean_fn_rate?: number
  median_iou?: number
  median_dice?: number
  evaluated_samples: number
  defective_samples?: number
  normal_samples_checked?: number
  normal_fp_flagged?: number
  evaluation_split?: string
}

export interface HistoryRecord {
  id: string
  filename: string
  timestamp: string
  svm_prediction: string
  rf_prediction: string
  final_classification: string
  localization_run: boolean
}

export interface HealthStatus {
  status: string
  models_loaded: boolean
  svm_ready: boolean
  rf_ready: boolean
}

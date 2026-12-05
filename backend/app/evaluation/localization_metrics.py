"""
Pixel-level localization metrics for comparing predicted defect masks
against KolektorSDD2 ground-truth binary masks.

All functions accept two binary arrays of the same shape:
  pred: predicted mask (any dtype; >0 is treated as foreground)
  gt:   ground-truth mask (any dtype; >0 is treated as foreground)

Metrics:
  iou        - Intersection over Union (Jaccard index)
  dice       - Dice coefficient (F1 at pixel level)
  precision  - TP / (TP + FP)   how much of the predicted region is correct
  recall     - TP / (TP + FN)   how much of the true region was found
  f1         - harmonic mean of precision and recall (== dice)

Edge cases:
  - Both pred and gt are empty → IoU=1.0, Dice=1.0, Precision=1.0, Recall=1.0, F1=1.0
  - gt is empty but pred is not → Precision=0.0, Recall=1.0 (nothing to find, found nothing)
  - pred is empty but gt is not → Recall=0.0
"""
import numpy as np


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_bin = pred > 0
    gt_bin = gt > 0
    intersection = (pred_bin & gt_bin).sum()
    union = (pred_bin | gt_bin).sum()
    if union == 0:
        return 1.0
    return float(intersection) / float(union)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_bin = pred > 0
    gt_bin = gt > 0
    intersection = (pred_bin & gt_bin).sum()
    denom = pred_bin.sum() + gt_bin.sum()
    if denom == 0:
        return 1.0
    return float(2 * intersection) / float(denom)


def precision(pred: np.ndarray, gt: np.ndarray) -> float:
    """Fraction of predicted foreground pixels that are truly foreground."""
    pred_bin = pred > 0
    gt_bin = gt > 0
    tp = (pred_bin & gt_bin).sum()
    predicted_positive = pred_bin.sum()
    if predicted_positive == 0:
        # Nothing predicted — if GT is also empty, precision is 1 (perfect); else undefined → 0
        return 1.0 if gt_bin.sum() == 0 else 0.0
    return float(tp) / float(predicted_positive)


def recall(pred: np.ndarray, gt: np.ndarray) -> float:
    """Fraction of true foreground pixels that were predicted as foreground."""
    pred_bin = pred > 0
    gt_bin = gt > 0
    tp = (pred_bin & gt_bin).sum()
    actual_positive = gt_bin.sum()
    if actual_positive == 0:
        return 1.0  # nothing to find; recall is vacuously 1
    return float(tp) / float(actual_positive)


def f1(pred: np.ndarray, gt: np.ndarray) -> float:
    """Harmonic mean of precision and recall (equals dice)."""
    p = precision(pred, gt)
    r = recall(pred, gt)
    if p + r == 0:
        return 0.0
    return float(2 * p * r) / float(p + r)


def compute_all_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Return all metrics in a single dict."""
    return {
        "iou": iou(pred, gt),
        "dice": dice(pred, gt),
        "precision": precision(pred, gt),
        "recall": recall(pred, gt),
        "f1": f1(pred, gt),
    }

"""Load trained models and run predictions."""
import json
import numpy as np
import joblib
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent.parent.parent / "saved_models"
# Baseline models (preserved for comparison)
SVM_PATH = MODELS_DIR / "svm_pipeline.joblib"
RF_PATH  = MODELS_DIR / "random_forest_pipeline.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"
# Improved model: SVM C=10, gamma=0.001, threshold selected by 5-fold OOF best-F1
SVM_IMPROVED_PATH = MODELS_DIR / "svm_improved_pipeline.joblib"
SVM_IMPROVED_META_PATH = MODELS_DIR / "svm_improved_metadata.json"

_svm = None           # baseline SVM
_rf = None            # baseline RF
_svm_improved = None  # improved SVM with tuned threshold
_svm_threshold: float = -0.7887  # OOF best-F1 threshold, overwritten from metadata on load
_metadata: dict = {}


def load_models() -> dict:
    global _svm, _rf, _svm_improved, _svm_threshold, _metadata
    svm_ok = rf_ok = svm_improved_ok = False
    if SVM_PATH.exists():
        _svm = joblib.load(SVM_PATH)
        svm_ok = True
    if RF_PATH.exists():
        _rf = joblib.load(RF_PATH)
        rf_ok = True
    if SVM_IMPROVED_PATH.exists():
        _svm_improved = joblib.load(SVM_IMPROVED_PATH)
        svm_improved_ok = True
    if SVM_IMPROVED_META_PATH.exists():
        with open(SVM_IMPROVED_META_PATH) as f:
            imeta = json.load(f)
        _svm_threshold = float(imeta.get("decision_threshold", _svm_threshold))
    if META_PATH.exists():
        with open(META_PATH) as f:
            _metadata = json.load(f)
    return {"svm_ready": svm_ok, "rf_ready": rf_ok, "svm_improved_ready": svm_improved_ok}


def predict(features: np.ndarray, model: str = "both") -> dict:
    """
    Returns svm_prediction, rf_prediction, svm_score, rf_score, final_classification.
    Predictions are 'normal' or 'defective'.
    svm_score is the raw decision function value (not a probability).
    final_classification uses the improved SVM (threshold-adjusted) when available,
    otherwise falls back to the consensus of baseline models.
    """
    LABEL_MAP = {0: "normal", 1: "defective"}

    svm_pred = svm_score = rf_pred = rf_score = None
    improved_pred = improved_score = None

    if model in ("both", "svm"):
        if _svm is None:
            raise RuntimeError("SVM model is not loaded. Run training first.")
        p = _svm.predict([features])[0]
        svm_pred = LABEL_MAP.get(int(p), str(p))
        if hasattr(_svm, "decision_function"):
            svm_score = float(_svm.decision_function([features])[0])

    if model in ("both", "rf"):
        if _rf is None:
            raise RuntimeError("Random Forest model is not loaded. Run training first.")
        p = _rf.predict([features])[0]
        rf_pred = LABEL_MAP.get(int(p), str(p))
        rf_score = float(_rf.predict_proba([features])[0][1])

    # Improved SVM: score vs OOF-selected threshold
    if _svm_improved is not None:
        improved_score = float(_svm_improved.decision_function([features])[0])
        improved_pred = "defective" if improved_score >= _svm_threshold else "normal"

    # Final classification: prefer improved SVM, fall back to baseline consensus
    if improved_pred is not None:
        final = improved_pred
        agree = True  # single model decision
    elif svm_pred and rf_pred:
        final = "defective" if "defective" in (svm_pred, rf_pred) else "normal"
        agree = svm_pred == rf_pred
    elif svm_pred:
        final, agree = svm_pred, True
    else:
        final, agree = rf_pred, True

    return {
        "svm_prediction": svm_pred or "n/a",
        "rf_prediction": rf_pred or "n/a",
        "svm_score": svm_score,
        "rf_score": rf_score,
        "improved_svm_score": improved_score,
        "improved_svm_threshold": _svm_threshold if _svm_improved is not None else None,
        "final_classification": final,
        "models_agree": agree,
    }


def models_status() -> dict:
    return {
        "svm_ready": _svm is not None,
        "rf_ready": _rf is not None,
        "svm_improved_ready": _svm_improved is not None,
    }

"""Load trained models and run predictions."""
import json
import os
import numpy as np
import joblib
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent.parent.parent / "saved_models"
SVM_PATH = MODELS_DIR / "svm_pipeline.joblib"
RF_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"

_svm = None
_rf = None
_metadata: dict = {}


def load_models() -> dict:
    global _svm, _rf, _metadata
    svm_ok = rf_ok = False
    if SVM_PATH.exists():
        _svm = joblib.load(SVM_PATH)
        svm_ok = True
    if RF_PATH.exists():
        _rf = joblib.load(RF_PATH)
        rf_ok = True
    if META_PATH.exists():
        with open(META_PATH) as f:
            _metadata = json.load(f)
    return {"svm_ready": svm_ok, "rf_ready": rf_ok}


def predict(features: np.ndarray, model: str = "both") -> dict:
    """
    Returns svm_prediction, rf_prediction, svm_score, rf_score, final_classification.
    Predictions are 'normal' or 'defective'.
    Scores are raw decision function values, not probabilities.
    """
    LABEL_MAP = {0: "normal", 1: "defective"}

    svm_pred = svm_score = rf_pred = rf_score = None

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
        proba = _rf.predict_proba([features])[0]
        rf_score = float(proba[1])  # probability of defective class

    # Consensus: if both run, use majority; if disagree, default conservative (defective)
    if svm_pred and rf_pred:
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
        "final_classification": final,
        "models_agree": agree,
    }


def models_status() -> dict:
    return {"svm_ready": _svm is not None, "rf_ready": _rf is not None}

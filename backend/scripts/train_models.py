"""
Train SVM and Random Forest classifiers on KolektorSDD.
Saves models to saved_models/ and metrics to results/metrics/.

Usage: python -m backend.scripts.train_models
"""
import sys
import json
import random
import numpy as np
import cv2
import joblib
from pathlib import Path
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Fix random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

REPO_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = REPO_ROOT / "saved_models"
METRICS_DIR = REPO_ROOT / "results" / "metrics"
MODELS_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))

from backend.scripts.prepare_dataset import load_dataset
from backend.app.features.hog_extractor import extract_hog_features, HOG_CONFIG
from backend.app.preprocessing.image_loader import load_image_from_path


def build_features(samples):
    X, y, groups = [], [], []
    failed = 0
    for s in samples:
        try:
            img = load_image_from_path(str(s.image_path))
            feat = extract_hog_features(img)
            X.append(feat)
            y.append(s.label)
            groups.append(s.object_id)
        except Exception as e:
            print(f"  Skip {s.image_path.name}: {e}")
            failed += 1
    print(f"  Features extracted: {len(X)}  Failed: {failed}")
    return np.array(X), np.array(y), np.array(groups)


def compute_metrics(y_true, y_pred, model_name: str) -> dict:
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=["normal", "defective"])
    # Defective-class recall (class index 1)
    defective_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm,
        "report": report,
        "defective_recall": float(defective_recall),
    }
    print(f"\n--- {model_name} ---")
    print(f"  Accuracy: {result['accuracy']:.4f}  F1: {result['f1_score']:.4f}  Def.Recall: {defective_recall:.4f}")
    print(report)
    return result


def main():
    print("Loading dataset…")
    samples = load_dataset()
    if not samples:
        print("No samples found. Ensure dataset is extracted to data/raw/kolektor_sdd/")
        sys.exit(1)

    normal = sum(1 for s in samples if s.label == 0)
    defective = sum(1 for s in samples if s.label == 1)
    print(f"  Total: {len(samples)}  Normal: {normal}  Defective: {defective}")

    print("\nExtracting HOG features…")
    X, y, groups = build_features(samples)

    # Group-aware split: keep same physical object together
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")
    print(f"  Test defective: {y_test.sum()}")

    all_metrics = {}

    # --- SVM ---
    print("\nTraining SVM…")
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=SEED)),
    ])
    svm_pipe.fit(X_train, y_train)
    y_pred_svm = svm_pipe.predict(X_test)
    all_metrics["svm"] = compute_metrics(y_test, y_pred_svm, "SVM")
    joblib.dump(svm_pipe, MODELS_DIR / "svm_pipeline.joblib")
    print("  Saved: saved_models/svm_pipeline.joblib")

    # --- Random Forest ---
    print("\nTraining Random Forest…")
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ])
    rf_pipe.fit(X_train, y_train)
    y_pred_rf = rf_pipe.predict(X_test)
    all_metrics["random_forest"] = compute_metrics(y_test, y_pred_rf, "Random Forest")
    joblib.dump(rf_pipe, MODELS_DIR / "random_forest_pipeline.joblib")
    print("  Saved: saved_models/random_forest_pipeline.joblib")

    # --- Save metadata ---
    metadata = {
        "seed": SEED,
        "hog_config": {k: list(v) if isinstance(v, tuple) else v for k, v in HOG_CONFIG.items()},
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_defective": int(y_test.sum()),
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    with open(METRICS_DIR / "evaluation_results.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nMetrics saved to results/metrics/evaluation_results.json")
    print("Training complete.")


if __name__ == "__main__":
    main()

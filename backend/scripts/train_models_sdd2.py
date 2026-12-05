"""
Train SVM and Random Forest classifiers on KolektorSDD2.

Split strategy:
  Official train split (2,331 images) is divided:
    - 85% train_proper (~1,981) for fitting
    - 15% val        (~350)   for hyperparameter selection
  Official test split (1,004 images) is NEVER used during training or tuning.
  After best hyperparameters are found, final models are refit on the full
  official train split (2,331), then evaluated once on the official test split.

Label convention:
  0 = normal,  1 = defective  (positive class = defective)

HOG configuration is shared with the inference pipeline (hog_extractor.py).
Preprocessing (resize→grayscale) is applied identically in both training
and inference, so the feature distribution is consistent.

Usage:
  python -m backend.scripts.train_models_sdd2
"""
import sys
import json
import random
import time
import numpy as np
import joblib
from pathlib import Path
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

REPO_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = REPO_ROOT / "saved_models"
METRICS_DIR = REPO_ROOT / "results" / "metrics"
MODELS_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))

from backend.scripts.prepare_dataset_sdd2 import load_dataset_sdd2, get_split, check_leakage
from backend.app.features.hog_extractor import extract_hog_features, HOG_CONFIG


# ── Feature extraction ────────────────────────────────────────────────────────

def build_features(samples):
    """Extract HOG features from each sample. Returns X, y arrays."""
    import cv2
    X, y = [], []
    failed = 0
    for s in samples:
        try:
            img = cv2.imread(str(s.image_path))
            if img is None:
                raise ValueError(f"Cannot read {s.image_path}")
            feat = extract_hog_features(img)
            X.append(feat)
            y.append(s.label)
        except Exception as e:
            print(f"  Skip {s.image_path.name}: {e}")
            failed += 1
    if failed:
        print(f"  WARNING: {failed} sample(s) skipped during feature extraction.")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ── Metric helpers ────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_score, model_name: str) -> dict:
    """Compute all classification metrics on a held-out set."""
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred,
                                   target_names=["normal", "defective"],
                                   zero_division=0)
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    roc_auc = pr_auc = None
    if y_score is not None and len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))

    result = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm,
        "report": report,
        "defective_recall": rec,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }

    print(f"\n--- {model_name} ---")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}  (of predicted defective, how many actually are)")
    print(f"  Recall:    {rec:.4f}  (of actual defective, how many were caught)")
    print(f"  F1:        {f1:.4f}")
    if roc_auc is not None:
        print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  Confusion matrix: {cm}")
    return result


def scores_from_pipeline(pipe, X, is_svm: bool):
    """Return continuous scores for AUC computation."""
    if is_svm:
        # SVM decision_function: positive = predicted defective
        raw = pipe.decision_function(X)
        # For binary SVC, decision_function returns shape (n,) for class ordering [0,1]
        # positive value → class 1 (defective)
        return raw.ravel()
    else:
        return pipe.predict_proba(X)[:, 1]


# ── Hyperparameter selection on validation set ────────────────────────────────

def select_svm(X_tr, y_tr, X_val, y_val):
    """Grid-search SVM C on validation F1 (defective). Returns best pipeline."""
    best_f1, best_pipe, best_c = -1, None, None
    for C in [0.1, 1.0, 10.0, 100.0]:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=C, class_weight="balanced",
                        random_state=SEED, decision_function_shape="ovr")),
        ])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_val)
        f1 = float(f1_score(y_val, pred, pos_label=1, zero_division=0))
        rec = float(recall_score(y_val, pred, pos_label=1, zero_division=0))
        print(f"  SVM C={C:6.1f}  val_F1={f1:.4f}  val_DefRecall={rec:.4f}")
        if f1 > best_f1:
            best_f1, best_pipe, best_c = f1, pipe, C
    print(f"  → Best SVM: C={best_c}  val_F1={best_f1:.4f}")
    return best_pipe, best_c


def select_rf(X_tr, y_tr, X_val, y_val):
    """Grid-search RF parameters on validation F1. Returns best pipeline."""
    best_f1, best_pipe, best_params = -1, None, {}
    for n_est in [100, 200]:
        for max_feat in ["sqrt", "log2"]:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(
                    n_estimators=n_est, max_features=max_feat,
                    class_weight="balanced", random_state=SEED, n_jobs=-1)),
            ])
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_val)
            f1 = float(f1_score(y_val, pred, pos_label=1, zero_division=0))
            rec = float(recall_score(y_val, pred, pos_label=1, zero_division=0))
            print(f"  RF n={n_est} max_feat={max_feat}  val_F1={f1:.4f}  val_DefRecall={rec:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                best_pipe = pipe
                best_params = {"n_estimators": n_est, "max_features": max_feat}
    print(f"  → Best RF: {best_params}  val_F1={best_f1:.4f}")
    return best_pipe, best_params


# ── Main training loop ────────────────────────────────────────────────────────

def main():
    t_start = time.perf_counter()

    print("=" * 60)
    print("KolektorSDD2 — SVM and Random Forest Training")
    print("=" * 60)

    # 1. Load dataset
    print("\nLoading KolektorSDD2 ...")
    samples = load_dataset_sdd2()
    check_leakage(samples)
    train_samples = get_split(samples, "train")
    test_samples = get_split(samples, "test")
    print(f"  Train: {len(train_samples)} (def={sum(s.label==1 for s in train_samples)}, "
          f"norm={sum(s.label==0 for s in train_samples)})")
    print(f"  Test:  {len(test_samples)} (def={sum(s.label==1 for s in test_samples)}, "
          f"norm={sum(s.label==0 for s in test_samples)})")

    # 2. Extract features — TRAIN split
    print("\nExtracting HOG features (train) ...")
    t0 = time.perf_counter()
    X_train_all, y_train_all = build_features(train_samples)
    print(f"  Done in {time.perf_counter()-t0:.1f}s — shape: {X_train_all.shape}")

    # 3. Create validation holdout (15%) from TRAIN split — stratified
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    tr_idx, val_idx = next(sss.split(X_train_all, y_train_all))
    X_tr, X_val = X_train_all[tr_idx], X_train_all[val_idx]
    y_tr, y_val = y_train_all[tr_idx], y_train_all[val_idx]
    print(f"\n  Train-proper: {len(X_tr)}  (def={y_tr.sum()}, norm={(y_tr==0).sum()})")
    print(f"  Validation:   {len(X_val)}  (def={y_val.sum()}, norm={(y_val==0).sum()})")
    print("  (Official test split withheld for final evaluation)")

    # 4. Hyperparameter selection on validation set
    print("\nSVM hyperparameter search (val F1) ...")
    _, best_svm_c = select_svm(X_tr, y_tr, X_val, y_val)

    print("\nRandom Forest hyperparameter search (val F1) ...")
    _, best_rf_params = select_rf(X_tr, y_tr, X_val, y_val)

    # 5. Refit final models on full official TRAIN split (not just train_proper)
    print("\nRefitting final models on full official train split ...")
    svm_final = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=best_svm_c, class_weight="balanced",
                    random_state=SEED, decision_function_shape="ovr")),
    ])
    svm_final.fit(X_train_all, y_train_all)
    print("  SVM fitted.")

    rf_final = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=best_rf_params["n_estimators"],
            max_features=best_rf_params["max_features"],
            class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ])
    rf_final.fit(X_train_all, y_train_all)
    print("  Random Forest fitted.")

    # 6. Extract features — OFFICIAL TEST split (only now)
    print("\nExtracting HOG features (test) ...")
    t0 = time.perf_counter()
    X_test, y_test = build_features(test_samples)
    print(f"  Done in {time.perf_counter()-t0:.1f}s — shape: {X_test.shape}")

    # 7. Final evaluation on official test set
    print("\nEvaluating on official test set ...")
    y_pred_svm = svm_final.predict(X_test)
    svm_scores = scores_from_pipeline(svm_final, X_test, is_svm=True)
    svm_metrics = compute_metrics(y_test, y_pred_svm, svm_scores, "SVM (test)")

    y_pred_rf = rf_final.predict(X_test)
    rf_scores = scores_from_pipeline(rf_final, X_test, is_svm=False)
    rf_metrics = compute_metrics(y_test, y_pred_rf, rf_scores, "Random Forest (test)")

    # 8. Validation metrics (best model after hyperparam search, on val set)
    print("\nComputing validation metrics with best hyperparameters ...")
    svm_val_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=best_svm_c, class_weight="balanced",
                    random_state=SEED, decision_function_shape="ovr")),
    ])
    svm_val_pipe.fit(X_tr, y_tr)
    svm_val_metrics = compute_metrics(
        y_val, svm_val_pipe.predict(X_val),
        scores_from_pipeline(svm_val_pipe, X_val, is_svm=True),
        "SVM (val)"
    )

    rf_val_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=best_rf_params["n_estimators"],
            max_features=best_rf_params["max_features"],
            class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ])
    rf_val_pipe.fit(X_tr, y_tr)
    rf_val_metrics = compute_metrics(
        y_val, rf_val_pipe.predict(X_val),
        scores_from_pipeline(rf_val_pipe, X_val, is_svm=False),
        "RF (val)"
    )

    # 9. Save models
    print("\nSaving models ...")
    joblib.dump(svm_final, MODELS_DIR / "svm_pipeline.joblib")
    joblib.dump(rf_final, MODELS_DIR / "random_forest_pipeline.joblib")
    print(f"  SVM:          {MODELS_DIR}/svm_pipeline.joblib")
    print(f"  Random Forest:{MODELS_DIR}/random_forest_pipeline.joblib")

    # 10. Build and save metrics + metadata
    metadata = {
        "dataset": "KolektorSDD2",
        "seed": SEED,
        "hog_config": {k: list(v) if isinstance(v, tuple) else v
                       for k, v in HOG_CONFIG.items()},
        "feature_length": int(X_train_all.shape[1]),
        "train_samples": int(len(X_train_all)),
        "train_defective": int(y_train_all.sum()),
        "train_proper_samples": int(len(X_tr)),
        "val_samples": int(len(X_val)),
        "val_defective": int(y_val.sum()),
        "test_samples": int(len(X_test)),
        "test_defective": int(y_test.sum()),
        "val_fraction": 0.15,
        "svm_best_C": float(best_svm_c),
        "svm_kernel": "rbf",
        "rf_best_n_estimators": int(best_rf_params["n_estimators"]),
        "rf_best_max_features": best_rf_params["max_features"],
        "class_weight": "balanced",
        "label_map": {"0": "normal", "1": "defective"},
        "positive_class": 1,
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # ROC curve data (for potential future frontend charts)
    svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_scores)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_scores)
    svm_prec_c, svm_rec_c, _ = precision_recall_curve(y_test, svm_scores)
    rf_prec_c, rf_rec_c, _ = precision_recall_curve(y_test, rf_scores)

    all_metrics = {
        "svm": svm_metrics,
        "random_forest": rf_metrics,
        "svm_validation": svm_val_metrics,
        "random_forest_validation": rf_val_metrics,
        "dataset_info": {
            "name": "KolektorSDD2",
            "train_total": int(len(X_train_all)),
            "train_defective": int(y_train_all.sum()),
            "train_normal": int((y_train_all == 0).sum()),
            "test_total": int(len(X_test)),
            "test_defective": int(y_test.sum()),
            "test_normal": int((y_test == 0).sum()),
            "val_total": int(len(X_val)),
            "val_defective": int(y_val.sum()),
        },
        "roc_curves": {
            "svm": {"fpr": svm_fpr.tolist(), "tpr": svm_tpr.tolist()},
            "rf": {"fpr": rf_fpr.tolist(), "tpr": rf_tpr.tolist()},
        },
        "pr_curves": {
            "svm": {"precision": svm_prec_c.tolist(), "recall": svm_rec_c.tolist()},
            "rf": {"precision": rf_prec_c.tolist(), "recall": rf_rec_c.tolist()},
        },
    }

    with open(METRICS_DIR / "evaluation_results.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    total_s = time.perf_counter() - t_start
    print(f"\nAll artifacts saved.")
    print(f"Total training time: {total_s:.1f}s")
    print("=" * 60)
    print("DONE. Models are ready for inference.")
    print("Run: python -m backend.scripts.train_models_sdd2")


if __name__ == "__main__":
    main()

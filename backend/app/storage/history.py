"""CSV-based inspection history storage."""
import csv
import uuid
from datetime import datetime
from pathlib import Path

HISTORY_PATH = Path(__file__).parent.parent.parent.parent / "results" / "inspection_history.csv"

COLUMNS = ["id", "filename", "timestamp", "svm_prediction", "rf_prediction", "final_classification", "localization_run"]


def _ensure_file():
    if not HISTORY_PATH.exists() or HISTORY_PATH.stat().st_size == 0:
        with open(HISTORY_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=COLUMNS).writeheader()


def save_record(filename: str, svm_pred: str, rf_pred: str, final: str, localization_run: bool) -> str:
    _ensure_file()
    record_id = str(uuid.uuid4())
    row = {
        "id": record_id,
        "filename": filename,
        "timestamp": datetime.utcnow().isoformat(),
        "svm_prediction": svm_pred,
        "rf_prediction": rf_pred,
        "final_classification": final,
        "localization_run": str(localization_run),
    }
    with open(HISTORY_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
    return record_id


def load_records() -> list[dict]:
    _ensure_file()
    with open(HISTORY_PATH, newline="") as f:
        reader = csv.DictReader(f)
        return [
            {
                **r,
                "localization_run": r["localization_run"].lower() == "true",
            }
            for r in reader
        ]

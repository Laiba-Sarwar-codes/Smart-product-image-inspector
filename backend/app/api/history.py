from fastapi import APIRouter
from fastapi.responses import FileResponse
from ..schemas.responses import HistoryRecord
from ..storage import history as hist_store
from pathlib import Path

router = APIRouter()

HISTORY_PATH = Path(__file__).parent.parent.parent.parent / "results" / "inspection_history.csv"


@router.get("/history", response_model=list[HistoryRecord])
def get_history():
    return hist_store.load_records()


@router.get("/history/export")
def export_history():
    hist_store._ensure_file()
    return FileResponse(
        path=str(HISTORY_PATH),
        media_type="text/csv",
        filename="inspection_history.csv",
    )

from fastapi import APIRouter
from ..schemas.responses import HealthResponse
from ..models.predictor import models_status

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health():
    status = models_status()
    return HealthResponse(
        status="ok",
        models_loaded=status["svm_ready"] or status["rf_ready"],
        svm_ready=status["svm_ready"],
        rf_ready=status["rf_ready"],
    )

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from ..schemas.responses import InspectionResponse, BoundingBox
from ..services.inspection_service import run_inspection
from ..storage import history as hist_store

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

router = APIRouter()


@router.post("/inspect", response_model=InspectionResponse)
async def inspect(
    file: UploadFile = File(...),
    model: str = Form("both"),
):
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(400, "Only JPG and PNG images are accepted.")

    data = await file.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "Image exceeds 10 MB limit.")

    try:
        result = run_inspection(data, file.filename or "upload", model)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))

    # Persist to history
    hist_store.save_record(
        filename=result["filename"],
        svm_pred=result["svm_prediction"],
        rf_pred=result["rf_prediction"],
        final=result["final_classification"],
        localization_run=result["num_regions"] > 0,
    )

    return InspectionResponse(
        filename=result["filename"],
        timestamp=result["timestamp"],
        svm_prediction=result["svm_prediction"],
        rf_prediction=result["rf_prediction"],
        svm_score=result["svm_score"],
        rf_score=result["rf_score"],
        final_classification=result["final_classification"],
        bounding_boxes=[BoundingBox(**bb) for bb in result["bounding_boxes"]],
        num_regions=result["num_regions"],
        original_image=result["original_image"],
        grayscale_image=result["grayscale_image"],
        enhanced_image=result["enhanced_image"],
        edge_image=result["edge_image"],
        threshold_image=result["threshold_image"],
        morphology_image=result["morphology_image"],
        overlay_image=result["overlay_image"],
        candidate_mask=result["candidate_mask"],
        models_agree=result["models_agree"],
    )

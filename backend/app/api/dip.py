import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from ..schemas.responses import DIPResponse, PipelineResponse, PipelineStage, OperationResult
from ..preprocessing.image_loader import load_image_from_bytes, validate_image_size
from ..preprocessing.grayscale import to_grayscale
from ..preprocessing.filters import mean_filter, gaussian_filter, median_filter
from ..preprocessing.enhancement import histogram_equalization, clahe
from ..dip.edge_detection import sobel, prewitt, laplacian, canny
from ..dip.thresholding import (
    binary_threshold, inverse_binary_threshold, otsu_threshold, adaptive_threshold,
)
from ..dip.morphology import erosion, dilation, opening, closing
from ..utils.image_utils import encode_to_base64
from ..services.pipeline_service import run_pipeline

MAX_FILE_SIZE = 10 * 1024 * 1024

router = APIRouter()

OPERATION_MAP = {
    "grayscale":               lambda img, p: to_grayscale(img),
    "mean_filter":             lambda img, p: mean_filter(img, int(p.get("kernel_size", 5))),
    "gaussian_filter":         lambda img, p: gaussian_filter(img, int(p.get("kernel_size", 5))),
    "median_filter":           lambda img, p: median_filter(img, int(p.get("kernel_size", 5))),
    "histogram_eq":            lambda img, p: histogram_equalization(img),
    "clahe":                   lambda img, p: clahe(img, float(p.get("clip_limit", 2.0))),
    "sobel":                   lambda img, p: sobel(img),
    "prewitt":                 lambda img, p: prewitt(img),
    "laplacian":               lambda img, p: laplacian(img),
    "canny":                   lambda img, p: canny(img, float(p.get("threshold1", 50)), float(p.get("threshold2", 150))),
    "binary_threshold":        lambda img, p: binary_threshold(img, int(p.get("threshold", 127))),
    "inverse_binary_threshold":lambda img, p: inverse_binary_threshold(img, int(p.get("threshold", 127))),
    "otsu_threshold":          lambda img, p: otsu_threshold(img),
    "adaptive_threshold":      lambda img, p: adaptive_threshold(img, int(p.get("block_size", 11)), int(p.get("c", 2))),
    "erosion":                 lambda img, p: erosion(img, int(p.get("kernel_size", 3)), int(p.get("iterations", 1))),
    "dilation":                lambda img, p: dilation(img, int(p.get("kernel_size", 3)), int(p.get("iterations", 1))),
    "opening":                 lambda img, p: opening(img, int(p.get("kernel_size", 3))),
    "closing":                 lambda img, p: closing(img, int(p.get("kernel_size", 3))),
}


@router.post("/dip/process", response_model=DIPResponse)
async def dip_process(
    file: UploadFile = File(...),
    operation: str = Form(...),
    params: str = Form("{}"),
):
    """Apply a single DIP operation to an uploaded image."""
    if operation not in OPERATION_MAP:
        raise HTTPException(400, f"Unknown operation '{operation}'. Valid: {sorted(OPERATION_MAP)}")

    data = await file.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "Image exceeds 10 MB limit.")
    try:
        img = load_image_from_bytes(data)
        validate_image_size(img)
    except ValueError as e:
        raise HTTPException(422, str(e))

    try:
        p = json.loads(params)
    except json.JSONDecodeError:
        p = {}

    try:
        result_img = OPERATION_MAP[operation](img, p)
    except Exception as e:
        raise HTTPException(500, f"Processing error: {e}")

    return DIPResponse(
        operation=operation,
        processed_image=encode_to_base64(result_img),
        parameters=p,
    )


@router.post("/dip/pipeline", response_model=PipelineResponse)
async def dip_pipeline(file: UploadFile = File(...)):
    """
    Run the full 7-stage DIP pipeline on an uploaded image.
    Returns every stage with all operation outputs so the frontend
    can display the complete sequential processing workflow.
    """
    data = await file.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "Image exceeds 10 MB limit.")
    try:
        result = run_pipeline(data)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Pipeline error: {e}")

    stages = [
        PipelineStage(
            stage_number=s["stage_number"],
            stage_name=s["stage_name"],
            stage_description=s["stage_description"],
            input_image=s["input_image"],
            operations=[OperationResult(**op) for op in s["operations"]],
            primary_output=s["primary_output"],
            total_time_ms=s["total_time_ms"],
        )
        for s in result["stages"]
    ]
    return PipelineResponse(
        original_image=result["original_image"],
        stages=stages,
        total_time_ms=result["total_time_ms"],
    )

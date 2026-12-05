"""
Full 7-stage DIP sequential pipeline.

Each stage receives the PRIMARY OUTPUT of the previous stage as its input.
Every stage runs all its operations and returns all outputs so the frontend
can display them side by side.

Stage  1: Acquisition & Preprocessing  (resize, grayscale, normalize)
Stage  2: Noise Reduction              (mean, gaussian, median)
Stage  3: Image Enhancement            (histogram equalization, CLAHE)
Stage  4: Edge Detection               (sobel, prewitt, laplacian, canny)
Stage  5: Thresholding & Segmentation  (binary, inverse binary, otsu, adaptive)
Stage  6: Morphological Operations     (erosion, dilation, opening, closing)
Stage  7: Region Extraction            (contours, connected components, bounding boxes)
"""
import time
import cv2
import numpy as np

from ..preprocessing.image_loader import load_image_from_bytes, validate_image_size
from ..preprocessing.grayscale import to_grayscale
from ..preprocessing.filters import mean_filter, gaussian_filter, median_filter
from ..preprocessing.enhancement import histogram_equalization, clahe
from ..dip.edge_detection import sobel, prewitt, laplacian, canny
from ..dip.thresholding import (
    binary_threshold, inverse_binary_threshold, otsu_threshold, adaptive_threshold,
)
from ..dip.morphology import erosion, dilation, opening, closing
from ..dip.segmentation import detect_contours, connected_components, draw_bounding_boxes
from ..utils.image_utils import encode_to_base64


def _time_op(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, round((time.perf_counter() - t0) * 1000, 2)


def _op(name: str, display: str, fn, *args, explanation: str = "", params: dict = None) -> tuple[dict, object]:
    """Execute one DIP operation. Returns (OperationResult dict, raw output)."""
    result, ms = _time_op(fn, *args)
    return {
        "name": name,
        "display_name": display,
        "output_image": encode_to_base64(result),
        "parameters": params or {},
        "timing_ms": ms,
        "explanation": explanation,
    }, result


def run_pipeline(image_bytes: bytes) -> dict:
    img_orig = load_image_from_bytes(image_bytes)
    validate_image_size(img_orig)

    original_b64 = encode_to_base64(img_orig)
    stages = []
    t_total = time.perf_counter()

    # ── Stage 1: Acquisition & Preprocessing ────────────────────────────────
    t0 = time.perf_counter()
    stage1_ops = []

    t_resize = time.perf_counter()
    resized = cv2.resize(img_orig, (512, 512), interpolation=cv2.INTER_AREA)
    ms_resize = round((time.perf_counter() - t_resize) * 1000, 2)
    stage1_ops.append({
        "name": "resize",
        "display_name": "Resize to 512×512",
        "output_image": encode_to_base64(resized),
        "parameters": {"target_size": "512x512", "interpolation": "INTER_AREA"},
        "timing_ms": ms_resize,
        "explanation": "Standardize image dimensions so all subsequent operations work on a consistent input.",
    })

    gray_op, gray = _op(
        "grayscale", "Grayscale Conversion",
        to_grayscale, resized,
        explanation="Convert to single-channel intensity. Colour information is irrelevant for surface defect detection; grayscale reduces data and focuses processing on luminance.",
    )
    stage1_ops.append(gray_op)

    t_norm = time.perf_counter()
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    ms_norm = round((time.perf_counter() - t_norm) * 1000, 2)
    stage1_ops.append({
        "name": "normalize",
        "display_name": "Normalize Intensity",
        "output_image": encode_to_base64(norm),
        "parameters": {"min": 0, "max": 255, "method": "NORM_MINMAX"},
        "timing_ms": ms_norm,
        "explanation": "Stretch pixel intensities to the full 0–255 range. Ensures consistent contrast across images captured under varying lighting conditions.",
    })

    stage1_primary = norm
    stages.append({
        "stage_number": 1,
        "stage_name": "Acquisition & Preprocessing",
        "stage_description": "Validate, resize, convert to grayscale, and normalize the image before any processing begins.",
        "input_image": original_b64,
        "operations": stage1_ops,
        "primary_output": encode_to_base64(stage1_primary),
        "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

    # ── Stage 2: Noise Reduction ─────────────────────────────────────────────
    t0 = time.perf_counter()
    stage2_input = stage1_primary

    mean_op, _ = _op(
        "mean_filter", "Mean Filter (k=5)",
        mean_filter, stage2_input, 5,
        explanation="Replaces each pixel with the average of its 5×5 neighbourhood. Fast but blurs edges; useful for uniform noise.",
        params={"kernel_size": 5},
    )
    gauss_op, gauss_out = _op(
        "gaussian_filter", "Gaussian Filter (k=5, σ=auto)",
        gaussian_filter, stage2_input, 5,
        explanation="Weights neighbours by a Gaussian bell curve. Smoother result than mean filter; better preserves edges while removing Gaussian noise.",
        params={"kernel_size": 5},
    )
    med_op, _ = _op(
        "median_filter", "Median Filter (k=5)",
        median_filter, stage2_input, 5,
        explanation="Replaces each pixel with the median of its neighbourhood. Highly effective against salt-and-pepper noise; preserves sharp edges better than linear filters.",
        params={"kernel_size": 5},
    )

    stage2_primary = gauss_out
    stages.append({
        "stage_number": 2,
        "stage_name": "Noise Reduction",
        "stage_description": "Suppress random noise before enhancement and edge detection. Three filters are applied to the same input for comparison.",
        "input_image": encode_to_base64(stage2_input),
        "operations": [mean_op, gauss_op, med_op],
        "primary_output": encode_to_base64(stage2_primary),
        "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

    # ── Stage 3: Image Enhancement ───────────────────────────────────────────
    t0 = time.perf_counter()
    stage3_input = stage2_primary

    heq_op, _ = _op(
        "histogram_eq", "Histogram Equalization",
        histogram_equalization, stage3_input,
        explanation="Redistributes pixel intensities so the histogram is approximately uniform. Improves global contrast but can over-enhance uniform regions.",
    )
    clahe_op, clahe_out = _op(
        "clahe", "CLAHE (clip=2.0, tile=8×8)",
        clahe, stage3_input, 2.0,
        explanation="Contrast Limited Adaptive Histogram Equalization. Enhances local contrast in tiles while clipping the histogram to avoid noise amplification. Preferred over global equalization for industrial inspection.",
        params={"clip_limit": 2.0, "tile_size": 8},
    )

    stage3_primary = clahe_out
    stages.append({
        "stage_number": 3,
        "stage_name": "Image Enhancement",
        "stage_description": "Improve contrast to make surface irregularities more visible before edge and threshold operations.",
        "input_image": encode_to_base64(stage3_input),
        "operations": [heq_op, clahe_op],
        "primary_output": encode_to_base64(stage3_primary),
        "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

    # ── Stage 4: Edge Detection ──────────────────────────────────────────────
    t0 = time.perf_counter()
    stage4_input = stage3_primary

    sobel_op, _ = _op(
        "sobel", "Sobel Operator",
        sobel, stage4_input,
        explanation="Computes gradient magnitude using 3×3 Sobel kernels in X and Y directions. Highlights horizontal and vertical intensity transitions.",
    )
    prewitt_op, _ = _op(
        "prewitt", "Prewitt Operator",
        prewitt, stage4_input,
        explanation="Similar to Sobel but uses uniform weights (no central emphasis). Slightly more sensitive to noise but computationally simple.",
    )
    lap_op, _ = _op(
        "laplacian", "Laplacian Operator",
        laplacian, stage4_input,
        explanation="Second-order derivative operator. Detects edges in all directions simultaneously. More sensitive to noise than first-order methods.",
    )
    canny_op, canny_out = _op(
        "canny", "Canny Edge Detector (t1=50, t2=150)",
        canny, stage4_input, 50, 150,
        explanation="Multi-stage optimal edge detector: gradient computation (Sobel) → non-maximum suppression → double thresholding → edge tracking by hysteresis. Produces clean, thin edges. Note: cv2.Canny does not apply its own Gaussian smoothing — the noise reduction from Stage 2 serves that role.",
        params={"threshold1": 50, "threshold2": 150},
    )

    stage4_primary = canny_out
    stages.append({
        "stage_number": 4,
        "stage_name": "Edge Detection",
        "stage_description": "Identify boundaries and intensity transitions that may correspond to surface defect edges.",
        "input_image": encode_to_base64(stage4_input),
        "operations": [sobel_op, prewitt_op, lap_op, canny_op],
        "primary_output": encode_to_base64(stage4_primary),
        "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

    # ── Stage 5: Thresholding & Segmentation ────────────────────────────────
    # Uses the CLAHE-enhanced image (stage3_primary) — not the edge map —
    # because thresholding operates on intensity values.
    t0 = time.perf_counter()
    stage5_input = stage3_primary

    bin_op, _ = _op(
        "binary_threshold", "Binary Threshold (t=127)",
        binary_threshold, stage5_input, 127,
        explanation="Simple fixed-value threshold: pixels above 127 → white, below → black. Fast but requires a manually chosen threshold value.",
        params={"threshold": 127},
    )
    inv_op, _ = _op(
        "inverse_binary_threshold", "Inverse Binary Threshold (t=127)",
        inverse_binary_threshold, stage5_input, 127,
        explanation="Inverse of binary threshold: pixels above 127 → black, below → white. Useful when defects are darker than the background.",
        params={"threshold": 127},
    )
    otsu_op, otsu_out = _op(
        "otsu_threshold", "Otsu's Threshold (auto)",
        otsu_threshold, stage5_input,
        explanation="Automatically finds the optimal threshold by minimising intra-class intensity variance. Robust to varying illumination — no manual tuning required.",
    )
    adapt_op, _ = _op(
        "adaptive_threshold", "Adaptive Threshold (block=11)",
        adaptive_threshold, stage5_input, 11, 2,
        explanation="Computes a local threshold for each 11×11 pixel block. Handles uneven illumination across the image surface that a single global threshold would miss.",
        params={"block_size": 11, "c": 2},
    )

    stage5_primary = otsu_out
    stages.append({
        "stage_number": 5,
        "stage_name": "Thresholding & Segmentation",
        "stage_description": "Separate candidate foreground pixels from the background using intensity thresholds. Input is taken from Stage 3 (CLAHE-enhanced grayscale), not Stage 4 (edge map), because thresholding operates on intensity values — thresholding a gradient-magnitude image would produce meaningless results.",
        "input_image": encode_to_base64(stage5_input),
        "operations": [bin_op, inv_op, otsu_op, adapt_op],
        "primary_output": encode_to_base64(stage5_primary),
        "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

    # ── Stage 6: Morphological Operations ───────────────────────────────────
    t0 = time.perf_counter()
    stage6_input = stage5_primary

    ero_op, _ = _op(
        "erosion", "Erosion (k=3)",
        erosion, stage6_input, 3,
        explanation="Shrinks foreground regions by eroding their borders. Removes isolated noise pixels and thin protrusions.",
        params={"kernel_size": 3},
    )
    dil_op, _ = _op(
        "dilation", "Dilation (k=3)",
        dilation, stage6_input, 3,
        explanation="Expands foreground regions. Fills small holes inside defect regions and connects nearby fragments.",
        params={"kernel_size": 3},
    )
    open_op, _ = _op(
        "opening", "Opening (k=3)",
        opening, stage6_input, 3,
        explanation="Erosion followed by dilation. Removes small noise objects while preserving the shape of larger defect regions.",
        params={"kernel_size": 3},
    )
    clos_op, clos_out = _op(
        "closing", "Closing (k=5)",
        closing, stage6_input, 5,
        explanation="Dilation followed by erosion. Closes small gaps within defect regions, connecting fragmented candidates into coherent blobs.",
        params={"kernel_size": 5},
    )

    stage6_primary = clos_out
    stages.append({
        "stage_number": 6,
        "stage_name": "Morphological Operations",
        "stage_description": "Refine the binary mask by removing noise pixels and connecting fragmented candidate regions.",
        "input_image": encode_to_base64(stage6_input),
        "operations": [ero_op, dil_op, open_op, clos_op],
        "primary_output": encode_to_base64(stage6_primary),
        "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

    # ── Stage 7: Region Extraction ───────────────────────────────────────────
    t0 = time.perf_counter()
    stage7_input = stage6_primary
    stage7_ops = []

    # Contour detection
    t_cont = time.perf_counter()
    contour_regions = detect_contours(stage7_input, min_area=50)
    contour_vis = draw_bounding_boxes(
        cv2.cvtColor(stage7_input, cv2.COLOR_GRAY2BGR),
        contour_regions,
        color=(0, 0, 255),
    )
    stage7_ops.append({
        "name": "contour_detection",
        "display_name": f"Contour Detection ({len(contour_regions)} regions)",
        "output_image": encode_to_base64(contour_vis),
        "parameters": {"min_area": 50, "method": "RETR_EXTERNAL + CHAIN_APPROX_SIMPLE"},
        "timing_ms": round((time.perf_counter() - t_cont) * 1000, 2),
        "explanation": "Find outer contours of foreground blobs. Bounding rectangles and areas are computed for each region.",
    })

    # Connected components
    t_cc = time.perf_counter()
    cc_regions = connected_components(stage7_input, min_area=50)
    cc_vis = draw_bounding_boxes(
        cv2.cvtColor(stage7_input, cv2.COLOR_GRAY2BGR),
        cc_regions,
        color=(0, 200, 0),
    )
    stage7_ops.append({
        "name": "connected_components",
        "display_name": f"Connected Components ({len(cc_regions)} components)",
        "output_image": encode_to_base64(cc_vis),
        "parameters": {"min_area": 50, "connectivity": 8},
        "timing_ms": round((time.perf_counter() - t_cc) * 1000, 2),
        "explanation": "Label each connected group of foreground pixels as a separate component. Reports area and centroid for each.",
    })

    # Overlay on the resized original image
    t_ov = time.perf_counter()
    if len(resized.shape) == 2:
        overlay_base = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    else:
        overlay_base = resized.copy()
    overlay = draw_bounding_boxes(overlay_base, contour_regions, color=(0, 0, 255))
    tint = np.zeros_like(overlay)
    tint[stage7_input > 0] = (0, 0, 160)
    overlay = cv2.addWeighted(overlay, 0.8, tint, 0.2, 0)

    region_summary = [
        {
            "region": i + 1,
            "area": r.area,
            "centroid_x": round(r.centroid_x, 1),
            "centroid_y": round(r.centroid_y, 1),
            "bbox": [r.x, r.y, r.width, r.height],
        }
        for i, r in enumerate(contour_regions)
    ]
    stage7_ops.append({
        "name": "region_overlay",
        "display_name": f"Candidate Region Overlay ({len(contour_regions)} regions)",
        "output_image": encode_to_base64(overlay),
        "parameters": {"regions": region_summary},
        "timing_ms": round((time.perf_counter() - t_ov) * 1000, 2),
        "explanation": "Overlay detected candidate regions on the original (resized) image. Red boxes mark suspicious areas. These are DIP-identified candidates — not guaranteed defect ground truth.",
    })

    stages.append({
        "stage_number": 7,
        "stage_name": "Region Extraction",
        "stage_description": "Extract candidate regions from the morphological mask using contour detection and connected component analysis.",
        "input_image": encode_to_base64(stage7_input),
        "operations": stage7_ops,
        "primary_output": encode_to_base64(overlay),
        "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    })

    return {
        "original_image": original_b64,
        "stages": stages,
        "total_time_ms": round((time.perf_counter() - t_total) * 1000, 2),
    }

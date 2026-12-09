import base64
import io
import logging
import os
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
from fastapi import Depends, FastAPI, UploadFile, File, Form, Query, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from ultralytics import YOLO

from car_detection_logic import (
    DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT,
    DEFAULT_VERTICAL_CENTER_FLOOR,
    DEFAULT_VERTICAL_CENTER_SIGMA,
    DEFAULT_VERTICAL_CENTER_WEIGHT,
    OPERATOR_CONF,
    OPERATOR_IMGSZ,
    SHOT_VERTICAL_CENTERS,
    _bbox_metrics,
    _candidate_payload,
    _find_seam_edge_candidates,
    _map_crop_bbox_to_original,
    _operator_crop_region,
    _operator_target_x,
    _person_class_ids,
    _rank_car_candidates_xyxy,
    _select_refined_candidate,
    _select_verified_rolled_candidate,
    _vehicle_class_ids,
)

# Choose speed vs accuracy:
# - yolov8n.pt: fastest
# - yolov8s.pt: still fast, better accuracy
APP_VERSION = "0.1.24"
MODEL_PATH = "yolov8n.pt"
DEFAULT_IMGSZ = 1920
MAX_BATCH_FILES = 100
logger = logging.getLogger(__name__)
ShotType = Literal["a", "b", "c", "d", "other"]
SKIPPED_SHOT_TYPES = frozenset({"other"})
SHOT_TYPE_DESCRIPTION = (
    "Panorama type: a (high), b (standard), c (low), d (exterior with open doors, "
    "hood or tailgate), or other (skip decoding and inference). Type d uses "
    "its own expected bbox center Y of 0.535; b uses 0.56. Defaults to b. "
    "Never inferred from the filename."
)
OPERATOR_PRIOR_DESCRIPTION = (
    "Use the tallest detected person as an operator-direction cue. Enabled by "
    "default; adds up to a 5x multiplier opposite the operator. If no person is "
    "detected the multiplier is exactly 1. False skips person inference."
)
VERTICAL_CENTER_WEIGHT_DESCRIPTION = (
    "Strength of the bbox vertical-center bonus. 0 disables this bonus; "
    "1 gives up to a 2x area multiplier at the expected height for shot_type. "
    "Other position priors are controlled separately."
)
HORIZONTAL_CENTER_WEIGHT_DESCRIPTION = (
    "Bonus for bbox centers near the panorama midpoint or horizontal seam. "
    "Defaults to 0 (disabled); the operator-direction prior is controlled separately. Use for captures with known "
    "center/seam alignment; arbitrary panorama yaw changes this priority."
)
VERTICAL_CENTER_SIGMA_DESCRIPTION = (
    "Gaussian vertical-center prior, expressed as a fraction of image height. "
    "Defaults to 0.035. Smaller values favor a narrower band around "
    "the expected height for shot_type. The Gaussian multiplier is bounded "
    "below at 0.35 to preserve the influence of vehicle area. Calibrated on "
    "two raw exterior captures."
)

app = FastAPI(
    title="AVT Car Bounding Box YOLO API",
    description=(
        "Detects the main vehicle bounding box in regular and 360 panorama "
        "photos, with defaults tuned for raw exterior panoramas and a bounded "
        "operator-direction bonus. Cars, trucks and buses "
        "are always included; vans use these "
        "categories in the bundled model. Horizontal panorama seam boxes "
        "are represented with `wraps_x=true` "
        "and may return `bbox_xyxy[2] < bbox_xyxy[0]`."
    ),
    version=APP_VERSION,
)
app.state.model_ready = False

model = YOLO(MODEL_PATH)

# Vehicle passes always include every supported vehicle category; people use separate passes.
VEHICLE_CLASS_IDS = _vehicle_class_ids(model.names)
PERSON_CLASS_IDS = _person_class_ids(model.names)


class ImageSizeResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "w": 6080,
                    "h": 3040,
                }
            ]
        }
    )

    w: int = Field(..., description="Image width in pixels.", examples=[6080])
    h: int = Field(..., description="Image height in pixels.", examples=[3040])


class PingResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "healthy",
                }
            ]
        }
    )

    status: str = Field(..., description="Worker readiness status.", examples=["healthy"])


class HealthResponse(BaseModel):
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "examples": [
                {
                    "ok": True,
                    "model_ready": True,
                    "app_version": APP_VERSION,
                    "model": MODEL_PATH,
                    "vehicle_class_ids": [2, 5, 7],
                    "car_class_ids": [2, 5, 7],
                }
            ]
        }
    )

    ok: bool = Field(..., description="True when the model has warmed up and the worker can serve traffic.")
    model_ready: bool = Field(..., description="True after the startup warm-up inference succeeds.")
    app_version: str = Field(..., description="Application version served by this container.", examples=[APP_VERSION])
    model: str = Field(..., description="YOLO model weights path or name.", examples=[MODEL_PATH])
    vehicle_class_ids: List[int] = Field(
        ..., description="YOLO class ids always accepted as vehicle candidates.", examples=[[2, 5, 7]],
    )
    car_class_ids: List[int] = Field(
        ..., description="Legacy alias for vehicle_class_ids; includes cars, buses and trucks.", examples=[[2, 5, 7]],
    )


class DetectionOptions(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "conf": 0.25,
                    "imgsz": DEFAULT_IMGSZ,
                    "max_det": 300,
                    "candidate_limit": 10,
                    "draw_output": False,
                    "draw_suggestions": False,
                    "roll_verify": True,
                    "vertical_center_weight": DEFAULT_VERTICAL_CENTER_WEIGHT,
                    "horizontal_center_weight": DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT,
                    "vertical_center_sigma": DEFAULT_VERTICAL_CENTER_SIGMA,
                    "shot_type": "b",
                    "operator_prior": True,
                }
            ]
        }
    )

    conf: float = Field(
        0.25,
        ge=0.0,
        le=1.0,
        description="Minimum YOLO confidence threshold for vehicle detections.",
        examples=[0.25],
    )
    imgsz: int = Field(
        DEFAULT_IMGSZ,
        ge=320,
        le=1920,
        description="YOLO inference image size. Larger values can improve small-vehicle detection at higher cost.",
        examples=[DEFAULT_IMGSZ],
    )
    max_det: int = Field(
        300,
        ge=1,
        le=1000,
        description="Maximum number of raw YOLO detections to keep before app-level ranking.",
        examples=[300],
    )
    candidate_limit: int = Field(
        10,
        ge=0,
        le=100,
        description="Maximum number of suggestion boxes to draw when `draw_suggestions=true`.",
        examples=[10],
    )
    draw_output: bool = Field(
        False,
        description="When true, include a JPEG with the selected bbox drawn over the input image.",
        examples=[False],
    )
    draw_suggestions: bool = Field(
        False,
        description="When true and `draw_output=true`, draw candidate suggestion boxes as well.",
        examples=[False],
    )
    roll_verify: bool = Field(
        True,
        description=(
            "When true, rerun detection on a half-rolled panorama if first-pass "
            "detections touch the horizontal seam edges."
        ),
        examples=[True],
    )
    vertical_center_weight: float = Field(
        DEFAULT_VERTICAL_CENTER_WEIGHT,
        ge=0.0,
        le=4.0,
        description=VERTICAL_CENTER_WEIGHT_DESCRIPTION,
        examples=[DEFAULT_VERTICAL_CENTER_WEIGHT],
    )
    horizontal_center_weight: float = Field(
        DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT, ge=0.0, le=4.0,
        description=HORIZONTAL_CENTER_WEIGHT_DESCRIPTION, examples=[DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT, 1.0],
    )
    vertical_center_sigma: Optional[float] = Field(
        DEFAULT_VERTICAL_CENTER_SIGMA, ge=0.01, le=0.5,
        description=VERTICAL_CENTER_SIGMA_DESCRIPTION, examples=[DEFAULT_VERTICAL_CENTER_SIGMA],
    )
    shot_type: ShotType = Field("b", description=SHOT_TYPE_DESCRIPTION)
    operator_prior: bool = Field(True, description=OPERATOR_PRIOR_DESCRIPTION)


class BatchDetectionOptions(DetectionOptions):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "conf": 0.25,
                    "imgsz": DEFAULT_IMGSZ,
                    "max_det": 300,
                    "candidate_limit": 10,
                    "chunk_size": 8,
                    "draw_output": False,
                    "draw_suggestions": False,
                    "roll_verify": True,
                    "vertical_center_weight": DEFAULT_VERTICAL_CENTER_WEIGHT,
                    "horizontal_center_weight": DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT,
                    "vertical_center_sigma": DEFAULT_VERTICAL_CENTER_SIGMA,
                    "shot_type": "b",
                    "operator_prior": True,
                }
            ]
        }
    )

    chunk_size: int = Field(
        8,
        ge=1,
        le=32,
        description="Number of uploaded images to send to YOLO in one batch inference call.",
        examples=[8],
    )


class DetectionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "filename": "b04.jpg",
                    "image_size": {"w": 6080, "h": 3040},
                    "app_version": APP_VERSION,
                    "bbox_xyxy": [
                        5503.612548828125,
                        1325.8834228515625,
                        850.34619140625,
                        2058.998291015625,
                    ],
                    "confidence": 0.8547395467758179,
                    "wraps_x": True,
                    "status": "selected",
                    "operator_prior_applied": True,
                },
                {
                    "filename": "empty-parking.jpg",
                    "image_size": {"w": 1920, "h": 960},
                    "app_version": APP_VERSION,
                    "bbox_xyxy": None,
                    "confidence": None,
                    "wraps_x": False,
                    "status": "not_detected",
                    "operator_prior_applied": False,
                },
            ]
        }
    )

    filename: Optional[str] = Field(None, description="Original uploaded filename.", examples=["b04.jpg"])
    image_size: Optional[ImageSizeResponse] = Field(..., description="Decoded input image size; null for skipped shots.")
    app_version: str = Field(..., description="Application version served by this container.", examples=[APP_VERSION])
    status: Literal["selected", "not_detected", "skipped"] = Field(
        ..., description="Whether a vehicle was selected, absent, or the shot was excluded by metadata.",
    )
    operator_prior_applied: bool = Field(
        ..., description="True when a detected person supplied the direction bonus used for selection.",
    )
    skip_reason: Optional[Literal["other"]] = Field(
        None, description="Shot type excluded before image decoding and inference.",
    )
    bbox_xyxy: Optional[List[float]] = Field(
        None,
        description=(
            "Selected main-vehicle bbox as `[xMin, yMin, xMax, yMax]` pixel coordinates. "
            "If `wraps_x=true`, the bbox crosses the panorama seam and `xMax` may be less than `xMin`."
        ),
        examples=[[5503.612548828125, 1325.8834228515625, 850.34619140625, 2058.998291015625]],
    )
    confidence: Optional[float] = Field(
        None,
        description="YOLO confidence for the selected detection, or null when no vehicle is detected.",
        examples=[0.8547395467758179],
    )
    wraps_x: bool = Field(..., description="True when the returned bbox crosses the horizontal panorama seam.")
    output_image_mime_type: Optional[str] = Field(
        None,
        description="MIME type for `output_image_base64`; present only when `draw_output=true`.",
        examples=["image/jpeg"],
    )
    output_image_base64: Optional[str] = Field(
        None,
        description="Base64 JPEG with detection overlays; present only when `draw_output=true`.",
        examples=["/9j/4AAQSkZJRgABAQAAAQABAAD..."],
    )


class DetectionErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "filename": "broken.jpg",
                    "error": "Invalid image file",
                }
            ]
        }
    )

    filename: Optional[str] = Field(None, description="Original uploaded filename when available.")
    error: str = Field(..., description="Per-file validation error message.")


class BatchDetectionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "count": 2,
                    "items": [
                        {
                            "filename": "b04.jpg",
                            "image_size": {"w": 6080, "h": 3040},
                            "app_version": APP_VERSION,
                            "bbox_xyxy": [
                                5503.612548828125,
                                1325.8834228515625,
                                850.34619140625,
                                2058.998291015625,
                            ],
                            "confidence": 0.8547395467758179,
                            "wraps_x": True,
                            "status": "selected",
                            "operator_prior_applied": True,
                        },
                        {
                            "filename": "broken.jpg",
                            "error": "Invalid image file",
                        },
                    ],
                }
            ]
        }
    )

    count: int = Field(..., description="Number of uploaded files represented in `items`.")
    items: List[Union[DetectionResponse, DetectionErrorResponse]] = Field(
        ...,
        description="Detection results in upload order. Invalid files return an error item.",
    )


def _decode_image_bytes(data: bytes) -> Tuple[np.ndarray, int, int]:
    if not data:
        raise ValueError("Empty file")

    try:
        with Image.open(io.BytesIO(data)) as img:
            rgb_img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image file") from exc

    img_w, img_h = rgb_img.size
    return np.array(rgb_img), img_w, img_h


async def _load_upload_image(upload: UploadFile) -> Tuple[np.ndarray, int, int]:
    return _decode_image_bytes(await upload.read())


def _result_to_payload(
    result,
    img_w: int,
    img_h: int,
    vertical_center_weight: float = DEFAULT_VERTICAL_CENTER_WEIGHT,
    horizontal_center_weight: float = DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    *,
    vertical_center_target: float = SHOT_VERTICAL_CENTERS["b"],
    vertical_center_floor: float = DEFAULT_VERTICAL_CENTER_FLOOR,
    operator_target_x: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if result.boxes is None or len(result.boxes) == 0:
        return {"bbox_xyxy": None, "confidence": None, "wraps_x": False}, []

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy()

    ranked = _rank_car_candidates_xyxy(
        xyxy, confs, img_w, img_h, vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight, vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target, vertical_center_floor=vertical_center_floor,
        operator_target_x=operator_target_x,
    )
    i = ranked[0][0]
    best_conf = float(confs[i])
    x1, y1, x2, y2 = map(float, xyxy[i])

    cars = [
        _candidate_payload(
            rank, idx, xyxy[idx], confs[idx], score, img_w, img_h,
            label=model.names[int(class_ids[idx])],
        )
        for rank, (idx, score) in enumerate(ranked, start=1)
    ]
    main_car = {
        "bbox_xyxy": [x1, y1, x2, y2],
        "confidence": best_conf,
        "wraps_x": _bbox_metrics(x1, y1, x2, y2, img_w, img_h)["wraps_x"],
    }

    return main_car, cars


def _predict_car_result(
    img_array: np.ndarray,
    conf: float,
    imgsz: int,
    max_det: int,
):
    results = model.predict(
        source=img_array,
        conf=conf,
        imgsz=imgsz,
        max_det=max_det,
        classes=VEHICLE_CLASS_IDS,
        verbose=False,
    )
    return results[0]


def _predict_operator_target_x(img_array: np.ndarray, img_w: int, img_h: int) -> Optional[float]:
    """Infer the operator direction, including people split across the seam.

    Keep this inference separate from vehicles: the calibrated person size and
    confidence do not change when callers override vehicle detection settings.
    """
    if not PERSON_CLASS_IDS:
        return None
    passes = []
    for shift in (0, img_w // 2):
        source = np.roll(img_array, shift=shift, axis=1) if shift else img_array
        result = model.predict(
            source=source, conf=OPERATOR_CONF, imgsz=OPERATOR_IMGSZ,
            max_det=300, classes=PERSON_CLASS_IDS, verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            passes.append({"shift": shift, "boxes": [], "confs": []})
        else:
            passes.append({
                "shift": shift,
                "boxes": result.boxes.xyxy.cpu().numpy().tolist(),
                "confs": result.boxes.conf.cpu().numpy().tolist(),
            })
    return _operator_target_x(passes, img_w, img_h)


def _rolled_verify_payload(
    img_array: np.ndarray,
    img_w: int,
    img_h: int,
    candidates: List[Dict[str, Any]],
    conf: float,
    imgsz: int,
    max_det: int,
    vertical_center_weight: float = DEFAULT_VERTICAL_CENTER_WEIGHT,
    horizontal_center_weight: float = DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    *,
    vertical_center_target: float = SHOT_VERTICAL_CENTERS["b"],
    vertical_center_floor: float = DEFAULT_VERTICAL_CENTER_FLOOR,
    operator_target_x: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    edge_candidates = _find_seam_edge_candidates(candidates, img_w, img_h)
    if not edge_candidates:
        return None

    shift = img_w // 2
    rolled_img = np.roll(img_array, shift=shift, axis=1)
    rolled_result = _predict_car_result(rolled_img, conf, imgsz, max_det)
    _, rolled_candidates = _result_to_payload(
        rolled_result, img_w, img_h, vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight, vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target, vertical_center_floor=vertical_center_floor,
        operator_target_x=operator_target_x,
    )
    if not rolled_candidates:
        return None

    return _select_verified_rolled_candidate(
        rolled_candidates,
        edge_candidates,
        img_w,
        img_h,
        shift,
        main_candidate=candidates[0],
        vertical_center_weight=vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight,
        vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target, vertical_center_floor=vertical_center_floor,
        operator_target_x=operator_target_x,
    )


def _crop_refinement_payload(
    img_array: np.ndarray,
    img_w: int,
    img_h: int,
    main_payload: Dict[str, Any],
    conf: float,
    imgsz: int,
    max_det: int,
    vertical_center_weight: float,
    *,
    horizontal_center_weight: float,
    vertical_center_sigma: Optional[float],
    vertical_center_target: float,
    operator_target_x: Optional[float],
) -> Dict[str, Any]:
    """Add a closer vehicle pass for 2:1 panoramas with an operator direction."""
    region = _operator_crop_region(img_w, img_h, operator_target_x, vertical_center_target)
    if region is None:
        return main_payload
    left, top, width, height = region
    right = left + width
    if right <= img_w:
        crop = img_array[top:top + height, left:right]
    else:
        crop = np.concatenate((img_array[top:top + height, left:],
                               img_array[top:top + height, :right - img_w]), axis=1)
    try:
        result = _predict_car_result(np.ascontiguousarray(crop), conf, imgsz, max_det)
    except Exception:
        # Optional refinement must not turn a completed detection into HTTP 500.
        logger.exception("Vehicle crop inference failed; retaining the original detection")
        return main_payload
    if result.boxes is None or len(result.boxes) == 0:
        return main_payload
    boxes, confidences = [], []
    for box, confidence in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
        mapped = _map_crop_bbox_to_original(box, region, img_w)
        if mapped is not None:
            boxes.append(mapped)
            confidences.append(float(confidence))
    return _select_refined_candidate(
        main_payload, boxes, confidences, img_w, img_h, vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight,
        vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target,
        operator_target_x=operator_target_x,
    )


def _draw_bbox(draw: ImageDraw.ImageDraw, bbox_xyxy, img_w: int, color, line_width: int) -> None:
    x1, y1, x2, y2 = bbox_xyxy
    if x2 < x1:
        draw.rectangle((x1, y1, img_w - 1, y2), outline=color, width=line_width)
        draw.rectangle((0, y1, x2, y2), outline=color, width=line_width)
    else:
        draw.rectangle(tuple(bbox_xyxy), outline=color, width=line_width)


def _draw_bbox_image_base64(
    img_array: np.ndarray,
    bbox_xyxy,
    suggestion_bboxes: List[List[float]],
) -> str:
    image = Image.fromarray(img_array)
    img_w, _ = image.size

    if bbox_xyxy is not None or suggestion_bboxes:
        draw = ImageDraw.Draw(image)
        line_width = max(4, min(image.size) // 250)
        for suggestion_bbox in suggestion_bboxes:
            _draw_bbox(draw, suggestion_bbox, img_w, (255, 190, 0), line_width)
        if bbox_xyxy is not None:
            _draw_bbox(draw, bbox_xyxy, img_w, (255, 0, 0), line_width + 2)

    output = io.BytesIO()
    image.save(output, format="JPEG", quality=90)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _health_payload():
    return {
        "ok": app.state.model_ready,
        "model_ready": app.state.model_ready,
        "app_version": APP_VERSION,
        "model": MODEL_PATH,
        "vehicle_class_ids": VEHICLE_CLASS_IDS,
        "car_class_ids": VEHICLE_CLASS_IDS,
    }


def _detection_options(
    conf: float = Query(
        0.25,
        ge=0.0,
        le=1.0,
        description="Minimum YOLO confidence threshold for vehicle detections.",
        examples=[0.25],
    ),
    imgsz: int = Query(
        DEFAULT_IMGSZ,
        ge=320,
        le=1920,
        description="YOLO inference image size. Larger values can improve small-vehicle detection at higher cost.",
        examples=[DEFAULT_IMGSZ],
    ),
    max_det: int = Query(
        300,
        ge=1,
        le=1000,
        description="Maximum number of raw YOLO detections to keep before app-level ranking.",
        examples=[300],
    ),
    candidate_limit: int = Query(
        10,
        ge=0,
        le=100,
        description="Maximum number of suggestion boxes to draw when `draw_suggestions=true`.",
        examples=[10],
    ),
    draw_output: bool = Query(
        False,
        description="When true, include a JPEG with the selected bbox drawn over the input image.",
        examples=[False],
    ),
    draw_suggestions: bool = Query(
        False,
        description="When true and `draw_output=true`, draw candidate suggestion boxes as well.",
        examples=[False],
    ),
    roll_verify: bool = Query(
        True,
        description=(
            "When true, rerun detection on a half-rolled panorama if first-pass "
            "detections touch the horizontal seam edges."
        ),
        examples=[True],
    ),
    vertical_center_weight: float = Query(
        DEFAULT_VERTICAL_CENTER_WEIGHT,
        ge=0.0,
        le=4.0,
        description=VERTICAL_CENTER_WEIGHT_DESCRIPTION,
        examples=[DEFAULT_VERTICAL_CENTER_WEIGHT],
    ),
    horizontal_center_weight: float = Query(
        DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT, ge=0.0, le=4.0,
        description=HORIZONTAL_CENTER_WEIGHT_DESCRIPTION, examples=[DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT, 1.0],
    ),
    vertical_center_sigma: Optional[float] = Query(
        DEFAULT_VERTICAL_CENTER_SIGMA, ge=0.01, le=0.5,
        description=VERTICAL_CENTER_SIGMA_DESCRIPTION, examples=[DEFAULT_VERTICAL_CENTER_SIGMA],
    ),
    shot_type: Annotated[ShotType, Query(description=SHOT_TYPE_DESCRIPTION)] = "b",
    operator_prior: bool = Query(True, description=OPERATOR_PRIOR_DESCRIPTION),
) -> DetectionOptions:
    return DetectionOptions(
        conf=conf,
        imgsz=imgsz,
        max_det=max_det,
        candidate_limit=candidate_limit,
        draw_output=draw_output,
        draw_suggestions=draw_suggestions,
        roll_verify=roll_verify,
        vertical_center_weight=vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight,
        vertical_center_sigma=vertical_center_sigma,
        shot_type=shot_type,
        operator_prior=operator_prior,
    )


def _batch_detection_options(
    conf: float = Query(
        0.25,
        ge=0.0,
        le=1.0,
        description="Minimum YOLO confidence threshold for vehicle detections.",
        examples=[0.25],
    ),
    imgsz: int = Query(
        DEFAULT_IMGSZ,
        ge=320,
        le=1920,
        description="YOLO inference image size. Larger values can improve small-vehicle detection at higher cost.",
        examples=[DEFAULT_IMGSZ],
    ),
    max_det: int = Query(
        300,
        ge=1,
        le=1000,
        description="Maximum number of raw YOLO detections to keep before app-level ranking.",
        examples=[300],
    ),
    candidate_limit: int = Query(
        10,
        ge=0,
        le=100,
        description="Maximum number of suggestion boxes to draw when `draw_suggestions=true`.",
        examples=[10],
    ),
    chunk_size: int = Query(
        8,
        ge=1,
        le=32,
        description="Number of uploaded images to send to YOLO in one batch inference call.",
        examples=[8],
    ),
    draw_output: bool = Query(
        False,
        description="When true, include a JPEG with the selected bbox drawn over the input image.",
        examples=[False],
    ),
    draw_suggestions: bool = Query(
        False,
        description="When true and `draw_output=true`, draw candidate suggestion boxes as well.",
        examples=[False],
    ),
    roll_verify: bool = Query(
        True,
        description=(
            "When true, rerun detection on a half-rolled panorama if first-pass "
            "detections touch the horizontal seam edges."
        ),
        examples=[True],
    ),
    vertical_center_weight: float = Query(
        DEFAULT_VERTICAL_CENTER_WEIGHT,
        ge=0.0,
        le=4.0,
        description=VERTICAL_CENTER_WEIGHT_DESCRIPTION,
        examples=[DEFAULT_VERTICAL_CENTER_WEIGHT],
    ),
    horizontal_center_weight: float = Query(
        DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT, ge=0.0, le=4.0,
        description=HORIZONTAL_CENTER_WEIGHT_DESCRIPTION, examples=[DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT, 1.0],
    ),
    vertical_center_sigma: Optional[float] = Query(
        DEFAULT_VERTICAL_CENTER_SIGMA, ge=0.01, le=0.5,
        description=VERTICAL_CENTER_SIGMA_DESCRIPTION, examples=[DEFAULT_VERTICAL_CENTER_SIGMA],
    ),
    shot_type: Annotated[ShotType, Query(description=SHOT_TYPE_DESCRIPTION)] = "b",
    operator_prior: bool = Query(True, description=OPERATOR_PRIOR_DESCRIPTION),
) -> BatchDetectionOptions:
    return BatchDetectionOptions(
        conf=conf,
        imgsz=imgsz,
        max_det=max_det,
        candidate_limit=candidate_limit,
        chunk_size=chunk_size,
        draw_output=draw_output,
        draw_suggestions=draw_suggestions,
        roll_verify=roll_verify,
        vertical_center_weight=vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight,
        vertical_center_sigma=vertical_center_sigma,
        shot_type=shot_type,
        operator_prior=operator_prior,
    )


@app.on_event("startup")
def warm_up_model():
    # Warm inference at the default size before the worker starts taking traffic. This reduces
    # first-request latency spikes and helps Runpod only route to actually-ready workers.
    warmup_image = np.zeros((DEFAULT_IMGSZ, DEFAULT_IMGSZ, 3), dtype=np.uint8)
    model.predict(
        source=warmup_image,
        conf=0.25,
        imgsz=DEFAULT_IMGSZ,
        classes=VEHICLE_CLASS_IDS,
        verbose=False,
    )
    if PERSON_CLASS_IDS:
        model.predict(
            source=np.zeros((OPERATOR_IMGSZ, OPERATOR_IMGSZ, 3), dtype=np.uint8),
            conf=OPERATOR_CONF, imgsz=OPERATOR_IMGSZ, classes=PERSON_CLASS_IDS,
            verbose=False,
        )
    app.state.model_ready = True


@app.get(
    "/ping",
    response_model=PingResponse,
    tags=["Health"],
    summary="Check worker readiness",
    responses={
        503: {
            "description": "Model is still warming up.",
            "content": {
                "application/json": {
                    "example": {"detail": "Model warming up"},
                }
            },
        }
    },
)
def ping():
    if not app.state.model_ready:
        raise HTTPException(status_code=503, detail="Model warming up")
    return {"status": "healthy"}


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Return model and container health metadata",
)
def health():
    return _health_payload()


def _build_detection_response(
    filename: Optional[str],
    img_array: np.ndarray,
    img_w: int,
    img_h: int,
    result,
    draw_output: bool,
    candidate_limit: int,
    draw_suggestions: bool,
    roll_verify: bool,
    conf: float,
    imgsz: int,
    max_det: int,
    vertical_center_weight: float = DEFAULT_VERTICAL_CENTER_WEIGHT,
    horizontal_center_weight: float = DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    *,
    shot_type: ShotType = "b",
    operator_prior: bool = True,
):
    # No vehicle candidates means no direction cue can affect this image.
    operator_target_x = None
    if operator_prior and result.boxes is not None and len(result.boxes) > 0:
        operator_target_x = _predict_operator_target_x(img_array, img_w, img_h)
    vertical_center_target = SHOT_VERTICAL_CENTERS[shot_type]
    detection_payload, candidates = _result_to_payload(
        result, img_w, img_h, vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight, vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target,
        operator_target_x=operator_target_x,
    )
    if roll_verify:
        verified_payload = _rolled_verify_payload(
            img_array,
            img_w,
            img_h,
            candidates,
            conf,
            imgsz,
            max_det,
            vertical_center_weight,
            horizontal_center_weight=horizontal_center_weight,
            vertical_center_sigma=vertical_center_sigma,
            vertical_center_target=vertical_center_target,
            operator_target_x=operator_target_x,
        )
        if verified_payload is not None:
            detection_payload = verified_payload

    detection_payload = _crop_refinement_payload(
        img_array, img_w, img_h, detection_payload, conf, imgsz, max_det,
        vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight,
        vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target,
        operator_target_x=operator_target_x,
    )

    payload = {
        "filename": filename,
        "image_size": {"w": img_w, "h": img_h},
        "app_version": APP_VERSION,
        "status": "selected" if detection_payload["bbox_xyxy"] is not None else "not_detected",
        "operator_prior_applied": operator_target_x is not None,
        **detection_payload,
    }

    if draw_output:
        suggestion_bboxes = []
        if draw_suggestions:
            suggestion_bboxes = [
                car["bbox_xyxy"]
                for car in candidates[: max(0, candidate_limit)]
            ]
        payload["output_image_mime_type"] = "image/jpeg"
        payload["output_image_base64"] = _draw_bbox_image_base64(
            img_array,
            payload["bbox_xyxy"],
            suggestion_bboxes,
        )

    return payload


def _skipped_detection_response(filename: Optional[str], shot_type: ShotType) -> Dict[str, Any]:
    return {
        "filename": filename,
        "image_size": None,
        "app_version": APP_VERSION,
        "status": "skipped",
        "skip_reason": shot_type,
        "bbox_xyxy": None,
        "confidence": None,
        "wraps_x": False,
        "operator_prior_applied": False,
    }


@app.post(
    "/detect",
    response_model=DetectionResponse,
    response_model_exclude_unset=True,
    tags=["Detection"],
    summary="Detect the main vehicle in one image",
    description=(
        "Accepts one uploaded image, runs YOLO vehicle detection, ranks detections "
        "by visible area with bounded shot-height and operator-direction priors, and optionally verifies "
        "seam-wrapped vehicles by rerunning detection on a half-rolled panorama. "
        "Verified vehicles compete with the first-pass selection using the same score."
    ),
    responses={
        400: {
            "description": "The uploaded file is empty or is not a valid image.",
            "content": {
                "application/json": {
                    "examples": {
                        "empty": {"value": {"detail": "Empty file"}},
                        "invalid": {"value": {"detail": "Invalid image file"}},
                    }
                }
            },
        }
    },
)
async def detect(
    options: DetectionOptions = Depends(_detection_options),
    file: UploadFile = File(
        ...,
        description="Input vehicle image. JPEG and PNG are supported by Pillow decoding.",
    ),
):
    if options.shot_type in SKIPPED_SHOT_TYPES:
        return _skipped_detection_response(file.filename, options.shot_type)
    try:
        img_array, img_w, img_h = await _load_upload_image(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Run inference. Setting classes speeds up and reduces false positives.
    result = _predict_car_result(img_array, options.conf, options.imgsz, options.max_det)

    return _build_detection_response(
        file.filename,
        img_array,
        img_w,
        img_h,
        result,
        options.draw_output,
        options.candidate_limit,
        options.draw_suggestions,
        options.roll_verify,
        options.conf,
        options.imgsz,
        options.max_det,
        options.vertical_center_weight,
        horizontal_center_weight=options.horizontal_center_weight,
        vertical_center_sigma=options.vertical_center_sigma,
        shot_type=options.shot_type,
        operator_prior=options.operator_prior,
    )


@app.post(
    "/detect-batch",
    response_model=BatchDetectionResponse,
    response_model_exclude_unset=True,
    tags=["Detection"],
    summary="Detect the main vehicle in multiple images",
    description=(
        "Accepts multiple uploaded images and returns one item per file in upload "
        "order. Invalid files are reported as per-file error items while valid "
        "files continue through YOLO inference. Vehicles are ranked by visible area "
        "with the same shot-height and operator-direction priors as /detect. "
        "Optional multipart shot_types override the shared shot_type in upload order."
    ),
    responses={
        400: {
            "description": "No files were uploaded or the batch exceeded the configured limit.",
            "content": {
                "application/json": {
                    "examples": {
                        "none": {"value": {"detail": "No files uploaded"}},
                        "too_many": {"value": {"detail": f"Too many files; max {MAX_BATCH_FILES}"}},
                    }
                }
            },
        }
    },
)
async def detect_batch(
    options: BatchDetectionOptions = Depends(_batch_detection_options),
    files: List[UploadFile] = File(
        ...,
        description=f"Input vehicle images. Up to {MAX_BATCH_FILES} files are accepted.",
    ),
    shot_types: Optional[List[ShotType]] = Form(
        None, description="Optional semantic types in upload order; supply exactly one per file.",
    ),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files; max {MAX_BATCH_FILES}",
        )

    if shot_types is not None and len(shot_types) != len(files):
        raise HTTPException(status_code=422, detail="shot_types must contain exactly one type per file")
    responses = [None] * len(files)

    for start in range(0, len(files), options.chunk_size):
        chunk_files = files[start : start + options.chunk_size]
        chunk_arrays = []
        chunk_meta = []

        for idx, upload in enumerate(chunk_files, start=start):
            shot_type = shot_types[idx] if shot_types is not None else options.shot_type
            if shot_type in SKIPPED_SHOT_TYPES:
                responses[idx] = _skipped_detection_response(upload.filename, shot_type)
                continue
            try:
                img_array, img_w, img_h = await _load_upload_image(upload)
            except ValueError as exc:
                responses[idx] = {
                    "filename": upload.filename,
                    "error": str(exc),
                }
                continue

            chunk_arrays.append(img_array)
            chunk_meta.append(
                {
                    "response_index": idx,
                    "filename": upload.filename,
                    "img_array": img_array,
                    "w": img_w,
                    "h": img_h,
                    "shot_type": shot_type,
                }
            )

        if not chunk_arrays:
            continue

        results = model.predict(
            source=chunk_arrays,
            conf=options.conf,
            imgsz=options.imgsz,
            max_det=options.max_det,
            classes=VEHICLE_CLASS_IDS,
            verbose=False,
        )

        for meta, result in zip(chunk_meta, results):
            responses[meta["response_index"]] = _build_detection_response(
                meta["filename"],
                meta["img_array"],
                meta["w"],
                meta["h"],
                result,
                options.draw_output,
                options.candidate_limit,
                options.draw_suggestions,
                options.roll_verify,
                options.conf,
                options.imgsz,
                options.max_det,
                options.vertical_center_weight,
                horizontal_center_weight=options.horizontal_center_weight,
                vertical_center_sigma=options.vertical_center_sigma,
                shot_type=meta["shot_type"],
                operator_prior=options.operator_prior,
            )

    return {"count": len(responses), "items": responses}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


DEFAULT_VERTICAL_CENTER_WEIGHT = 1.0
DEFAULT_HORIZONTAL_CENTER_WEIGHT = 1.0
DEFAULT_VERTICAL_CENTER_SIGMA = 0.035
DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT = 0.0
DEFAULT_VERTICAL_CENTER_FLOOR = 0.35
SHOT_VERTICAL_CENTERS = {"a": 0.65, "b": 0.56, "c": 0.49, "d": 0.535}
OPERATOR_IMGSZ = 1280
OPERATOR_CONF = 0.25
OPERATOR_CENTER_WEIGHT = 4.0
OPERATOR_CENTER_SIGMA = 0.125
OPERATOR_ANCHOR_BLEND = 0.25
VEHICLE_CLASS_NAMES = frozenset({"car", "truck", "bus", "van"})
SEAM_EDGE_FRACTION = 0.03
SEAM_MIN_EDGE_AREA_FRACTION = 0.004
SEAM_MIN_HORIZONTAL_OVERLAP = 0.35
SEAM_MIN_VERTICAL_OVERLAP = 0.45


def _vehicle_class_ids(model_names: Mapping[int, str]) -> List[int]:
    """Resolve all supported vehicle classes from model metadata.

    COCO models expose car, bus and truck, with no separate van class. Also
    accept an explicit van label if a future model supplies one. Never fall
    back to arbitrary class IDs for an unrecognized model.
    """
    class_ids = sorted(i for i, name in model_names.items() if name in VEHICLE_CLASS_NAMES)
    if not class_ids:
        raise ValueError("Model has no supported vehicle classes (car, truck, bus, van)")
    return class_ids


def _person_class_ids(model_names: Mapping[int, str]) -> List[int]:
    """Resolve person categories without assuming COCO class IDs.

    Models without a person class can still detect vehicles; their operator
    inference is skipped and selection receives no operator-direction bonus.
    """
    return sorted(i for i, name in model_names.items() if name == "person")


def _operator_target_x(
    person_passes: Sequence[Mapping[str, Any]],
    img_w: int,
    img_h: int,
) -> Optional[float]:
    """Infer a normalized target heading from the tallest detected person.

    Each pass contains native, non-wrapped `boxes`, `confs`, and its horizontal
    `shift` in pixels. Centers are mapped to the original panorama before the
    opposite heading is blended 25% toward its offset from the nearest center
    or seam anchor. Equal-height detections keep the earlier pass/candidate.
    This is a geometric cue, not identification of the photographer. Missing
    or invalid person detections produce None, which disables the bonus.
    """
    if img_w <= 0 or img_h <= 0:
        return None
    tallest_height = 0.0
    person_x = None
    for prediction in person_passes:
        try:
            shift = float(prediction.get("shift", 0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(shift):
            continue
        for box, confidence in zip(prediction.get("boxes", ()), prediction.get("confs", ())):
            try:
                x1, y1, x2, y2 = map(float, box)
                confidence = float(confidence)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2, confidence)):
                continue
            if confidence < OPERATOR_CONF or confidence > 1.0 or x2 <= x1 or y2 <= y1:
                continue
            height = (y2 - y1) / img_h
            if height > tallest_height:
                tallest_height = height
                person_x = ((x1 + x2) / 2.0 - shift) % img_w / img_w
    if person_x is None:
        return None
    opposite = (person_x + 0.5) % 1.0
    anchor = 0.5 if math.cos(2.0 * math.pi * person_x) >= 0.0 else 0.0
    offset = (opposite - anchor + 0.5) % 1.0 - 0.5
    return (anchor + OPERATOR_ANCHOR_BLEND * offset) % 1.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _bbox_metrics(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
) -> Dict[str, Any]:
    """Calculate normalized bbox geometry for a panorama image.

    Inputs are an `xyxy` bbox and the source image size. X and Y coordinates are
    clamped into the image bounds before measurement. If `x2 < x1`, the bbox is
    treated as crossing the horizontal panorama seam, so width and area are
    measured as the visible right-edge segment plus the visible left-edge
    segment.

    Returns a dict with pixel `area`, `width`, `height`, `center_xy`, and a
    `wraps_x` flag.
    """
    x1c = _clamp(x1, 0.0, float(img_w))
    x2c = _clamp(x2, 0.0, float(img_w))
    y1c = _clamp(y1, 0.0, float(img_h))
    y2c = _clamp(y2, 0.0, float(img_h))

    wraps_x = x2c < x1c
    if wraps_x:
        width = max(0.0, float(img_w) - x1c) + max(0.0, x2c)
        cx = (x1c + width / 2.0) % float(img_w) if img_w > 0 else 0.0
    else:
        width = max(0.0, x2c - x1c)
        cx = (x1c + x2c) / 2.0

    height = max(0.0, y2c - y1c)
    cy = (y1c + y2c) / 2.0
    area = width * height

    return {
        "area": area,
        "width": width,
        "height": height,
        "center_xy": [cx, cy],
        "wraps_x": wraps_x,
    }


def _main_car_score(
    metrics: Dict[str, Any],
    img_h: int,
    vertical_center_weight: float,
    *,
    img_w: Optional[int] = None,
    horizontal_center_weight: float = DEFAULT_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    vertical_center_target: float = 0.5,
    vertical_center_floor: float = 0.0,
    operator_target_x: Optional[float] = None,
) -> float:
    """Combine visible area with configurable raw-panorama position priors.

    At the requested vertical center the area multiplier is
    `1 + vertical_center_weight`; it decreases linearly with distance from that
    center. The Gaussian attenuates scores down to `vertical_center_floor`, with
    sigma and the target measured as fractions of image height. Defaults retain
    the previous mid-height Gaussian with no floor. The horizontal bonus peaks equally at the image center
    and panorama seam, falling to zero at quarter-width positions. It requires
    coordinates in the original image, including a circular center for wrapped
    boxes. Raw-panorama priors are enabled by default. Callers can explicitly
    disable them with horizontal weight zero and sigma None; a vertical weight
    of zero then restores area-only ranking when no operator target is supplied.
    An operator target adds a bounded 1x..5x circular-heading multiplier. None
    leaves the score unchanged; this target must use original image coordinates.
    """
    if img_h <= 0:
        return 0.0
    if not math.isfinite(vertical_center_target) or not 0.0 <= vertical_center_target <= 1.0:
        raise ValueError("vertical_center_target must be finite and between 0 and 1")
    if not math.isfinite(vertical_center_floor) or not 0.0 <= vertical_center_floor <= 1.0:
        raise ValueError("vertical_center_floor must be finite and between 0 and 1")
    center_distance = _clamp(
        abs(2.0 * metrics["center_xy"][1] / img_h - 2.0 * vertical_center_target), 0.0, 1.0,
    )
    score = float(metrics["area"]) * (1.0 + vertical_center_weight * (1.0 - center_distance))
    if vertical_center_sigma is not None:
        if not math.isfinite(vertical_center_sigma) or vertical_center_sigma <= 0.0:
            raise ValueError("vertical_center_sigma must be finite and positive")
        offset = (metrics["center_xy"][1] / img_h - vertical_center_target) / vertical_center_sigma
        score *= vertical_center_floor + (1.0 - vertical_center_floor) * math.exp(-0.5 * offset * offset)
    if horizontal_center_weight != 0.0:
        if img_w is None or img_w <= 0:
            raise ValueError("Positive img_w is required for horizontal centering")
        center_x = (metrics["center_xy"][0] / img_w) % 1.0
        distance = min(center_x, abs(center_x - 0.5), 1.0 - center_x)
        bonus = _clamp(1.0 - 4.0 * distance, 0.0, 1.0)
        score *= 1.0 + horizontal_center_weight * bonus
    if operator_target_x is not None:
        if not math.isfinite(operator_target_x):
            raise ValueError("operator_target_x must be finite")
        if img_w is None or img_w <= 0:
            raise ValueError("Positive img_w is required for operator direction")
        center_x = (metrics["center_xy"][0] / img_w) % 1.0
        delta = abs(center_x - operator_target_x % 1.0)
        distance = min(delta, 1.0 - delta)
        score *= 1.0 + OPERATOR_CENTER_WEIGHT * math.exp(-0.5 * (distance / OPERATOR_CENTER_SIGMA) ** 2)
    return score


def _rank_car_candidates_xyxy(
    boxes_xyxy: Sequence[Sequence[float]],
    confs: Sequence[float],
    img_w: int,
    img_h: int,
    vertical_center_weight: float = DEFAULT_VERTICAL_CENTER_WEIGHT,
    *,
    horizontal_center_weight: float = DEFAULT_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    vertical_center_target: float = 0.5,
    vertical_center_floor: float = 0.0,
    operator_target_x: Optional[float] = None,
) -> List[Tuple[int, float]]:
    """Rank YOLO car detections by likely main-car priority.

    Inputs are parallel sequences of YOLO `xyxy` boxes and confidence values,
    plus the source image size used to measure wrapped and non-wrapped box area.

    Returns `(box_index, priority_score)` pairs sorted descending. Visible area
    receives a bounded vertical-center bonus and the configured position
    priors; confidence only breaks score ties.
    """
    ranked = []
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        metrics = _bbox_metrics(
            float(x1),
            float(y1),
            float(x2),
            float(y2),
            img_w,
            img_h,
        )
        ranked.append((i, _main_car_score(
            metrics, img_h, vertical_center_weight, img_w=img_w,
            horizontal_center_weight=horizontal_center_weight,
            vertical_center_sigma=vertical_center_sigma,
            vertical_center_target=vertical_center_target,
            vertical_center_floor=vertical_center_floor,
            operator_target_x=operator_target_x,
        )))

    return sorted(
        ranked,
        key=lambda item: (item[1], float(confs[item[0]])),
        reverse=True,
    )


def _pick_main_car_xyxy(
    boxes_xyxy: Sequence[Sequence[float]],
    confs: Sequence[float],
    img_w: int,
    img_h: int,
    vertical_center_weight: float = DEFAULT_VERTICAL_CENTER_WEIGHT,
    *,
    horizontal_center_weight: float = DEFAULT_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    vertical_center_target: float = 0.5,
    vertical_center_floor: float = 0.0,
    operator_target_x: Optional[float] = None,
) -> Tuple[int, float]:
    """Return the top-ranked car index and its confidence.

    Inputs match `_rank_car_candidates_xyxy`. The output is the selected index
    into the original YOLO box array and that box's confidence value.
    """
    ranked = _rank_car_candidates_xyxy(
        boxes_xyxy, confs, img_w, img_h, vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight,
        vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target,
        vertical_center_floor=vertical_center_floor,
        operator_target_x=operator_target_x,
    )
    best_i = ranked[0][0]
    return best_i, float(confs[best_i])


def _operator_crop_region(
    img_w: int,
    img_h: int,
    operator_target_x: Optional[float],
    vertical_center_target: float,
) -> Optional[Tuple[int, int, int, int]]:
    """Return (left, top, width, height) for the calibrated 2:1 panorama crop.

    Half-size on both axes gives the vehicle detector a closer view at the
    same inference size. X is circular; left + width may exceed img_w.
    A 2:1 aspect ratio is an input convention, not proof of a 360 projection.
    Missing direction or other aspect ratios leave the original selection alone.
    """
    if img_w < 4 or img_h < 2 or abs(img_w - 2 * img_h) > 1:
        return None
    if operator_target_x is None or not math.isfinite(operator_target_x):
        return None
    if not math.isfinite(vertical_center_target) or not 0 <= vertical_center_target <= 1:
        return None
    width, height = img_w // 2, img_h // 2
    left = round((operator_target_x % 1.0) * img_w - width / 2) % img_w
    top = max(0, min(img_h - height, round(vertical_center_target * img_h - height / 2)))
    return left, top, width, height


def _map_crop_bbox_to_original(
    bbox_xyxy: Sequence[float],
    region: Tuple[int, int, int, int],
    img_w: int,
) -> Optional[List[float]]:
    """Undo the crop offset before scoring; seam boxes retain x2 < x1."""
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    left, top, width, height = region
    x1, x2 = _clamp(x1, 0, width), _clamp(x2, 0, width)
    y1, y2 = _clamp(y1, 0, height), _clamp(y2, 0, height)
    if x2 <= x1 or y2 <= y1:
        return None
    return [(x1 + left) % img_w, y1 + top, (x2 + left) % img_w, y2 + top]


def _select_refined_candidate(
    main_payload: Dict[str, Any],
    boxes_xyxy: Sequence[Sequence[float]],
    confs: Sequence[float],
    img_w: int,
    img_h: int,
    vertical_center_weight: float = DEFAULT_VERTICAL_CENTER_WEIGHT,
    *,
    horizontal_center_weight: float = DEFAULT_PANORAMA_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    vertical_center_target: float = SHOT_VERTICAL_CENTERS["b"],
    vertical_center_floor: float = DEFAULT_VERTICAL_CENTER_FLOOR,
    operator_target_x: Optional[float] = None,
) -> Dict[str, Any]:
    """Compete crop detections with the existing winner in ORIGINAL coordinates.

    The existing winner can already be a verified seam vehicle. Keeping it
    first preserves it on exact score/confidence ties. Returning only the three
    existing detection fields keeps internal scores out of the public response.
    """
    if not boxes_xyxy:
        return main_payload
    has_main = main_payload.get("bbox_xyxy") is not None
    boxes = ([main_payload["bbox_xyxy"]] if has_main else []) + list(boxes_xyxy)
    confidences = ([main_payload["confidence"]] if has_main else []) + list(confs)
    best, _ = _pick_main_car_xyxy(
        boxes, confidences, img_w, img_h, vertical_center_weight,
        horizontal_center_weight=horizontal_center_weight,
        vertical_center_sigma=vertical_center_sigma,
        vertical_center_target=vertical_center_target,
        vertical_center_floor=vertical_center_floor,
        operator_target_x=operator_target_x,
    )
    if has_main and best == 0:
        return main_payload
    box = list(map(float, boxes[best]))
    return {"bbox_xyxy": box, "confidence": float(confidences[best]),
            "wraps_x": _bbox_metrics(*box, img_w, img_h)["wraps_x"]}


def _vertical_overlap_ratio(a_bbox, b_bbox) -> float:
    """Measure vertical overlap between two bboxes.

    Inputs are two `xyxy` bboxes. The return value is overlap height divided by
    the smaller bbox height, so `1.0` means the shorter vertical span is fully
    covered and `0.0` means no vertical overlap.
    """
    a_y1, a_y2 = float(a_bbox[1]), float(a_bbox[3])
    b_y1, b_y2 = float(b_bbox[1]), float(b_bbox[3])
    overlap = max(0.0, min(a_y2, b_y2) - max(a_y1, b_y1))
    min_height = min(max(0.0, a_y2 - a_y1), max(0.0, b_y2 - b_y1))
    if min_height <= 0.0:
        return 0.0
    return overlap / min_height


def _horizontal_segments(bbox, img_w: int) -> List[Tuple[float, float]]:
    """Convert a bbox into one or two non-wrapped horizontal image segments.

    Inputs are an `xyxy` bbox and image width. A normal bbox returns one
    `(start_x, end_x)` segment. A seam-wrapped bbox, where `x2 < x1`, returns
    two segments: right edge to image end, and image start to left edge.
    """
    x1 = _clamp(float(bbox[0]), 0.0, float(img_w))
    x2 = _clamp(float(bbox[2]), 0.0, float(img_w))

    if x2 < x1:
        return [(x1, float(img_w)), (0.0, x2)]
    return [(x1, x2)]


def _horizontal_overlap_ratio(a_bbox, b_bbox, img_w: int) -> float:
    """Measure horizontal overlap between two bboxes, including seam wrapping.

    Inputs are two `xyxy` bboxes and image width. The return value is overlap
    width divided by the smaller bbox width after both boxes are split into
    non-wrapped horizontal segments.
    """
    overlap = 0.0
    for a_start, a_end in _horizontal_segments(a_bbox, img_w):
        for b_start, b_end in _horizontal_segments(b_bbox, img_w):
            overlap += max(0.0, min(a_end, b_end) - max(a_start, b_start))

    a_width = sum(end - start for start, end in _horizontal_segments(a_bbox, img_w))
    b_width = sum(end - start for start, end in _horizontal_segments(b_bbox, img_w))
    min_width = min(a_width, b_width)
    if min_width <= 0.0:
        return 0.0
    return overlap / min_width


def _seam_edge_px(img_w: int) -> float:
    return max(24.0, img_w * SEAM_EDGE_FRACTION)


def _seam_min_edge_area(img_w: int, img_h: int) -> float:
    return img_w * img_h * SEAM_MIN_EDGE_AREA_FRACTION


def _edge_sides(candidate: Dict[str, Any], img_w: int) -> List[str]:
    """Return which panorama seam edges a candidate touches.

    Input is a candidate payload with `bbox_xyxy` plus image width. The output
    contains `"left"`, `"right"`, both, or neither, based on the configured seam
    edge threshold.
    """
    edge_px = _seam_edge_px(img_w)
    x1, _, x2, _ = candidate["bbox_xyxy"]
    sides = []
    if x1 <= edge_px:
        sides.append("left")
    if x2 >= img_w - edge_px:
        sides.append("right")
    return sides


def _find_seam_edge_candidates(
    candidates: List[Dict[str, Any]],
    img_w: int,
    img_h: int,
) -> List[Dict[str, Any]]:
    """Filter first-pass candidates that can seed roll verification.

    Inputs are ranked candidate payloads and image size. A candidate is kept
    when it is large enough to be meaningful and touches the left or right
    panorama edge.

    Returns the original candidate payloads that should trigger a rolled
    inference pass.
    """
    min_area = _seam_min_edge_area(img_w, img_h)
    return [
        candidate
        for candidate in candidates
        if candidate["area"] >= min_area and _edge_sides(candidate, img_w)
    ]


def _rolled_candidate_match_score(
    mapped_bbox,
    mapped_area: float,
    edge_candidates: List[Dict[str, Any]],
    img_w: int,
) -> Optional[Tuple[int, float]]:
    """Score how well a rolled-pass bbox confirms first-pass edge fragments.

    Inputs are a rolled-pass bbox already mapped back to original image
    coordinates, its mapped area, first-pass seam-edge candidates, and image
    width. A match requires enough vertical and horizontal overlap, and the
    mapped full bbox must be larger than the edge fragment it confirms.

    Returns `(matched_count, match_score)` when at least one edge fragment is
    confirmed, otherwise `None`.
    """
    matched_count = 0
    match_score = 0.0

    for edge_candidate in edge_candidates:
        vertical_overlap = _vertical_overlap_ratio(
            mapped_bbox,
            edge_candidate["bbox_xyxy"],
        )
        if vertical_overlap < SEAM_MIN_VERTICAL_OVERLAP:
            continue

        horizontal_overlap = _horizontal_overlap_ratio(
            mapped_bbox,
            edge_candidate["bbox_xyxy"],
            img_w,
        )
        if horizontal_overlap < SEAM_MIN_HORIZONTAL_OVERLAP:
            continue

        if mapped_area <= edge_candidate["area"]:
            continue

        matched_count += 1
        match_score += edge_candidate["area"] * vertical_overlap * horizontal_overlap

    if matched_count == 0:
        return None

    return matched_count, match_score


def _map_rolled_bbox_to_original(bbox_xyxy, shift: int, img_w: int) -> List[float]:
    """Map a bbox from rolled image coordinates back to original coordinates.

    Inputs are an `xyxy` bbox detected on an image rolled horizontally by
    `shift` pixels and the original image width. Each x coordinate is shifted
    back with modulo arithmetic, which may intentionally produce `x2 < x1` for
    seam-wrapped boxes.

    Returns the mapped `xyxy` bbox in the original image coordinate system.
    """
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    return [
        (x1 - shift) % img_w,
        y1,
        (x2 - shift) % img_w,
        y2,
    ]


def _candidate_payload(
    rank: int,
    index: int,
    xyxy: Sequence[float],
    conf: float,
    score: float,
    img_w: int,
    img_h: int,
    label: str = "vehicle",
) -> Dict[str, Any]:
    """Build the API/debug payload for one vehicle candidate.

    Inputs are the candidate rank, original YOLO detection index, `xyxy` bbox,
    YOLO confidence, ranking score, source image size, and detected class label.

    Returns a dict containing identity fields, bbox, confidence, label, score,
    and `_bbox_metrics` output. Wrapped candidates also include explicit
    `wrapped_width` and `wrapped_area` aliases for inspection.
    """
    x1, y1, x2, y2 = map(float, xyxy)
    metrics = _bbox_metrics(x1, y1, x2, y2, img_w, img_h)
    payload = {
        "rank": rank,
        "index": int(index),
        "bbox_xyxy": [x1, y1, x2, y2],
        "confidence": float(conf),
        "score": score,
        "label": label,
        **metrics,
    }
    if metrics["wraps_x"]:
        payload["wrapped_width"] = metrics["width"]
        payload["wrapped_area"] = metrics["area"]
    return payload


def _select_verified_rolled_candidate(
    rolled_candidates: List[Dict[str, Any]],
    edge_candidates: List[Dict[str, Any]],
    img_w: int,
    img_h: int,
    shift: int,
    *,
    main_candidate: Optional[Dict[str, Any]] = None,
    vertical_center_weight: float = DEFAULT_VERTICAL_CENTER_WEIGHT,
    horizontal_center_weight: float = DEFAULT_HORIZONTAL_CENTER_WEIGHT,
    vertical_center_sigma: Optional[float] = DEFAULT_VERTICAL_CENTER_SIGMA,
    vertical_center_target: float = 0.5,
    vertical_center_floor: float = 0.0,
    operator_target_x: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Pick the best rolled-pass detection that confirms a seam-wrapped car.

    Inputs are candidate payloads from the rolled inference pass, first-pass
    seam-edge candidates, source image size, and the horizontal roll shift. Each
    rolled bbox is mapped back to original coordinates, kept only if it becomes
    `wraps_x=True`, then checked against the first-pass edge candidates. Verified
    cars compete using the same area and position score as the first pass, always
    evaluated in original image coordinates.
    When supplied, `main_candidate` is the best first-pass car and is replaced
    only by a verified car with a higher score (or confidence on a score tie).

    Returns a compact detection payload with `bbox_xyxy`, `confidence`, and
    `wraps_x=True` for the best verified wrapped car. Returns `None` when no
    rolled candidate confirms the first-pass edge evidence and outranks the
    optional first-pass main candidate. Exact score/confidence ties keep it.
    """
    best_payload = None
    best_score: Optional[Tuple[float, float]] = None
    if main_candidate is not None:
        main_metrics = _bbox_metrics(*main_candidate["bbox_xyxy"], img_w, img_h)
        best_score = (
            _main_car_score(
                main_metrics, img_h, vertical_center_weight, img_w=img_w,
                horizontal_center_weight=horizontal_center_weight,
                vertical_center_sigma=vertical_center_sigma,
                vertical_center_target=vertical_center_target,
                vertical_center_floor=vertical_center_floor,
                operator_target_x=operator_target_x,
            ),
            float(main_candidate["confidence"]),
        )

    for rolled_candidate in rolled_candidates:
        mapped_bbox = _map_rolled_bbox_to_original(
            rolled_candidate["bbox_xyxy"],
            shift,
            img_w,
        )
        mapped_metrics = _bbox_metrics(*mapped_bbox, img_w, img_h)
        if not mapped_metrics["wraps_x"]:
            continue

        match = _rolled_candidate_match_score(
            mapped_bbox,
            mapped_metrics["area"],
            edge_candidates,
            img_w,
        )
        if match is None:
            continue

        score = (
            _main_car_score(
                mapped_metrics, img_h, vertical_center_weight, img_w=img_w,
                horizontal_center_weight=horizontal_center_weight,
                vertical_center_sigma=vertical_center_sigma,
                vertical_center_target=vertical_center_target,
                vertical_center_floor=vertical_center_floor,
                operator_target_x=operator_target_x,
            ),
            float(rolled_candidate["confidence"]),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_payload = {
                "bbox_xyxy": mapped_bbox,
                "confidence": rolled_candidate["confidence"],
                "wraps_x": True,
            }

    return best_payload

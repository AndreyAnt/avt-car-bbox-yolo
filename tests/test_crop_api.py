"""Exercise the optional crop through both public endpoints with fixed detections."""
import base64
import io
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from test_operator_api import (
    CENTER, ENDPOINTS, LARGER_RIGHT, OPERATOR_LEFT,
    _post_one, _result, client, image_bytes, service,
)


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("vehicle_options", ({}, {"imgsz": 640, "conf": .7, "max_det": 7}))
def test_crop_recovers_vehicle_and_returns_original_coordinates(
    service, client, image_bytes, endpoint, vehicle_options,
):
    with patch.object(service.model, "predict", side_effect=[
        [_result([LARGER_RIGHT])], [_result([OPERATOR_LEFT], class_id=0)],
        [_result([], class_id=0)], [_result([[275, 150, 675, 350]])],
    ]) as predict:
        payload = _post_one(client, endpoint, image_bytes, vehicle_options)
    assert predict.call_count == 4
    original = np.asarray(Image.open(io.BytesIO(image_bytes)))
    crop_call = predict.call_args_list[-1].kwargs
    np.testing.assert_array_equal(crop_call["source"], original[310:810, 525:1525])
    for key in ("classes", "imgsz", "conf", "max_det"):
        assert crop_call[key] == predict.call_args_list[0].kwargs[key]
    assert payload["bbox_xyxy"] == CENTER
    assert payload["image_size"] == {"w": 2000, "h": 1000}
    assert payload["status"] == "selected"
    assert payload["operator_prior_applied"] is True
    assert set(payload) == {"filename", "image_size", "app_version", "bbox_xyxy", "confidence",
                            "wraps_x", "status", "operator_prior_applied"}


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("crop_result", [
    _result([]), SimpleNamespace(boxes=None), _result([[275, 150, 675, 350]]),
    _result([[375, 200, 575, 300]]), RuntimeError("GPU unavailable during optional pass"),
])
def test_empty_worse_tied_or_failed_crop_keeps_completed_detection(
    service, client, image_bytes, endpoint, crop_result,
):
    with patch.object(service.model, "predict", side_effect=[
        [_result([CENTER])], [_result([OPERATOR_LEFT], class_id=0)],
        [_result([], class_id=0)], crop_result if isinstance(crop_result, Exception) else [crop_result],
    ]) as predict:
        payload = _post_one(client, endpoint, image_bytes)
    assert predict.call_count == 4
    assert payload["bbox_xyxy"] == CENTER
    assert payload["confidence"] == .8
    assert payload["wraps_x"] is False


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_wrapped_crop_restores_coordinates_and_overlay_even_without_roll_verify(
    service, client, image_bytes, endpoint,
):
    with patch.object(service.model, "predict", side_effect=[
        [_result([[700, 460, 1300, 660]])],
        [_result([[950, 100, 1050, 900]], class_id=0)], [_result([], class_id=0)],
        [_result([[300, 150, 700, 350]])],
    ]) as predict:
        payload = _post_one(client, endpoint, image_bytes, {"roll_verify": "false", "draw_output": "true"})
    assert predict.call_count == 4
    original = np.asarray(Image.open(io.BytesIO(image_bytes)))
    expected_crop = np.concatenate((original[310:810, 1500:], original[310:810, :500]), axis=1)
    np.testing.assert_array_equal(predict.call_args_list[-1].kwargs["source"], expected_crop)
    assert payload["bbox_xyxy"] == [1800, 460, 200, 660]
    assert payload["wraps_x"] is True
    overlay = Image.open(io.BytesIO(base64.b64decode(payload["output_image_base64"])))
    assert overlay.size == (2000, 1000)
    # Verify the selected box is drawn in each segment of the original panorama.
    for x in (50, 1900):
        red, green, blue = overlay.getpixel((x, 460))
        assert red > green and red > blue


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_partial_preview_does_not_use_circular_crop(service, client, endpoint):
    content = io.BytesIO()
    Image.new("RGB", (1484, 636)).save(content, format="PNG")
    box = [600, 250, 900, 450]
    with patch.object(service.model, "predict", side_effect=[
        [_result([box])], [_result([[10, 100, 100, 600]], class_id=0)], [_result([], class_id=0)],
    ]) as predict:
        payload = _post_one(client, endpoint, content.getvalue())
    assert predict.call_count == 3
    assert payload["bbox_xyxy"] == box


def test_mixed_batch_applies_each_crop_profile_without_leaking_state(service, client, image_bytes):
    uploads = [("files", (name, content, "image/png")) for name, content in
               (("standard.png", image_bytes), ("detail.jpg", b"invalid but skipped"), ("open.png", image_bytes))]
    uploads += [("shot_types", (None, shot)) for shot in ("b", "other", "d")]
    with patch.object(service.model, "predict", side_effect=[
        [_result([LARGER_RIGHT]), _result([LARGER_RIGHT])],
        [_result([OPERATOR_LEFT], class_id=0)], [_result([], class_id=0)],
        [_result([[275, 150, 675, 350]])],
        [_result([[950, 100, 1050, 900]], class_id=0)], [_result([], class_id=0)],
        [_result([[300, 150, 700, 350]])],
    ]) as predict:
        response = client.post("/detect-batch", params={"chunk_size": 3, "roll_verify": "false"}, files=uploads)
    assert response.status_code == 200, response.text
    assert predict.call_count == 7
    items = response.json()["items"]
    assert [item["filename"] for item in items] == ["standard.png", "detail.jpg", "open.png"]
    assert items[0]["bbox_xyxy"] == CENTER
    assert items[1]["status"] == "skipped"
    assert items[1]["skip_reason"] == "other"
    assert items[2]["bbox_xyxy"] == [1800, 435, 200, 635]
    assert items[2]["wraps_x"] is True

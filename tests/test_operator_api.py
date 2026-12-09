"""Operator and shot-metadata behavior through real HTTP request handling."""

import importlib
import io
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError


def _result(boxes_xyxy, class_id=2):
    boxes = MagicMock()
    boxes.__len__.return_value = len(boxes_xyxy)
    boxes.xyxy.cpu.return_value.numpy.return_value = np.asarray(boxes_xyxy, dtype=float)
    boxes.conf.cpu.return_value.numpy.return_value = np.full(len(boxes_xyxy), 0.8)
    boxes.cls.cpu.return_value.numpy.return_value = np.full(len(boxes_xyxy), class_id)
    return SimpleNamespace(boxes=boxes)


@pytest.fixture(scope="module")
def service():
    fake_yolo = SimpleNamespace(YOLO=Mock(return_value=Mock(
        names={0: "person", 2: "car", 5: "bus", 7: "truck"},
    )))
    with patch.dict("sys.modules", {"ultralytics": fake_yolo}):
        return importlib.import_module("app")


@pytest.fixture
def client(service):
    # Do not trigger startup inference; exercise request processing itself.
    connection = TestClient(service.app)
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def image_bytes():
    pixels = np.zeros((1000, 2000, 3), dtype=np.uint8)
    pixels[:, :100] = [255, 0, 0]
    image = io.BytesIO()
    Image.fromarray(pixels).save(image, format="PNG")
    return image.getvalue()


def _post_one(client, endpoint, image_bytes, params=None):
    field = "files" if endpoint == "/detect-batch" else "file"
    response = client.post(
        endpoint, params=params or {},
        files=[(field, ("parking.png", image_bytes, "image/png"))],
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    return payload["items"][0] if endpoint == "/detect-batch" else payload


ENDPOINTS = ("/detect", "/detect-batch")
CENTER = [800, 460, 1200, 660]
LARGER_RIGHT = [1400, 460, 1900, 660]
OPERATOR_LEFT = [50, 200, 150, 900]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("vehicle_options", ({}, {"imgsz": 640, "conf": 0.7, "max_det": 7}))
def test_operator_is_enabled_by_default_and_uses_independent_inference_settings(
    service, client, image_bytes, endpoint, vehicle_options,
):
    predictions = [
        [_result([CENTER, LARGER_RIGHT])],
        [_result([OPERATOR_LEFT], class_id=0)],
        [_result([], class_id=0)],
        [_result([])],
    ]
    with patch.object(service.model, "predict", side_effect=predictions) as predict:
        payload = _post_one(client, endpoint, image_bytes, vehicle_options)

    assert payload["bbox_xyxy"] == CENTER
    assert payload["operator_prior_applied"] is True
    assert payload["status"] == "selected"
    assert predict.call_count == 4
    vehicle_call, original_person_call, rolled_person_call, crop_call = predict.call_args_list
    assert vehicle_call.kwargs["classes"] == [2, 5, 7]
    assert vehicle_call.kwargs["imgsz"] == vehicle_options.get("imgsz", 1920)
    assert vehicle_call.kwargs["conf"] == vehicle_options.get("conf", 0.25)
    assert vehicle_call.kwargs["max_det"] == vehicle_options.get("max_det", 300)
    for key in ("classes", "imgsz", "conf", "max_det"):
        assert crop_call.kwargs[key] == vehicle_call.kwargs[key]
    for call in (original_person_call, rolled_person_call):
        assert call.kwargs["classes"] == [0]
        assert call.kwargs["imgsz"] == 1280
        assert call.kwargs["conf"] == 0.25
        assert call.kwargs["max_det"] == 300
    np.testing.assert_array_equal(
        rolled_person_call.kwargs["source"],
        np.roll(original_person_call.kwargs["source"], shift=1000, axis=1),
    )


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_no_person_keeps_the_same_selection_as_disabling_the_operator_bonus(
    service, client, image_bytes, endpoint,
):
    vehicles = _result([CENTER, LARGER_RIGHT])
    with patch.object(service.model, "predict", side_effect=[
        [vehicles], [_result([], class_id=0)], [SimpleNamespace(boxes=None)],
    ]) as predict:
        without_person = _post_one(client, endpoint, image_bytes)
    assert predict.call_count == 3

    with patch.object(service.model, "predict", return_value=[vehicles]) as predict:
        disabled = _post_one(client, endpoint, image_bytes, {"operator_prior": "false"})
    predict.assert_called_once()
    assert without_person == disabled
    assert disabled["bbox_xyxy"] == LARGER_RIGHT
    assert disabled["operator_prior_applied"] is False


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_rolled_person_direction_is_mapped_back_before_seam_vehicle_comparison(
    service, client, image_bytes, endpoint,
):
    larger_middle = [650, 460, 1350, 660]
    left_vehicle_fragment = [0, 460, 180, 660]
    rolled_vehicle = [800, 460, 1180, 660]
    # This person exists only in the rolled pass. Its original X is 0.55 W,
    # so the intended vehicle is near the seam, not the panorama midpoint.
    rolled_person = [0, 100, 200, 900]
    with patch.object(service.model, "predict", side_effect=[
        [_result([larger_middle, left_vehicle_fragment])],
        [_result([], class_id=0)],
        [_result([rolled_person], class_id=0)],
        [_result([rolled_vehicle])],
        [_result([])],
    ]) as predict:
        payload = _post_one(client, endpoint, image_bytes)
    assert predict.call_count == 5
    assert predict.call_args_list[-1].kwargs["classes"] == [2, 5, 7]
    assert payload["bbox_xyxy"] == [1800, 460, 180, 660]
    assert payload["wraps_x"] is True
    assert payload["operator_prior_applied"] is True


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_model_without_person_class_uses_no_bonus_without_extra_inference(
    service, client, image_bytes, endpoint,
):
    with patch.object(service, "PERSON_CLASS_IDS", []), patch.object(
        service.model, "predict", return_value=[_result([CENTER, LARGER_RIGHT])],
    ) as predict:
        payload = _post_one(client, endpoint, image_bytes)
    predict.assert_called_once()
    assert payload["bbox_xyxy"] == LARGER_RIGHT
    assert payload["operator_prior_applied"] is False


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("empty_boxes", (True, False))
def test_no_vehicle_skips_person_inference(service, client, image_bytes, endpoint, empty_boxes):
    result = _result([]) if empty_boxes else SimpleNamespace(boxes=None)
    with patch.object(service.model, "predict", return_value=[result]) as predict:
        payload = _post_one(client, endpoint, image_bytes)
    predict.assert_called_once()
    assert payload["status"] == "not_detected"
    assert payload["bbox_xyxy"] is None
    assert payload["confidence"] is None
    assert payload["image_size"] == {"w": 2000, "h": 1000}
    assert payload["operator_prior_applied"] is False


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("invalid_bytes", (b"", b"not an image"))
def test_other_skips_by_metadata_before_decode_and_inference(
    service, client, endpoint, invalid_bytes,
):
    field = "files" if endpoint == "/detect-batch" else "file"
    with patch.object(service, "_decode_image_bytes") as decode, patch.object(
        service.model, "predict",
    ) as predict:
        response = client.post(
            endpoint, params={"shot_type": "other", "draw_output": "true"},
            files={field: ("b1.jpg", invalid_bytes, "image/jpeg")},
        )
    assert response.status_code == 200, response.text
    decode.assert_not_called()
    predict.assert_not_called()
    payload = response.json()
    if endpoint == "/detect-batch":
        payload = payload["items"][0]
    assert payload["status"] == "skipped"
    assert payload["skip_reason"] == "other"
    assert payload["image_size"] is None
    assert payload["bbox_xyxy"] is None
    assert payload["confidence"] is None
    assert payload["operator_prior_applied"] is False
    assert "output_image_base64" not in payload


def test_mixed_batch_preserves_order_profiles_and_operator_state_across_chunks(
    service, client, image_bytes,
):
    high_center = [800, 550, 1200, 750]
    vehicles = _result([high_center, LARGER_RIGHT])
    filenames = ["in1.png", "bad.jpg", "b1.jpg", "d1.jpg", "a1.jpg", "other.jpg"]
    contents = [image_bytes, b"bad exterior", b"bad interior", b"bad detail", image_bytes, image_bytes]
    shot_types = ["a", "b", "other", "other", "b", "a"]
    uploads = [("files", (name, content, "image/jpeg")) for name, content in zip(filenames, contents)]
    uploads += [("shot_types", (None, shot_type)) for shot_type in shot_types]
    with patch.object(service.model, "predict", side_effect=[
        [vehicles], [_result([OPERATOR_LEFT], class_id=0)], [_result([], class_id=0)],
        [_result([])],
        [vehicles, vehicles],
        [_result([], class_id=0)], [_result([], class_id=0)],
        [_result([], class_id=0)], [_result([], class_id=0)],
    ]) as predict, patch.object(
        service, "_decode_image_bytes", wraps=service._decode_image_bytes,
    ) as decode:
        response = client.post(
            "/detect-batch", params={"chunk_size": 2, "shot_type": "c", "roll_verify": "false"},
            files=uploads,
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["count"] == 6
    items = payload["items"]
    assert [item["filename"] for item in items] == filenames
    assert items[0]["bbox_xyxy"] == high_center
    assert items[0]["operator_prior_applied"] is True
    assert items[1] == {"filename": "bad.jpg", "error": "Invalid image file"}
    assert [items[i]["skip_reason"] for i in (2, 3)] == ["other", "other"]
    assert items[4]["bbox_xyxy"] == LARGER_RIGHT
    assert items[5]["bbox_xyxy"] == high_center
    assert items[4]["operator_prior_applied"] is False
    assert items[5]["operator_prior_applied"] is False
    # A previous image's operator direction would flip item 4 to high_center.
    assert [call.args[0] for call in decode.call_args_list] == [
        image_bytes, b"bad exterior", image_bytes, image_bytes,
    ]
    vehicle_calls = [call for call in predict.call_args_list if call.kwargs["classes"] == [2, 5, 7]]
    person_calls = [call for call in predict.call_args_list if call.kwargs["classes"] == [0]]
    batch_calls = [call for call in vehicle_calls if isinstance(call.kwargs["source"], list)]
    crop_calls = [call for call in vehicle_calls if isinstance(call.kwargs["source"], np.ndarray)]
    assert [len(call.kwargs["source"]) for call in batch_calls] == [1, 2]
    assert len(crop_calls) == 1
    assert len(person_calls) == 6


@pytest.mark.parametrize("shot_types", (
    ["a"], ["a", "b", "c"], ["a", "unknown"],
    *(["a", old_name] for old_name in ("high", "standard", "low", "open", "interior", "detail")),
))
def test_invalid_per_file_types_are_rejected_before_decode_or_inference(
    service, client, image_bytes, shot_types,
):
    uploads = [("files", (name, image_bytes, "image/png")) for name in ("one.png", "two.png")]
    uploads += [("shot_types", (None, shot_type)) for shot_type in shot_types]
    with patch.object(service, "_decode_image_bytes") as decode, patch.object(
        service.model, "predict",
    ) as predict:
        response = client.post("/detect-batch", files=uploads)
    assert response.status_code == 422, response.text
    decode.assert_not_called()
    predict.assert_not_called()


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("shot_type", ("unknown", "high", "standard", "low", "open", "interior", "detail"))
def test_invalid_shared_shot_type_is_rejected_before_inference(
    service, client, image_bytes, endpoint, shot_type,
):
    field = "files" if endpoint == "/detect-batch" else "file"
    with patch.object(service, "_decode_image_bytes") as decode, patch.object(service.model, "predict") as predict:
        response = client.post(
            endpoint, params={"shot_type": shot_type},
            files=[(field, ("high.png", image_bytes, "image/png"))],
        )
    assert response.status_code == 422, response.text
    decode.assert_not_called()
    predict.assert_not_called()


def test_shared_batch_shot_type_matches_single_endpoint(service, client, image_bytes):
    high_center = [800, 550, 1200, 750]
    params = {"shot_type": "a", "operator_prior": "false", "roll_verify": "false"}
    with patch.object(service.model, "predict", return_value=[_result([high_center, LARGER_RIGHT])]):
        single = _post_one(client, "/detect", image_bytes, params)
        batch = _post_one(client, "/detect-batch", image_bytes, params)
    assert single == batch
    assert single["bbox_xyxy"] == high_center


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("shot_type,expected_index", (("a", 0), ("b", 1), ("c", 2), ("d", 3)))
def test_canonical_shot_types_choose_their_expected_vehicle_height(
    service, client, image_bytes, endpoint, shot_type, expected_index,
):
    # Equal size, confidence and horizontal position leave shot height as the
    # meaningful difference, including the separate open-panels profile d.
    candidates = [[800, 550, 1200, 750], CENTER, [800, 390, 1200, 590], [800, 435, 1200, 635]]
    with patch.object(service.model, "predict", return_value=[_result(candidates)]):
        payload = _post_one(client, endpoint, image_bytes, {
            "shot_type": shot_type, "operator_prior": "false", "roll_verify": "false",
        })
    assert payload["bbox_xyxy"] == candidates[expected_index]


def test_python_options_preserve_each_shot_type_and_reject_old_names(service):
    for options_class in (service.DetectionOptions, service.BatchDetectionOptions):
        assert options_class().shot_type == "b"
        assert options_class(shot_type="d").model_dump()["shot_type"] == "d"
        for shot_type in ("a", "b", "c", "d", "other"):
            assert options_class(shot_type=shot_type).shot_type == shot_type
        for old_name in ("high", "standard", "low", "open", "interior", "detail"):
            with pytest.raises(ValidationError):
                options_class(shot_type=old_name)


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_d_uses_its_own_profile_for_single_and_shared_batch_queries(
    service, client, image_bytes, endpoint,
):
    previous_open_center = [800, 435, 1200, 635]
    vehicles = _result([previous_open_center, CENTER])
    options = {"operator_prior": "false", "roll_verify": "false"}
    with patch.object(service.model, "predict", return_value=[vehicles]):
        standard = _post_one(client, endpoint, image_bytes, {**options, "shot_type": "b"})
        opened = _post_one(client, endpoint, image_bytes, {**options, "shot_type": "d"})
    assert standard["bbox_xyxy"] == CENTER
    assert opened["bbox_xyxy"] == previous_open_center
    assert opened["status"] == "selected"


def test_per_file_d_profile_overrides_shared_type_and_differs_from_b(service, client, image_bytes):
    previous_open_center = [800, 435, 1200, 635]
    vehicles = _result([previous_open_center, CENTER])
    uploads = [("files", ("parking.png", image_bytes, "image/png")) for _ in range(2)]
    uploads += [("shot_types", (None, shot_type)) for shot_type in ("b", "d")]
    with patch.object(service.model, "predict", return_value=[vehicles, vehicles]) as predict:
        response = client.post(
            "/detect-batch", files=uploads,
            params={"shot_type": "a", "operator_prior": "false", "roll_verify": "false"},
        )
    assert response.status_code == 200, response.text
    predict.assert_called_once()
    payload = response.json()
    assert payload["count"] == 2
    assert payload["items"][0]["bbox_xyxy"] == CENTER
    assert payload["items"][1]["bbox_xyxy"] == previous_open_center


def test_openapi_exposes_only_canonical_shot_types(service, client):
    schema = client.get("/openapi.json").json()
    canonical_types = ["a", "b", "c", "d", "other"]
    for endpoint in ENDPOINTS:
        parameter = next(
            item for item in schema["paths"][endpoint]["post"]["parameters"]
            if item["name"] == "shot_type"
        )
        assert parameter["schema"]["enum"] == canonical_types
        assert parameter["schema"]["default"] == "b"
        assert "d" in parameter["description"]

    body_schema = schema["paths"]["/detect-batch"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
    body_schema = schema["components"]["schemas"][body_schema["$ref"].rsplit("/", 1)[1]]
    list_schema = next(
        item for item in body_schema["properties"]["shot_types"]["anyOf"]
        if item.get("type") == "array"
    )
    assert list_schema["items"]["enum"] == canonical_types
    for options_class in (service.DetectionOptions, service.BatchDetectionOptions):
        assert options_class.model_json_schema()["properties"]["shot_type"]["enum"] == canonical_types

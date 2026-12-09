import importlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image


def _result(boxes_xyxy, class_ids=None):
    boxes = MagicMock()
    boxes.__len__.return_value = len(boxes_xyxy)
    boxes.xyxy.cpu.return_value.numpy.return_value = np.asarray(boxes_xyxy, dtype=float)
    boxes.conf.cpu.return_value.numpy.return_value = np.full(len(boxes_xyxy), 0.8)
    boxes.cls.cpu.return_value.numpy.return_value = np.asarray(
        class_ids if class_ids is not None else [2] * len(boxes_xyxy), dtype=int,
    )
    return SimpleNamespace(boxes=boxes)


class DetectionAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep real request parsing, image decoding and selection, but avoid
        # loading model weights or running inference in deterministic API tests.
        fake_yolo = SimpleNamespace(YOLO=Mock(return_value=Mock(
            names={0: "person", 2: "car", 5: "bus", 7: "truck", 8: "boat"},
        )))
        with patch.dict("sys.modules", {"ultralytics": fake_yolo}):
            cls.service = importlib.import_module("app")
        image = io.BytesIO()
        Image.new("RGB", (2000, 1000)).save(image, format="PNG")
        cls.image_bytes = image.getvalue()

    def setUp(self):
        self.client = TestClient(self.service.app)

    def tearDown(self):
        self.client.close()

    def _post(self, endpoint, predictions, params):
        field = "files" if endpoint == "/detect-batch" else "file"
        with patch.object(self.service.model, "predict", side_effect=predictions) as predict:
            response = self.client.post(
                endpoint, params={"operator_prior": "false", **params},
                files=[(field, ("parking.png", self.image_bytes, "image/png"))],
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(predict.call_count, len(predictions))
        for call in predict.call_args_list:
            self.assertEqual(call.kwargs["classes"], [2, 5, 7])
            self.assertEqual(call.kwargs["imgsz"], params.get("imgsz", 1920))
        payload = response.json()
        return payload["items"][0] if endpoint == "/detect-batch" else payload

    def test_both_endpoints_apply_default_and_configured_vertical_priority(self):
        foreground = [0, 650, 600, 850]
        centered = [700, 400, 1200, 600]

        for endpoint in ("/detect", "/detect-batch"):
            for weight, expected in ((None, centered), (0, foreground), (4, centered)):
                with self.subTest(endpoint=endpoint, weight=weight):
                    # Broaden the Gaussian and disable X so the bounded Y
                    # weight can change the winner independently of raw defaults.
                    params = {"roll_verify": "false", "horizontal_center_weight": 0,
                              "vertical_center_sigma": 0.5}
                    if weight is not None:
                        params["vertical_center_weight"] = weight
                    payload = self._post(endpoint, [[_result([foreground, centered])]], params)
                    self.assertEqual(payload["bbox_xyxy"], expected)
                    self.assertFalse(payload["wraps_x"])
                    self.assertEqual(payload["app_version"], self.service.APP_VERSION)

    def test_both_endpoints_compare_verified_seam_car_with_original_using_requested_weight(self):
        main = [700, 400, 1200, 600]
        edge = [0, 650, 300, 850]
        rolled_bbox = [700, 650, 1300, 850]
        mapped_bbox = [1700, 650, 300, 850]

        for endpoint in ("/detect", "/detect-batch"):
            for weight, expected in ((1, main), (0, mapped_bbox)):
                with self.subTest(endpoint=endpoint, weight=weight):
                    payload = self._post(
                        endpoint, [[_result([main, edge])], [_result([rolled_bbox])]],
                        {"vertical_center_weight": weight, "horizontal_center_weight": 0,
                         "vertical_center_sigma": 0.5},
                    )
                    self.assertEqual(payload["bbox_xyxy"], expected)
                    self.assertEqual(payload["wraps_x"], weight == 0)

    def test_both_endpoints_keep_large_main_car_when_small_seam_car_is_verified(self):
        main = [600, 200, 1400, 800]
        edge = [0, 500, 120, 800]
        rolled_bbox = [900, 500, 1120, 800]

        for endpoint in ("/detect", "/detect-batch"):
            with self.subTest(endpoint=endpoint):
                payload = self._post(endpoint, [[_result([main, edge])], [_result([rolled_bbox])]], {})
                self.assertEqual(payload["bbox_xyxy"], main)
                self.assertFalse(payload["wraps_x"])

    def test_batch_applies_weight_to_every_image_across_chunks(self):
        foreground = [0, 650, 600, 850]
        centered = [700, 400, 1200, 600]

        for weight, expected in ((1, centered), (0, foreground)):
            with self.subTest(weight=weight):
                results = [_result([foreground, centered]) for _ in range(3)]
                with patch.object(self.service.model, "predict", side_effect=[results[:2], results[2:]]) as predict:
                    response = self.client.post(
                        "/detect-batch",
                        params={"vertical_center_weight": weight, "roll_verify": "false", "chunk_size": 2, "operator_prior": "false",
                                "horizontal_center_weight": 0, "vertical_center_sigma": 0.5},
                        files=[("files", (f"parking-{i}.png", self.image_bytes, "image/png")) for i in range(3)],
                    )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(predict.call_count, 2)
                self.assertEqual(response.json()["count"], 3)
                self.assertEqual([item["bbox_xyxy"] for item in response.json()["items"]], [expected] * 3)

    def test_no_detections_preserves_empty_response_and_skips_roll(self):
        for endpoint in ("/detect", "/detect-batch"):
            for result in (_result([]), SimpleNamespace(boxes=None)):
                with self.subTest(endpoint=endpoint, result=result):
                    payload = self._post(endpoint, [[result]], {})
                    self.assertIsNone(payload["bbox_xyxy"])
                    self.assertIsNone(payload["confidence"])
                    self.assertFalse(payload["wraps_x"])

    def test_both_endpoints_reject_invalid_weights_before_inference(self):
        for endpoint in ("/detect", "/detect-batch"):
            for weight in (-0.1, 4.1, "nan", "inf", "invalid"):
                with self.subTest(endpoint=endpoint, weight=weight):
                    field = "files" if endpoint == "/detect-batch" else "file"
                    with patch.object(self.service.model, "predict") as predict:
                        response = self.client.post(
                            endpoint, params={"vertical_center_weight": weight},
                            files=[(field, ("parking.png", self.image_bytes, "image/png"))],
                        )
                    self.assertEqual(response.status_code, 422, response.text)
                    predict.assert_not_called()

    def test_raw_defaults_match_explicit_preset_on_both_endpoints(self):
        quarter = [200, 400, 800, 600]
        center = [750, 400, 1250, 600]
        foreground = [500, 500, 1500, 800]
        raw_preset = {"imgsz": 1920, "horizontal_center_weight": 0,
                      "vertical_center_sigma": 0.035}
        for endpoint in ("/detect", "/detect-batch"):
            with self.subTest(endpoint=endpoint):
                implicit = self._post(endpoint, [[_result([quarter, center, foreground])]], {})
                explicit = self._post(endpoint, [[_result([quarter, center, foreground])]], raw_preset)
                self.assertEqual(implicit, explicit)
                self.assertEqual(implicit["bbox_xyxy"], foreground)

    def test_raw_defaults_match_explicit_preset_during_seam_verification(self):
        main = [200, 400, 800, 600]
        edge = [0, 400, 200, 600]
        rolled = [800, 400, 1200, 600]
        for endpoint in ("/detect", "/detect-batch"):
            with self.subTest(endpoint=endpoint):
                implicit = self._post(endpoint, [[_result([main, edge])], [_result([rolled])]], {})
                explicit = self._post(
                    endpoint, [[_result([main, edge])], [_result([rolled])]],
                    {"imgsz": 1920, "horizontal_center_weight": 0, "vertical_center_sigma": 0.035},
                )
                self.assertEqual(implicit, explicit)
                self.assertEqual(implicit["bbox_xyxy"], main)
                self.assertFalse(implicit["wraps_x"])

    def test_panorama_defaults_can_be_overridden_on_both_endpoints(self):
        quarter = [200, 460, 800, 660]
        center = [750, 460, 1250, 660]
        foreground = [500, 650, 1500, 850]
        for endpoint in ("/detect", "/detect-batch"):
            for params, boxes, expected in (
                ({}, [quarter, center], quarter),
                ({"horizontal_center_weight": 1, "imgsz": 640}, [quarter, center], center),
                ({}, [foreground, center], center),
                ({"vertical_center_sigma": 0.5, "imgsz": 960}, [foreground, center], foreground),
            ):
                with self.subTest(endpoint=endpoint, params=params):
                    payload = self._post(endpoint, [[_result(boxes)]], {"roll_verify": "false", **params})
                    self.assertEqual(payload["bbox_xyxy"], expected)

    def test_panorama_priors_apply_to_verified_seam_comparison(self):
        for endpoint in ("/detect", "/detect-batch"):
            for params, main, edge, rolled, expected in (
                ({"horizontal_center_weight": 0, "imgsz": 640}, [200, 400, 800, 600],
                 [0, 400, 200, 600], [800, 400, 1200, 600], [200, 400, 800, 600]),
                ({"vertical_center_sigma": 0.5, "imgsz": 960}, [700, 400, 1200, 600],
                 [0, 550, 500, 850], [500, 550, 1500, 850], [1500, 550, 500, 850]),
            ):
                with self.subTest(endpoint=endpoint, params=params):
                    payload = self._post(endpoint, [[_result([main, edge])], [_result([rolled])]], params)
                    self.assertEqual(payload["bbox_xyxy"], expected)
                    self.assertEqual(payload["wraps_x"], expected[2] < expected[0])

    def test_batch_applies_raw_defaults_to_every_image_across_chunks(self):
        quarter = [200, 400, 800, 600]
        center = [750, 400, 1250, 600]
        foreground = [500, 500, 1500, 800]
        predictions = [_result([quarter, center, foreground]) for _ in range(3)]
        with patch.object(self.service.model, "predict", side_effect=[predictions[:2], predictions[2:]]):
            response = self.client.post(
                "/detect-batch",
                params={"roll_verify": "false", "chunk_size": 2, "operator_prior": "false"},
                files=[("files", (f"pano-{i}.png", self.image_bytes, "image/png")) for i in range(3)],
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([item["bbox_xyxy"] for item in response.json()["items"]], [foreground] * 3)

    def test_both_endpoints_reject_invalid_panorama_priors(self):
        for endpoint in ("/detect", "/detect-batch"):
            for name, values in (
                ("horizontal_center_weight", [-0.1, 4.1, "nan", "inf", "invalid"]),
                ("vertical_center_sigma", [0, -0.1, 0.009, 0.501, "nan", "inf", "invalid"]),
            ):
                for value in values:
                    with self.subTest(endpoint=endpoint, name=name, value=value):
                        field = "files" if endpoint == "/detect-batch" else "file"
                        with patch.object(self.service.model, "predict") as predict:
                            response = self.client.post(endpoint, params={name: value},
                                files=[(field, ("pano.png", self.image_bytes, "image/png"))])
                        self.assertEqual(response.status_code, 422, response.text)
                        predict.assert_not_called()

    def test_truck_and_bus_candidates_are_enabled_without_request_flags(self):
        target = [500, 200, 1300, 800]
        background_car = [100, 400, 300, 600]
        for endpoint in ("/detect", "/detect-batch"):
            for class_id in (5, 7):
                with self.subTest(endpoint=endpoint, class_id=class_id):
                    def predict(*, classes, **kwargs):
                        # Emulate detector filtering: a car-only regression
                        # would leave only the smaller background car here.
                        detections = [(target, class_id), (background_car, 2)]
                        kept = [(box, cls) for box, cls in detections if cls in classes]
                        return [_result([box for box, _ in kept], [cls for _, cls in kept])]
                    field = "files" if endpoint == "/detect-batch" else "file"
                    with patch.object(self.service.model, "predict", side_effect=predict):
                        response = self.client.post(
                            endpoint, files=[(field, ("vehicle.png", self.image_bytes, "image/png"))],
                        )
                    self.assertEqual(response.status_code, 200, response.text)
                    payload = response.json()
                    if endpoint == "/detect-batch":
                        payload = payload["items"][0]
                    self.assertEqual(payload["bbox_xyxy"], target)

    def test_seam_verification_accepts_a_vehicle_reclassified_as_truck(self):
        edge = [0, 400, 300, 600]
        rolled = [700, 400, 1300, 600]
        for endpoint in ("/detect", "/detect-batch"):
            with self.subTest(endpoint=endpoint):
                payload = self._post(endpoint, [[_result([edge], [2])], [_result([rolled], [7])]], {})
                self.assertEqual(payload["bbox_xyxy"], [1700, 400, 300, 600])
                self.assertTrue(payload["wraps_x"])

    def test_candidate_labels_preserve_detected_vehicle_class(self):
        for class_id, label in ((2, "car"), (5, "bus"), (7, "truck")):
            with self.subTest(class_id=class_id):
                _, candidates = self.service._result_to_payload(
                    _result([[500, 200, 1300, 800]], [class_id]), 2000, 1000,
                )
                self.assertEqual(candidates[0]["label"], label)

    def test_health_reports_vehicle_classes_and_preserves_legacy_alias(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["vehicle_class_ids"], [2, 5, 7])
        self.assertEqual(response.json()["car_class_ids"], [2, 5, 7])

    def test_openapi_and_python_options_expose_raw_defaults(self):
        expected = {"imgsz": 1920, "horizontal_center_weight": 0.0, "vertical_center_sigma": 0.035,
                    "operator_prior": True, "shot_type": "b"}
        for options_class in (self.service.DetectionOptions, self.service.BatchDetectionOptions):
            options = options_class().model_dump()
            self.assertEqual({name: options[name] for name in expected}, expected)
        schema = self.client.get("/openapi.json").json()
        for endpoint in ("/detect", "/detect-batch"):
            parameters = {p["name"]: p["schema"] for p in schema["paths"][endpoint]["post"]["parameters"]}
            self.assertEqual({name: parameters[name]["default"] for name in expected}, expected)

    def test_warm_up_uses_raw_inference_size_and_all_supported_vehicle_classes(self):
        was_ready = self.service.app.state.model_ready
        try:
            with patch.object(self.service.model, "predict") as predict:
                self.service.warm_up_model()
            self.assertEqual(predict.call_count, 2)
            vehicle_call, person_call = predict.call_args_list
            self.assertEqual(vehicle_call.kwargs["classes"], [2, 5, 7])
            self.assertEqual(vehicle_call.kwargs["imgsz"], 1920)
            self.assertEqual(vehicle_call.kwargs["source"].shape, (1920, 1920, 3))
            self.assertEqual(person_call.kwargs["classes"], [0])
            self.assertEqual(person_call.kwargs["imgsz"], 1280)
        finally:
            self.service.app.state.model_ready = was_ready


if __name__ == "__main__":
    unittest.main()

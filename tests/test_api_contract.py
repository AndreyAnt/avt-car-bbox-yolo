"""Freeze the public v0.1.23 request/response schema while changing inference."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import BaseModel, ConfigDict

from test_operator_api import CENTER, ENDPOINTS, _post_one, _result, client, image_bytes, service


def contract(value):
    if isinstance(value, list):
        return [contract(item) for item in value]
    if isinstance(value, dict):
        return {key: contract(item) for key, item in value.items()
                if key not in {"description", "summary", "title", "example", "examples"}}
    return value


def test_all_request_parameters_and_response_schemas_match_v023(service):
    previous = json.loads((Path(__file__).parent / "fixtures/api_contract_v0_1_23.json").read_text())
    current = service.app.openapi()
    assert contract({key: current[key] for key in ("paths", "components")}) == previous


class LegacyDetection(BaseModel):
    """Existing consumers that ignore additive fields can keep their old model."""
    model_config = ConfigDict(extra="ignore")
    filename: str
    image_size: dict[str, int]
    app_version: str
    bbox_xyxy: list[float] | None
    confidence: float | None
    wraps_x: bool


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("box", (None, CENTER))
def test_legacy_requests_keep_old_field_types_and_omit_skip_reason(service, client, image_bytes, endpoint, box):
    predictions = [[_result([] if box is None else [box])]]
    if box is not None:
        predictions += [[_result([], class_id=0)], [_result([], class_id=0)]]
    with patch.object(service.model, "predict", side_effect=predictions) as predict:
        payload = _post_one(client, endpoint, image_bytes)
    assert predict.call_count == len(predictions)
    parsed = LegacyDetection.model_validate(payload)
    assert parsed.image_size == {"w": 2000, "h": 1000}
    assert parsed.bbox_xyxy == box
    assert "skip_reason" not in payload
    assert payload["status"] == ("selected" if box else "not_detected")
    assert payload["operator_prior_applied"] is False

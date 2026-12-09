"""Geometry, candidate competition, and replay of all manually audited captures."""
from collections import Counter
import json
import math

import pytest

from car_detection_logic import (
    _map_crop_bbox_to_original, _operator_crop_region, _select_refined_candidate,
)
from scripts.replay_capture_validation import FIXTURE, replay_selection


@pytest.mark.parametrize("width,height,target,y,expected", [
    (2000, 1000, .5, .56, (500, 310, 1000, 500)),
    (2000, 1000, 0, .56, (1500, 310, 1000, 500)),
    (2000, 1000, 1, .56, (1500, 310, 1000, 500)),
    (2001, 1000, .5, .56, (500, 310, 1000, 500)),
    (2000, 1000, .5, 0, (500, 0, 1000, 500)),
    (2000, 1000, .5, 1, (500, 500, 1000, 500)),
    (1484, 636, .5, .56, None),
    (2000, 1000, None, .56, None),
    (2000, 1000, math.nan, .56, None),
    (2000, 1000, math.inf, .56, None),
    (2000, 1000, .5, math.nan, None),
    (2000, 1000, .5, 1.1, None),
    (2, 1, .5, .56, None),
])
def test_crop_region_respects_geometry_and_requires_a_direction(width, height, target, y, expected):
    assert _operator_crop_region(width, height, target, y) == expected


@pytest.mark.parametrize("box,region,expected", [
    ([300, 150, 700, 350], (500, 310, 1000, 500), [800, 460, 1200, 660]),
    ([300, 150, 700, 350], (1500, 310, 1000, 500), [1800, 460, 200, 660]),
    ([-1, -1, 1100, 600], (1500, 310, 1000, 500), [1500, 310, 500, 810]),
    ([0, 0, 0, 10], (500, 310, 1000, 500), None),
    ([10, 20, 5, 30], (500, 310, 1000, 500), None),
    ([0, 30, 10, 20], (500, 310, 1000, 500), None),
    ([0, 0, math.nan, 10], (500, 310, 1000, 500), None),
])
def test_mapping_restores_original_coordinates_and_wrap(box, region, expected):
    assert _map_crop_bbox_to_original(box, region, 2000) == expected


def test_competition_retains_original_on_exact_ties_and_uses_confidence_only_for_score_ties():
    original = {"bbox_xyxy": [800, 460, 1200, 660], "confidence": .8, "wraps_x": False}
    assert _select_refined_candidate(original, [], [], 2000, 1000) is original
    assert _select_refined_candidate(original, [original["bbox_xyxy"]], [.8], 2000, 1000) is original
    higher_confidence = _select_refined_candidate(original, [original["bbox_xyxy"]], [.9], 2000, 1000)
    assert higher_confidence == {**original, "confidence": .9}
    # Confidence cannot promote a smaller box when its geometric score is lower.
    assert _select_refined_candidate(original, [[900, 510, 1100, 610]], [.99], 2000, 1000) is original


def test_crop_can_recover_target_without_discarding_verified_seam_winner():
    neighbor = {"bbox_xyxy": [1400, 460, 1900, 660], "confidence": .9, "wraps_x": False}
    target = [800, 460, 1200, 660]
    selected = _select_refined_candidate(neighbor, [target], [.7], 2000, 1000, operator_target_x=.5)
    assert selected == {"bbox_xyxy": target, "confidence": .7, "wraps_x": False}
    seam = {"bbox_xyxy": [1800, 460, 200, 660], "confidence": .8, "wraps_x": True}
    assert _select_refined_candidate(seam, [target], [.95], 2000, 1000, operator_target_x=0) is seam


ROWS = json.loads(FIXTURE.read_text())["images"]


@pytest.mark.parametrize("row", ROWS, ids=lambda row: f"{row['capture']}-{row['scene']}")
def test_all_recorded_captures_match_audited_reference(row):
    if row["shot_type"] == "other":
        assert replay_selection(row) is None
        return
    assert replay_selection(row, include_crop=False) == row["baseline"]
    assert replay_selection(row) == row["expected"]
    if row["geometry"] == "partial_preview":
        assert row["expected"] == row["baseline"]


def test_reference_contains_all_captures_including_unresolved_failures():
    counts = Counter(row["geometry"] for row in ROWS if row["shot_type"] != "other")
    assert counts == {"raw_360": 100, "partial_preview": 28}
    assert sum(row["shot_type"] == "other" for row in ROWS) == 38
    failures = {(row["capture"], row["scene"]) for row in ROWS
                if row.get("expected_correct_identity") is False}
    assert failures == {("949-Pano-31", "d06"), *(('NArNMYE2yV', scene) for scene in ('d5', 'd7', 'd9', 'd14'))}

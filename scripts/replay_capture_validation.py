"""Replay recorded detections without YOLO, images or network access.

The fixture contains real model outputs; both horizontal-weight configurations
reuse precisely the same detections. Correctness of a changed selection requires
visual review, so the comparison reports changes rather than inventing labels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from car_detection_logic import (
    DEFAULT_VERTICAL_CENTER_FLOOR, SHOT_VERTICAL_CENTERS,
    _candidate_payload, _find_seam_edge_candidates, _map_crop_bbox_to_original,
    _operator_crop_region, _rank_car_candidates_xyxy,
    _select_refined_candidate, _select_verified_rolled_candidate,
)

FIXTURE = ROOT / "tests/fixtures/crop_captures.json"


def replay_selection(row, horizontal_weight=0.0, include_crop=True):
    if row["shot_type"] == "other":
        return None
    width, height = row["width"], row["height"]
    weights = dict(horizontal_center_weight=horizontal_weight,
                   vertical_center_sigma=.035,
                   vertical_center_target=SHOT_VERTICAL_CENTERS[row["shot_type"]],
                   vertical_center_floor=DEFAULT_VERTICAL_CENTER_FLOOR,
                   operator_target_x=row["operator_target_x"])

    def candidates(prediction):
        ranks = _rank_car_candidates_xyxy(prediction["boxes"], prediction["confidences"], width, height, 1.0, **weights)
        return [_candidate_payload(rank, index, prediction["boxes"][index],
                prediction["confidences"][index], score, width, height)
                for rank, (index, score) in enumerate(ranks, 1)]

    first = candidates(row["vehicle_passes"][0])
    winner = {key: first[0][key] for key in ("bbox_xyxy", "confidence", "wraps_x")}
    if len(row["vehicle_passes"]) > 1:
        rolled = _select_verified_rolled_candidate(
            candidates(row["vehicle_passes"][1]), _find_seam_edge_candidates(first, width, height),
            width, height, width//2, main_candidate=first[0], vertical_center_weight=1.0, **weights)
        if rolled is not None:
            winner = rolled
    region = _operator_crop_region(width, height, row["operator_target_x"], weights["vertical_center_target"])
    if not include_crop or region is None or row["crop_pass"] is None:
        return winner
    boxes, confidences = [], []
    for box, confidence in zip(row["crop_pass"]["boxes"], row["crop_pass"]["confidences"]):
        mapped = _map_crop_bbox_to_original(box, region, width)
        if mapped is not None:
            boxes.append(mapped)
            confidences.append(confidence)
    return _select_refined_candidate(winner, boxes, confidences, width, height, 1.0, **weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write detailed X-weight comparison JSON")
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text())
    changed = []
    counts = Counter()
    for row in fixture["images"]:
        if row["shot_type"] == "other":
            counts["skipped"] += 1
            continue
        assert replay_selection(row, include_crop=False) == row["baseline"], row["filename"]
        zero = replay_selection(row)
        assert zero == row["expected"], (row["capture"], row["filename"])
        one = replay_selection(row, horizontal_weight=1.0)
        counts["exact_reference_matches"] += 1
        if zero != one:
            changed.append({"capture": row["capture"], "filename": row["filename"], "scene": row["scene"],
                            "weight_zero": zero, "weight_one": one,
                            "zero_correct_identity": row["expected_correct_identity"]})
    output = {"method": "Same cached detections; original, verified seam and eligible crop candidates rescored with horizontal_center_weight=0 versus 1; all other parameters fixed.",
              "summary": {**counts, "changed_selections": len(changed)}, "changes": changed}
    if args.output:
        args.output.write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

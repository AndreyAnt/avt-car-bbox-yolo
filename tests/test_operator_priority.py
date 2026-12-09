import math
import unittest

from car_detection_logic import (
    DEFAULT_VERTICAL_CENTER_FLOOR,
    SHOT_VERTICAL_CENTERS,
    _bbox_metrics,
    _candidate_payload,
    _main_car_score,
    _operator_target_x,
    _person_class_ids,
    _pick_main_car_xyxy,
    _rank_car_candidates_xyxy,
    _select_verified_rolled_candidate,
)


W, H = 2000, 1000


def person_pass(boxes, confs=None, shift=0):
    return {"boxes": boxes, "confs": confs if confs is not None else [0.8] * len(boxes), "shift": shift}


class OperatorDirectionTests(unittest.TestCase):
    def test_person_class_follows_model_metadata_and_can_be_absent(self):
        self.assertEqual(_person_class_ids({0: "car", 7: "person", 9: "truck"}), [7])
        self.assertEqual(_person_class_ids({0: "car", 7: "truck"}), [])

    def test_empty_or_invalid_person_detections_have_no_direction(self):
        invalid = person_pass(
            [[100, 100, 200, 100], [100, 300, 200, 100], [200, 0, 100, 900],
             [0, 0, 100, 1000], [0, 0, 100, float("nan")], [0, 0, 100],
             [0, 0, 100, 900], [0, 0, 100, 900]],
            [0.9, 0.9, 0.9, 0.249, 0.9, 0.9, float("inf"), 1.1],
        )
        self.assertIsNone(_operator_target_x([], W, H))
        self.assertIsNone(_operator_target_x([invalid], W, H))
        self.assertIsNone(_operator_target_x([person_pass([[0, 0, 100, 900]])], 0, H))
        self.assertIsNone(_operator_target_x([person_pass([[0, 0, 100, 900]])], W, 0))
        self.assertIsNone(_operator_target_x([person_pass([[0, 0, 100, 900]], shift=float("nan"))], W, H))

    def test_tallest_person_wins_instead_of_widest_or_most_confident(self):
        predictions = [person_pass(
            [[0, 100, 200, 900], [700, 100, 1300, 700]], [0.25, 0.99],
        )]
        # Tallest person's center is .05W: opposite .55, blended toward .5.
        self.assertAlmostEqual(_operator_target_x(predictions, W, H), 0.5125)

    def test_opposite_direction_is_blended_circularly_near_both_anchors(self):
        for center, expected in ((0.05, 0.5125), (0.95, 0.4875), (0.45, 0.9875), (0.55, 0.0125)):
            with self.subTest(center=center):
                box = [center * W - 20, 100, center * W + 20, 900]
                self.assertAlmostEqual(_operator_target_x([person_pass([box])], W, H), expected)

    def test_rolled_person_is_mapped_back_before_heading_is_calculated(self):
        original = person_pass([[0, 100, 100, 500]])
        rolled = person_pass([[900, 50, 1100, 950]], shift=W // 2)
        self.assertEqual(_operator_target_x([original, rolled], W, H), 0.5)
        self.assertEqual(_operator_target_x([person_pass([[0, 50, 200, 950]])], W, H), 0.5125)

    def test_person_heading_is_independent_of_input_resolution(self):
        reference = person_pass([[900, 50, 1100, 950]], shift=W // 2)
        scaled = person_pass([[1800, 100, 2200, 1900]], shift=W)
        self.assertEqual(_operator_target_x([reference], W, H), _operator_target_x([scaled], W * 2, H * 2))


class BoundedProfilePriorityTests(unittest.TestCase):
    def test_no_person_keeps_the_area_and_y_score_without_an_orientation_bonus(self):
        boxes = [[950, 510, 1050, 610], [1950, 510, 50, 610]]
        no_person = _operator_target_x([person_pass([[0, 0, 100, 900]], [0.1])], W, H)
        options = dict(horizontal_center_weight=0, vertical_center_sigma=.035,
                       vertical_center_target=.56, vertical_center_floor=.35,
                       operator_target_x=no_person)
        ranked = _rank_car_candidates_xyxy(boxes, [.7, .9], W, H, **options)
        self.assertEqual(ranked, [(1, 20000.0), (0, 20000.0)])
        self.assertEqual(_pick_main_car_xyxy(boxes, [.7, .9], W, H, **options), (1, .9))
        options["operator_target_x"] = .5
        self.assertEqual(_pick_main_car_xyxy(boxes, [.7, .9], W, H, **options), (0, .7))

    def test_profile_moves_both_vertical_preferences_to_the_shot_height(self):
        boxes = [[800, 450, 1200, 550], [800, 600, 1200, 700]]
        options = dict(horizontal_center_weight=0, vertical_center_floor=DEFAULT_VERTICAL_CENTER_FLOOR)
        self.assertEqual(_pick_main_car_xyxy(boxes, [.8, .8], W, H, **options)[0], 0)
        self.assertEqual(_pick_main_car_xyxy(
            boxes, [.8, .8], W, H, vertical_center_target=SHOT_VERTICAL_CENTERS["a"], **options,
        )[0], 1)

    def test_gaussian_floor_prevents_area_score_from_being_almost_zeroed(self):
        metrics = _bbox_metrics(900, 850, 1100, 950, W, H)
        legacy = _main_car_score(metrics, H, 1, img_w=W, horizontal_center_weight=0)
        bounded = _main_car_score(metrics, H, 1, img_w=W, horizontal_center_weight=0,
                                  vertical_center_floor=.35)
        self.assertLess(legacy, 1e-20)
        self.assertAlmostEqual(bounded, metrics["area"] * 1.2 * .35)

    def test_d_preserves_the_calibrated_open_panels_height_and_bounded_multipliers(self):
        # At Y=.57, the original open-panels target .535 is exactly one sigma
        # away. Keep its soft Y bonus, Gaussian floor and peak operator bonus.
        metrics = _bbox_metrics(800, 470, 1200, 670, W, H)
        score = _main_car_score(
            metrics, H, 1, img_w=W, horizontal_center_weight=0,
            vertical_center_target=SHOT_VERTICAL_CENTERS["d"],
            vertical_center_floor=DEFAULT_VERTICAL_CENTER_FLOOR, operator_target_x=.5,
        )
        self.assertAlmostEqual(score, 80000 * 1.93 * (.35 + .65 * math.exp(-.5)) * 5)

    def test_operator_multiplier_is_bounded_and_uses_circular_distance(self):
        base = _bbox_metrics(1900, 450, 100, 550, W, H)
        options = dict(img_w=W, horizontal_center_weight=0, vertical_center_sigma=None)
        ordinary = _main_car_score(base, H, 1, **options)
        peak = _main_car_score(base, H, 1, operator_target_x=0, **options)
        self.assertEqual(peak, ordinary * 5)
        self.assertEqual(peak, _main_car_score(base, H, 1, operator_target_x=1, **options))
        left = _main_car_score(base, H, 1, operator_target_x=.02, **options)
        right = _main_car_score(base, H, 1, operator_target_x=.98, **options)
        self.assertAlmostEqual(left, right)
        opposite = _main_car_score(base, H, 1, operator_target_x=.5, **options)
        self.assertGreaterEqual(opposite, ordinary)
        self.assertLess(opposite, ordinary * 1.002)

    def test_previous_score_defaults_remain_exact_for_existing_callers(self):
        metrics = _bbox_metrics(800, 400, 1200, 600, W, H)
        self.assertEqual(_main_car_score(metrics, H, 1, img_w=W), 320000.0)
        explicit = _main_car_score(metrics, H, 1, img_w=W, vertical_center_target=.5,
                                   vertical_center_floor=0, operator_target_x=None)
        self.assertEqual(explicit, 320000.0)

    def test_invalid_new_score_parameters_are_rejected(self):
        metrics = _bbox_metrics(800, 400, 1200, 600, W, H)
        for name in ("vertical_center_target", "vertical_center_floor"):
            for value in (-.1, 1.1, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    _main_car_score(metrics, H, 1, img_w=W, **{name: value})
        with self.assertRaises(ValueError):
            _main_car_score(metrics, H, 1, img_w=W, operator_target_x=float("nan"))
        with self.assertRaisesRegex(ValueError, "img_w"):
            _main_car_score(metrics, H, 1, horizontal_center_weight=0, operator_target_x=.5)

    def test_verified_seam_candidate_uses_original_operator_heading(self):
        def candidate(box):
            return _candidate_payload(1, 0, box, .8, 0, W, H)
        main = candidate([800, 600, 1200, 700])
        rolled = candidate([900, 600, 1100, 700])
        edge = candidate([0, 600, 100, 700])
        options = dict(main_candidate=main, horizontal_center_weight=0,
                       vertical_center_target=.65, vertical_center_floor=.35)
        self.assertIsNone(_select_verified_rolled_candidate([rolled], [edge], W, H, W // 2, **options))
        selected = _select_verified_rolled_candidate(
            [rolled], [edge], W, H, W // 2, operator_target_x=0, **options,
        )
        self.assertEqual(selected["bbox_xyxy"], [1900, 600, 100, 700])
        self.assertIsNone(_select_verified_rolled_candidate(
            [rolled], [edge], W, H, W // 2, operator_target_x=.5, **options,
        ))


if __name__ == "__main__":
    unittest.main()

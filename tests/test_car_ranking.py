import unittest

from car_detection_logic import (
    _bbox_metrics,
    _candidate_payload,
    _find_seam_edge_candidates,
    _main_car_score,
    _pick_main_car_xyxy,
    _rank_car_candidates_xyxy,
    _select_verified_rolled_candidate,
)


IMG_W = 2000
IMG_H = 1000
SHIFT = IMG_W // 2
LEGACY_POSITION_PRIORS = {"horizontal_center_weight": 0.0, "vertical_center_sigma": None}


def _candidate(bbox, confidence=0.8):
    return _candidate_payload(1, 0, bbox, confidence, 0.0, IMG_W, IMG_H)


def _rolled_candidate(original_bbox, confidence=0.8):
    x1, y1, x2, y2 = original_bbox
    return _candidate([(x1 + SHIFT) % IMG_W, y1, (x2 + SHIFT) % IMG_W, y2], confidence)


class BoundedVerticalPriorityTests(unittest.TestCase):
    def test_centered_car_beats_slightly_larger_foreground_car(self):
        boxes = [[0, 650, 600, 850], [700, 400, 1200, 600]]

        index, confidence = _pick_main_car_xyxy(boxes, [0.99, 0.7], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS)

        self.assertEqual(index, 1)
        self.assertEqual(confidence, 0.7)

    def test_zero_weight_restores_area_only_ranking(self):
        boxes = [[0, 650, 600, 850], [700, 400, 1200, 600]]

        ranked = _rank_car_candidates_xyxy(boxes, [0.8, 0.8], IMG_W, IMG_H, 0.0, **LEGACY_POSITION_PRIORS)

        self.assertEqual(ranked, [(0, 120000.0), (1, 100000.0)])

    def test_tiny_centered_background_car_does_not_beat_large_car(self):
        boxes = [[0, 600, 800, 800], [900, 450, 1100, 550]]

        index, _ = _pick_main_car_xyxy(boxes, [0.7, 0.99], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS)

        self.assertEqual(index, 0)

    def test_area_still_decides_when_vertical_centers_match(self):
        boxes = [[100, 400, 600, 600], [900, 400, 1500, 600]]

        index, _ = _pick_main_car_xyxy(boxes, [0.99, 0.7], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS)

        self.assertEqual(index, 1)

    def test_confidence_breaks_equal_weighted_score_ties(self):
        boxes = [[0, 650, 800, 850], [850, 400, 1450, 600]]

        for confidences, expected in (([0.9, 0.7], 0), ([0.7, 0.9], 1)):
            with self.subTest(confidences=confidences):
                ranked = _rank_car_candidates_xyxy(boxes, confidences, IMG_W, IMG_H, **LEGACY_POSITION_PRIORS)
                self.assertEqual(ranked[0][1], ranked[1][1])
                self.assertEqual(ranked[0][0], expected)

    def test_horizontal_panorama_offsets_preserve_scores_and_selection(self):
        boxes = [[0, 650, 600, 850], [700, 400, 1200, 600]]
        expected = _rank_car_candidates_xyxy(boxes, [0.9, 0.7], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS)

        for offset in (0, 137, 800, 1000, 1400, 1999):
            with self.subTest(offset=offset):
                shifted = [
                    [(x1 + offset) % IMG_W, y1, (x2 + offset) % IMG_W, y2]
                    for x1, y1, x2, y2 in boxes
                ]
                self.assertEqual(
                    _rank_car_candidates_xyxy(shifted, [0.9, 0.7], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS),
                    expected,
                )

    def test_image_resolution_does_not_change_selection(self):
        boxes = [[0, 650, 600, 850], [700, 400, 1200, 600]]

        for scale in (0.5, 1, 2, 4):
            with self.subTest(scale=scale):
                index, _ = _pick_main_car_xyxy(
                    [[value * scale for value in box] for box in boxes],
                    [0.8, 0.8], int(IMG_W * scale), int(IMG_H * scale), **LEGACY_POSITION_PRIORS,
                )
                self.assertEqual(index, 1)

    def test_equal_distance_above_and_below_mid_height_has_equal_priority(self):
        boxes = [[0, 150, 600, 350], [700, 650, 1300, 850]]

        ranked = _rank_car_candidates_xyxy(boxes, [0.8, 0.8], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS)

        self.assertEqual(ranked[0][1], ranked[1][1])

    def test_center_and_area_use_clamped_image_coordinates(self):
        boxes = [[200, -500, 800, 200], [200, 0, 800, 200]]

        ranked = _rank_car_candidates_xyxy(boxes, [0.8, 0.8], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS)

        self.assertEqual(ranked[0][1], ranked[1][1])

    def test_empty_detections_return_empty_ranking(self):
        self.assertEqual(_rank_car_candidates_xyxy([], [], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS), [])

    def test_zero_height_does_not_divide_by_zero(self):
        self.assertEqual(_rank_car_candidates_xyxy([[0, 0, 100, 200]], [0.8], IMG_W, 0, **LEGACY_POSITION_PRIORS), [(0, 0.0)])


class PositionPriorTests(unittest.TestCase):
    def test_disabled_priors_preserve_legacy_score_exactly(self):
        for bbox in ([0, 650, 600, 850], [1700, 400, 300, 600], [400, -200, 650, 333]):
            metrics = _bbox_metrics(*bbox, IMG_W, IMG_H)
            distance = max(0., min(1., abs(2. * metrics["center_xy"][1] / IMG_H - 1.)))
            expected = float(metrics["area"]) * (1. + 1.7 * (1. - distance))
            with self.subTest(bbox=bbox):
                self.assertEqual(_main_car_score(
                    metrics, IMG_H, 1.7, **LEGACY_POSITION_PRIORS,
                ), expected)
                self.assertEqual(_main_car_score(
                    metrics, IMG_H, 1.7, img_w=IMG_W,
                    horizontal_center_weight=0., vertical_center_sigma=None,
                ), expected)

    def test_horizontal_center_and_seam_receive_equal_bounded_bonus(self):
        boxes = [[950, 450, 1050, 550], [1950, 450, 50, 550],
                 [450, 450, 550, 550], [1450, 450, 1550, 550]]
        ranked = dict(_rank_car_candidates_xyxy(
            boxes, [0.8] * 4, IMG_W, IMG_H, horizontal_center_weight=1.,
        ))
        self.assertEqual(ranked, {0: 40000., 1: 40000., 2: 20000., 3: 20000.})

    def test_horizontal_prior_preserves_half_turn_and_reflection(self):
        boxes = [[75, 400, 275, 600], [900, 400, 1200, 600], [1800, 400, 100, 600]]
        kwargs = {"horizontal_center_weight": 1., "vertical_center_sigma": .035}
        expected = _rank_car_candidates_xyxy(boxes, [0.8] * 3, IMG_W, IMG_H, **kwargs)
        variants = [
            [[(x1 + SHIFT) % IMG_W, y1, (x2 + SHIFT) % IMG_W, y2] for x1, y1, x2, y2 in boxes],
            [[(IMG_W - x2) % IMG_W, y1, (IMG_W - x1) % IMG_W, y2] for x1, y1, x2, y2 in boxes],
        ]
        for variant in variants:
            actual = _rank_car_candidates_xyxy(variant, [0.8] * 3, IMG_W, IMG_H, **kwargs)
            self.assertEqual([i for i, _ in actual], [i for i, _ in expected])
            for (_, actual_score), (_, expected_score) in zip(actual, expected):
                self.assertAlmostEqual(actual_score, expected_score)

    def test_gaussian_can_reject_large_foreground_vehicle(self):
        boxes = [[0, 650, 1200, 850], [700, 430, 1200, 630]]
        self.assertEqual(_pick_main_car_xyxy(
            boxes, [0.9, 0.7], IMG_W, IMG_H, **LEGACY_POSITION_PRIORS,
        )[0], 0)
        self.assertEqual(_pick_main_car_xyxy(
            boxes, [0.9, 0.7], IMG_W, IMG_H,
            horizontal_center_weight=0., vertical_center_sigma=.035,
        )[0], 1)

    def test_gaussian_is_symmetric_and_has_no_bbox_height_bonus(self):
        boxes = [[400, 400, 600, 500], [400, 500, 600, 600], [300, 425, 700, 475]]
        ranked = _rank_car_candidates_xyxy(
            boxes, [0.8] * 3, IMG_W, IMG_H, vertical_center_sigma=.05,
        )
        for _, score in ranked:
            self.assertAlmostEqual(score, ranked[0][1])

    def test_optional_priors_scale_with_image_resolution(self):
        boxes = [[0, 650, 1200, 850], [700, 430, 1200, 630]]
        kwargs = {"horizontal_center_weight": 1., "vertical_center_sigma": .035}
        expected = _rank_car_candidates_xyxy(boxes, [0.9, 0.7], IMG_W, IMG_H, **kwargs)
        for scale in (.5, 2., 4.):
            actual = _rank_car_candidates_xyxy(
                [[v * scale for v in box] for box in boxes], [0.9, 0.7],
                int(IMG_W * scale), int(IMG_H * scale), **kwargs,
            )
            self.assertEqual([i for i, _ in actual], [i for i, _ in expected])
            for (_, score), (_, original) in zip(actual, expected):
                self.assertAlmostEqual(score / scale ** 2, original)

    def test_invalid_gaussian_width_is_rejected(self):
        metrics = _bbox_metrics(400, 400, 600, 600, IMG_W, IMG_H)
        for sigma in (0., -.05, float("inf"), float("nan")):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                _main_car_score(metrics, IMG_H, 1., img_w=IMG_W, vertical_center_sigma=sigma)

    def test_extremely_narrow_gaussian_does_not_overflow(self):
        metrics = _bbox_metrics(400, 450, 600, 650, IMG_W, IMG_H)
        self.assertEqual(_main_car_score(metrics, IMG_H, 1., img_w=IMG_W, vertical_center_sigma=1e-300), 0.)


class SeamRankingTests(unittest.TestCase):
    def test_odd_width_horizontal_prior_uses_mapped_original_center(self):
        width, shift = 2001, 1000
        main = _candidate_payload(1, 0, [950.5, 450, 1050.5, 550], .8, 0., width, IMG_H)
        edge = _candidate_payload(1, 0, [0, 450, 50, 550], .8, 0., width, IMG_H)
        # A mapped seam center of 0 becomes 1000 after rolling, not width / 2.
        rolled = _candidate_payload(1, 0, [950, 450, 1050, 550], .9, 0., width, IMG_H)
        verified = _select_verified_rolled_candidate(
            [rolled], [edge], width, IMG_H, shift, main_candidate=main,
            horizontal_center_weight=1., vertical_center_sigma=.035,
        )
        self.assertIsNotNone(verified)
        self.assertEqual(verified["bbox_xyxy"], [1951., 450., 50., 550.])

    def test_panorama_b3_large_rolled_neighbor_cannot_override_target_with_priors(self):
        width, height = 15520, 7760
        # Cached 1280 inference on raw Santa Fe b3: large neighboring seam car
        # originally overrode the smaller intended vehicle near the horizon.
        main = _candidate_payload(1, 0, [6225.27001953125, 3578.060791015625, 9288.9931640625, 4841.9765625],
                                  .891091525554657, 0., width, height)
        edge = _candidate_payload(1, 1, [12197.3818359375, 3486.364501953125, 15297.5400390625, 5433.05322265625],
                                  .4569009840488434, 0., width, height)
        rolled = _candidate_payload(1, 3, [4408.50830078125, 3472.2333984375, 11602.5576171875, 5487.1103515625],
                                    .3501618504524231, 0., width, height)
        self.assertIsNotNone(_select_verified_rolled_candidate(
            [rolled], [edge], width, height, width // 2, main_candidate=main,
            **LEGACY_POSITION_PRIORS,
        ))
        self.assertIsNone(_select_verified_rolled_candidate(
            [rolled], [edge], width, height, width // 2, main_candidate=main,
            horizontal_center_weight=1., vertical_center_sigma=.035,
        ))

    def test_verified_foreground_car_cannot_override_higher_priority_main_car(self):
        main = _candidate([700, 400, 1200, 600])
        rolled = _rolled_candidate([1700, 650, 300, 850])
        edges = _find_seam_edge_candidates(
            [_candidate([0, 650, 300, 850]), _candidate([1700, 650, 2000, 850])],
            IMG_W, IMG_H,
        )

        verified = _select_verified_rolled_candidate(
            [rolled], edges, IMG_W, IMG_H, SHIFT, main_candidate=main,
        )

        self.assertIsNone(verified)

    def test_small_verified_seam_car_cannot_override_large_main_car(self):
        main = _candidate([600, 200, 1400, 800])
        rolled = _rolled_candidate([1900, 500, 120, 800])
        edges = [_candidate([0, 500, 120, 800])]

        for weight in (0.0, 1.0, 4.0):
            with self.subTest(weight=weight):
                verified = _select_verified_rolled_candidate(
                    [rolled], edges, IMG_W, IMG_H, SHIFT,
                    main_candidate=main, vertical_center_weight=weight,
                )
                self.assertIsNone(verified)

    def test_zero_weight_applies_to_seam_and_main_car_comparison(self):
        main = _candidate([700, 400, 1200, 600])
        bbox = [1700, 650, 300, 850]

        verified = _select_verified_rolled_candidate(
            [_rolled_candidate(bbox)], [_candidate([0, 650, 300, 850])],
            IMG_W, IMG_H, SHIFT, main_candidate=main, vertical_center_weight=0.0,
            **LEGACY_POSITION_PRIORS,
        )

        self.assertIsNotNone(verified)
        self.assertEqual(verified["bbox_xyxy"], bbox)

    def test_verified_main_car_replaces_its_partial_edge_detection(self):
        bbox = [1700, 400, 300, 600]
        edge = _candidate([0, 400, 300, 600])

        verified = _select_verified_rolled_candidate(
            [_rolled_candidate(bbox)], [edge], IMG_W, IMG_H, SHIFT, main_candidate=edge,
        )

        self.assertIsNotNone(verified)
        self.assertEqual(verified["bbox_xyxy"], bbox)
        self.assertTrue(verified["wraps_x"])

    def test_verified_car_can_outrank_an_interior_car(self):
        bbox = [1700, 400, 300, 600]

        verified = _select_verified_rolled_candidate(
            [_rolled_candidate(bbox)], [_candidate([0, 400, 300, 600])],
            IMG_W, IMG_H, SHIFT, main_candidate=_candidate([700, 400, 1100, 600]),
        )

        self.assertIsNotNone(verified)
        self.assertEqual(verified["bbox_xyxy"], bbox)

    def test_verified_cars_compete_by_priority_instead_of_fragment_count(self):
        centered = [1700, 400, 300, 600]
        foreground = [1600, 700, 400, 900]
        edges = [
            _candidate([0, 400, 300, 600]),
            _candidate([0, 700, 400, 900]),
            _candidate([1600, 700, 2000, 900]),
        ]

        for boxes in ([foreground, centered], [centered, foreground]):
            with self.subTest(boxes=boxes):
                verified = _select_verified_rolled_candidate(
                    [_rolled_candidate(box) for box in boxes], edges, IMG_W, IMG_H, SHIFT,
                )
                self.assertIsNotNone(verified)
                self.assertEqual(verified["bbox_xyxy"], centered)

    def test_seam_score_ties_use_confidence_and_preserve_original_on_exact_tie(self):
        main = _candidate([700, 400, 1300, 600], confidence=0.8)
        bbox = [1700, 400, 300, 600]

        for confidence in (0.7, 0.8, 0.9):
            with self.subTest(confidence=confidence):
                verified = _select_verified_rolled_candidate(
                    [_rolled_candidate(bbox, confidence)], [_candidate([0, 400, 300, 600])],
                    IMG_W, IMG_H, SHIFT, main_candidate=main,
                )
                if confidence > 0.8:
                    self.assertIsNotNone(verified)
                    self.assertEqual(verified["bbox_xyxy"], bbox)
                else:
                    self.assertIsNone(verified)

    def test_high_priority_seam_car_still_requires_matching_edge_evidence(self):
        for options in (LEGACY_POSITION_PRIORS, {}):
            with self.subTest(options=options):
                verified = _select_verified_rolled_candidate(
                    [_rolled_candidate([1500, 200, 500, 600])], [_candidate([0, 700, 300, 900])],
                    IMG_W, IMG_H, SHIFT, **options,
                )
                self.assertIsNone(verified)


if __name__ == "__main__":
    unittest.main()

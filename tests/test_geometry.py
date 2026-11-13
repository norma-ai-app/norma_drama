import unittest

import numpy as np

from tests.support import package

geometry = package.motion_geometry


class GeometryTests(unittest.TestCase):
    def test_downsampling_keeps_time_and_wan_frame_count(self):
        self.assertEqual(geometry.frame_indices(10, 30, 15, 77), [0, 2, 4, 6, 8])

    def test_upsampling_preserves_source_bounds_and_budget(self):
        result = geometry.frame_indices(20, 12, 24, 9)
        self.assertEqual(len(result), 9)
        self.assertEqual(result, sorted(result))
        self.assertTrue(all(0 <= i < 20 for i in result))
        self.assertEqual(geometry.frame_indices(1, 24, 16, 77), [0])

    def test_invalid_timing_is_rejected(self):
        for source, target, budget in [
            (0, 16, 77),
            (float("nan"), 16, 77),
            (24, 0, 77),
            (24, float("inf"), 77),
            (24, 16, 4),
            (24, 16, 77.5),
        ]:
            with self.subTest(source=source, target=target, budget=budget):
                with self.assertRaises(ValueError):
                    geometry.frame_indices(10, source, target, budget)

    def test_native_openpose_round_trip_preserves_133_landmarks(self):
        raw = [(i, i + 0.5, 0.9) for i in range(133)]
        inserted = raw[:17] + [(5.5, 6, 0.9)] + raw[17:]
        mapped = inserted.copy()
        old = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
        new = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
        for a, b in zip(old, new, strict=True):
            mapped[b] = inserted[a]
        frame = dict(
            zip(
                (
                    "pose_keypoints_2d",
                    "foot_keypoints_2d",
                    "face_keypoints_2d",
                    "hand_right_keypoints_2d",
                    "hand_left_keypoints_2d",
                ),
                [
                    [v for row in rows for v in row]
                    for rows in [
                        mapped[:18],
                        mapped[18:24],
                        mapped[24:92] + [mapped[14], mapped[15]],
                        mapped[92:113],
                        mapped[113:134],
                    ]
                ],
                strict=True,
            )
        )
        points, scores = geometry.decode_openpose(frame)
        self.assertEqual(points, [r[:2] for r in raw])
        self.assertEqual(scores, [r[2] for r in raw])

    def test_missing_landmarks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            geometry.decode_openpose({"pose_keypoints_2d": [1, 2]})

    def test_invalid_points_do_not_expand_the_performer_box(self):
        points = [(40, 50), (60, 70), (float("nan"), 10), (999, 999)]
        self.assertEqual(
            geometry.performer_box(points, [0.9, 0.9, 1, 0.1], 100, 100, 10), [30, 40, 70, 80]
        )

    def test_mask_selection_covers_both_face_and_body(self):
        points = [(2, 2)] * 23 + [(7, 7)] * 68
        masks = np.zeros((2, 10, 10), dtype=bool)
        masks[0, 2, 2] = True
        masks[1, 2, 2] = masks[1, 7, 7] = True
        chosen, evidence = geometry.choose_person_mask(
            masks, [0.99, 0.5], points, [0.9] * 91, 10, 10
        )
        self.assertEqual(chosen, 1)
        self.assertEqual(evidence["minimum_group_coverage"], 1)

    def test_empty_full_frame_and_nan_masks_are_rejected(self):
        for mask, confidence in [
            (np.zeros((1, 10, 10)), [1]),
            (np.ones((1, 10, 10)), [1]),
            (np.eye(10)[None], [float("nan")]),
        ]:
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    geometry.choose_person_mask(mask, confidence, [(2, 2)] * 91, [0.9] * 91, 10, 10)

    def test_head_mask_includes_more_than_the_landmark_box(self):
        face = [(40, 40), (50, 40), (60, 40), (40, 60), (50, 60), (60, 60)]
        head = geometry.head_ellipse([(0, 0)] * 23 + face, [1] * 29, 100, 100)
        self.assertLess(head["center"][1], 50)
        self.assertGreater(head["axes"][1], 10)

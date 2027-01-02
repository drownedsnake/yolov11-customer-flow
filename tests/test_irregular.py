import unittest
from unittest.mock import Mock

import numpy as np

from crossing import GateCounter, validate_gate
from flow import TrackViews, scale_gate


class GateTests(unittest.TestCase):
    def follow(self, path, gate=((0, 0), (20, 0)), **kwargs):
        options = {"margin": 1., "confirm_frames": 1, **kwargs}
        counter = GateCounter(gate, **options)
        return [v for i, (x, y) in enumerate(path) if (v := counter.update(1, x, y, i))]

    def test_oriented_corner_crossing_counts_once(self):
        gate = [(0, 5), (10, 0), (20, 5)]
        self.assertEqual(self.follow([(10, -7), (10, 7)], gate), ["forward"])
        self.assertEqual(self.follow([(10, -7), (10, 0), (10, 7)], gate[::-1]), ["reverse"])
        self.assertEqual(self.follow([(3, 0), (17, 0)], gate), [])
        self.assertEqual(self.follow([(3, 0), (10, 0), (17, 0)], gate), [])

    def test_opposing_gate_segments_in_a_single_step(self):
        gate = [(0, 10), (0, 0), (20, 0), (20, 10)]
        self.assertEqual(self.follow([(-10, 5), (30, 5)], gate), [])
        self.assertEqual(self.follow([(-10, 5), (7, 5), (30, 5)], gate), ["forward", "reverse"])
        self.assertEqual(self.follow([(-10, 13), (7, 13), (30, 13)], gate), [])

    def test_stable_observations_then_return_can_rearm(self):
        ys = [-8, -7, 2, -4, 7, 9, -8, -9, -10, -10, 8, 10, 8, 8, -8, -9]
        out = self.follow([(6, y) for y in ys], confirm_frames=2, rearm_frames=4)
        self.assertEqual(out, ["forward", "reverse", "forward"])
        # A brief return to the original side immediately after a valid
        # crossing must not manufacture a second forward count.
        self.assertEqual(self.follow([(6, y) for y in (-8, 8, -8, 8, 8, 8, 8)], rearm_frames=4),
                         ["forward"])
        self.assertEqual(self.follow([(4, -7), (4, 7), (5, -7), (6, 7)]),
                         ["forward", "reverse", "forward"])

    def test_finite_extension_and_wrong_way_in_buffer(self):
        path = [(5, -5), (5, 1), (5, -1), (24, -1), (24, 1), (24, 5)]
        self.assertEqual(self.follow(path), [])
        self.assertEqual(self.follow([(5, -5), (5, 1), (20, 2)]), ["forward"])
        self.assertEqual(self.follow([(5, -5), (22, -1), (22, 1), (5, 5)]), [])

    def test_roi_exit_resets_track_and_suppresses_outside_crossing(self):
        roi = [(2, -12), (14, -12), (14, 12), (2, 12)]
        self.assertEqual(self.follow([(1, -8), (1, 8)], roi=roi), [])
        self.assertEqual(self.follow([(6, -8), (17, -1), (6, 8)], roi=roi), [])
        self.assertEqual(self.follow([(2, -8), (2, 8)], roi=roi), ["forward"])

    def test_reject_crossing_in_cutout_of_concave_roi(self):
        roi = [(0, -10), (20, -10), (20, 10), (0, 10), (0, 2), (14, 2), (14, -2), (0, -2)]
        self.assertEqual(self.follow([(6, -8), (6, 8)], roi=roi), [])
        self.assertEqual(self.follow([(17, -8), (17, 8)], roi=roi), ["forward"])

    def test_validate_and_resize(self):
        self.assertEqual(validate_gate((3, 4, 10, 10)), (((3, 4), (10, 10)), ()))
        for bad in [[], [(0, 1)], [(0, 0), (5, 5), (0, 5), (5, 0)], [(1, 1), (1, 1)],
                    [(1, 5), (1, 8), (1, 4)], (0, 0, 2, float("inf"))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_gate(bad)
        with self.assertRaises(ValueError):
            validate_gate([(0, 0), (10, 0)], [(0, 1), (10, 10)])
        with self.assertRaises(ValueError):
            validate_gate([(0, 0), (10, 0)], [(0, 1), (2, 1), (5, 1)])
        line, roi, scale = scale_gate([(0, 1), (4, 6), (10, 8)], [(0, 0), (5, 6), (10, 0)], (11, 9), 21, 17)
        self.assertEqual(line, ((0, 2), (8, 12), (20, 16)))
        self.assertEqual(roi, ((0, 0), (10, 12), (20, 0)))
        self.assertEqual(scale, 2.)


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.views = TrackViews(self.model, .7, 6)
        self.frame = np.full((640, 480, 3), 80, dtype=np.uint8)
        self.boxes = [(1, 50, 20, 220, 490), (2, 330, 10, 338, 29)]

    def test_memory_limits_and_multiview_vote(self):
        for i in range(20):
            self.views.retain(self.frame, self.boxes, i)
        self.model.predict.assert_not_called()
        self.assertNotIn(2, self.views.views)
        self.assertEqual(len(self.views.views[1]), 5)
        self.assertTrue(all(crop.shape[0] <= 288 for _, _, crop, _ in self.views.views[1]))
        self.model.predict.return_value = [("female", .92)]*4 + [("male", .6)]
        self.assertEqual(self.views.classify(1, 20), ("female", .816))
        self.model.predict.return_value = [("female", .92)]*3 + [("male", .9)]*2
        self.assertEqual(self.views.classify(1, 20)[0], "unknown")
        self.model.predict.return_value = [("male", .9)]*2 + [("unknown", .5)]*3
        self.assertEqual(self.views.classify(1, 20)[0], "unknown")
        self.assertEqual(self.views.classify(1, 50), ("unknown", 0.))

    def test_occluded_or_tiny_person_not_forced_to_a_class(self):
        self.views.retain(self.frame, self.boxes + [(3, 50, 20, 220, 490)], 0)
        self.assertEqual(self.views.views, {})
        self.views.retain(self.frame, self.boxes, 1)
        self.assertEqual(self.views.classify(1, 1), ("unknown", 0.))
        self.model.predict.assert_not_called()

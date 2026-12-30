import unittest

import numpy as np

from tracking import PeopleTracker


def person(x, score=0.9):
    return [x, 0, x + 10, 24, score]


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = PeopleTracker()

    def step(self, *rows):
        detections = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
        return self.tracker.update(detections)

    def test_low_score_can_continue_but_cannot_start_a_track(self):
        self.assertEqual(self.step(person(1, 0.2)), [])
        self.assertEqual(self.step(person(2, 0.25)), [(1, 2, 0, 12, 24)])
        self.assertEqual(self.step(person(3, 0.1), person(90, 0.2)), [(1, 3, 0, 13, 24)])
        self.assertEqual(self.step(person(4, 0.09)), [])

    def test_confidence_below_default_floor(self):
        self.tracker = PeopleTracker(confidence=0.05)
        self.assertEqual(self.step(person(0, 0.06)), [(1, 0, 0, 10, 24)])

    def test_high_confidence_stage_has_priority(self):
        self.step(person(0))
        self.assertEqual(self.step(person(0, 0.2), person(3)), [(1, 3, 0, 13, 24)])

    def test_global_assignment_avoids_greedy_id_switch(self):
        self.step(person(0), person(4))
        # Taking the best individual pair (0 -> 1) strands the second track.
        self.assertEqual(self.step(person(1), person(-3)), [(1, -3, 0, 7, 24), (2, 1, 0, 11, 24)])

    def test_opposing_motion_survives_one_merged_detection(self):
        self.step(person(0), person(16))
        self.step(person(12), person(4))
        self.assertEqual(len(self.step(person(8))), 1)
        self.assertEqual(self.step(person(4), person(12)), [(1, 12, 0, 22, 24), (2, 4, 0, 14, 24)])

    def test_prediction_bridges_occlusion_without_emitting_ghosts(self):
        self.step(person(0))
        self.step(person(4))
        self.assertEqual(self.step(), [])
        self.assertEqual(self.step(), [])
        self.assertEqual(self.step(person(16)), [(1, 16, 0, 26, 24)])
        self.assertEqual(self.step(person(20)), [(1, 20, 0, 30, 24)])

    def test_stale_id_expires_and_is_never_recycled(self):
        self.tracker = PeopleTracker(max_age=1)
        self.step(person(0))
        self.step()
        self.assertEqual(self.step(person(0))[0][0], 1)
        self.step()
        self.step()
        self.assertEqual(self.step(person(0))[0][0], 2)

    def test_distant_box_starts_new_id_and_old_one_can_return(self):
        self.step(person(1))
        self.assertEqual(self.step(person(51)), [(2, 51, 0, 61, 24)])
        self.assertEqual(self.step(person(1)), [(1, 1, 0, 11, 24)])

    def test_invalid_boxes_are_excluded(self):
        rows = [person(float("nan")), [0, 0, 0, 1, 0.9], person(2, 1.5)]
        self.assertEqual(self.step(*rows), [])
        with self.assertRaises(ValueError):
            self.tracker.update(np.zeros((2, 6)))

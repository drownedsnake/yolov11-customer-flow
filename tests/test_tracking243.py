"""Separate detections from new arrivals when full and partial boxes coexist."""
import unittest

from tracking import PeopleTracker


class DetectionOverlapTests(unittest.TestCase):
    def test_still_image_has_no_later_chance_to_recover_a_nested_detection(self):
        tracker = PeopleTracker(filter_duplicates=False)
        self.assertEqual(len(tracker.update([[0, 0, 55, 122, .46], [1, 0, 54, 65, .32]])), 2)

    def test_partially_clipped_pair_starts_just_one_track_in_either_order(self):
        full = [0, 0, 55, 122, .46]
        upper = [1, 0, 54, 65, .32]
        for first in ([full, upper], [upper, full]):
            tracker = PeopleTracker()
            self.assertEqual(tracker.update(first), [(1, 0, 0, 55, 122)])
            # Scores swap after entry. The match to the whole box wins.
            self.assertEqual(tracker.update([[*upper[:4], .52], [*full[:4], .39]]),
                             [(1, 0, 0, 55, 122)])
            self.assertEqual(tracker.update([upper]), [(1, 1, 0, 54, 65)])

    def test_two_neighbours_not_covered_by_one_wide_box(self):
        left = [5, 20, 37, 110, .32]
        right = [35, 19, 75, 109, .34]
        wide = [5, 19, 75, 110, .40]
        tracker = PeopleTracker()
        self.assertEqual(tracker.update([wide, left, right]),
                         [(1, *left[:4]), (2, *right[:4])])
        self.assertEqual(tracker.update([right, wide, left]),
                         [(1, *left[:4]), (2, *right[:4])])

    def test_low_score_fragments_cannot_erase_a_legitimate_person(self):
        tracker = PeopleTracker()
        rows = [[0, 0, 100, 100, .40], [0, 0, 50, 100, .21], [50, 0, 100, 100, .22]]
        self.assertEqual(tracker.update(rows), [(1, 0, 0, 100, 100)])

    def test_already_distinct_tracks_are_allowed_to_overlap(self):
        tracker = PeopleTracker()
        tracker.update([[0, 0, 40, 80, .88], [22, 0, 53, 60, .73]])
        self.assertEqual(tracker.update([[0, 0, 40, 80, .61], [9, 0, 40, 60, .34]]),
                         [(1, 0, 0, 40, 80), (2, 9, 0, 40, 60)])

    def test_separate_small_offset_and_confident_arrivals(self):
        for extra in ([0, 0, 20, 30, .27], [10, 30, 50, 92, .35], [0, 0, 50, 60, .81]):
            tracker = PeopleTracker()
            rows = [[0, 0, 60, 100, .9], extra]
            self.assertEqual(tracker.update(rows), [(1, 0, 0, 60, 100), (2, *extra[:4])])

    def test_fast_side_exit_and_return_do_not_leave_ghost_boxes(self):
        tracker = PeopleTracker(max_age=0)
        self.assertEqual(tracker.update([[0, 15, 12, 30, .26]]), [(1, 0, 15, 12, 30)])
        self.assertEqual(tracker.update([]), [])
        self.assertEqual(tracker.update([[0, 15, 12, 30, .26]]), [(2, 0, 15, 12, 30)])

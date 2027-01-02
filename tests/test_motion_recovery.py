"""Moving-only track recovery must not silently merge separate customers."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from presence import ScreenCounter
from tracking import PeopleTracker


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(93)
        self.wall = r.integers(0, 140, (200, 400, 3), dtype=np.uint8)
        self.body = r.integers(30, 95, (80, 40, 3), dtype=np.uint8)
        self.body[:, :, 2] += 128
        self.other = self.body[:, :, ::-1]
        self.c = self.counter()
        self.frame = 0

    @staticmethod
    def counter(moving=True):
        pose = Mock()
        pose.predict_with_gender.side_effect = lambda crops: [(.94, .04, .02, .5)] * len(crops)
        return ScreenCounter(pose, None, .70, 10., 10, 2, (), (), moving_only=moving)

    def show(self, *people):
        im = self.wall.copy()
        rows = []
        self.frame += 1
        for key, x, body in people:
            im[60:140, x:x+40] = body
            rows.append((key, x, 60, x+40, 140))
        obs = self.c.observe(im, rows, self.frame, self.frame)
        self.assertEqual(sum(sum(v.values()) for v in self.c.motion.values()), self.c.counts['unknown'])
        self.assertEqual(sum(sum(v.values()) for v in self.c.breakdown.values()), self.c.counts['unknown'])
        if self.c.movement is not None:
            self.assertEqual(len(obs), self.c.visible(obs)['unknown'])
        return obs

    def walk(self, key, x, body=None):
        for i in range(6):
            self.show((key, x+i*4, self.body if body is None else body))

    def test_recovered_id_cannot_reappear_as_a_second_prediction(self):
        tracker = PeopleTracker(max_age=9)
        a, b = [10, 15, 40, 95, .9], [110, 15, 140, 95, .9]
        tracker.update([a])
        tracker.update([b])
        tracker.forget({1})
        self.assertEqual([t[0] for t in tracker.update([a, b])], [2, 3])

    def test_three_fragments_keep_first_time_and_count(self):
        self.walk(1, 50)
        self.show()
        self.show()
        self.walk(3, 82)
        self.walk(4, 106)
        self.assertEqual(self.c.counts['unknown'], 1)
        row, = self.c.finish()
        self.assertEqual((row[1], row[8]), (1, 'unknown'))
        self.assertLessEqual(row[0], 6)

    def test_different_clothes_same_location(self):
        self.walk(1, 50)
        self.walk(2, 74, self.other)
        self.assertEqual(len(self.c.finish()), 2)

    def test_simultaneous_tracks_with_identical_appearance(self):
        self.walk(1, 40)
        for i in range(5):
            self.show((1, 60+4*i, self.body), (2, 125+4*i, self.body))
        self.assertEqual(len(self.c.finish()), 2)

    def test_overlapping_in_time_before_new_count(self):
        self.walk(1, 40)
        self.show((1, 64, self.body), (2, 108, self.body))
        self.walk(2, 112)
        self.assertEqual(len(self.c.finish()), 2)

    def test_no_jump_between_distant_people(self):
        self.walk(1, 40)
        self.walk(2, 300)
        self.assertEqual(len(self.c.finish()), 2)

    def test_after_long_absence_or_exit_count_again(self):
        self.walk(1, 55)
        for _ in range(50):
            self.show()
        self.walk(2, 120)
        self.assertEqual(len(self.c.finish()), 2)
        self.c = self.counter()
        self.walk(1, 340)
        self.walk(2, 340)
        self.assertEqual(len(self.c.finish()), 2)

    def test_no_change_when_filter_disabled(self):
        self.c = self.counter(False)
        self.walk(1, 40)
        self.walk(2, 64)
        self.assertEqual(len(self.c.finish()), 2)

    def test_suddenly_clipped_box_can_recover_across_adjacent_frames(self):
        for i in range(13):
            x = 40 + 4*i
            im = self.wall.copy()
            im[120:, x:x+40] = self.body
            box = (1 if i <= 6 else 2, x, 170 if i == 6 else 120, x+40, 200)
            self.c.observe(im, [box], i, i)
        self.assertEqual(len(self.c.finish()), 1)

    def test_competing_matches_remain_separate(self):
        for i in range(6):
            self.show((1, 40+4*i, self.body), (2, 96+4*i, self.body))
        self.show()
        self.walk(3, 90)
        self.assertEqual(len(self.c.finish()), 3)

    def test_longer_gap_requires_visual_agreement(self):
        with patch("retail_head.embedding", side_effect=[
                np.array([1., 0.]) for _ in range(6)] + [np.array([0., 1.]) for _ in range(3)]):
            self.walk(1, 50)
            for _ in range(16):
                self.show()
            self.walk(2, 128)
        self.assertEqual(len(self.c.finish()), 2)

    def test_moving_sliver_on_bottom_border(self):
        for i in range(25):
            im = self.wall.copy()
            x = 20+i*3
            im[-16:, x:x+40] = self.body[:16]
            self.c.observe(im, [(1, x, 184, x+40, 200)], i, i)
        self.assertEqual(self.c.finish(), [])

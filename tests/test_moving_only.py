"""Motion is determined from the image and track together, before counting."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openpyxl import load_workbook

from batch_flow import run_batch
from presence import ScreenCounter
from reporting import merge_legacy, write_flow_report


class MovementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(118)
        self.background = rng.integers(15, 145, (192, 320, 3), dtype=np.uint8)
        self.body = rng.integers(30, 225, (80, 40, 3), dtype=np.uint8)
        self.pose = Mock()
        self.pose.predict_with_gender.side_effect = lambda crops: [(.95, .03, .02, .5)]*len(crops)

    def counter(self, moving=True, confirm=2, roi=(), omit=()):
        return ScreenCounter(self.pose, None, .70, 10., 5, confirm, roi, omit, moving_only=moving)

    def scene(self, x=60, y=51, dx=0, light=0):
        image = self.background.copy()
        image[y:y+80, x:x+40] = self.body
        image[20:100, 245:285] = self.body
        tracks = [(1, x+dx, y, x+40+dx, y+80), (2, 245, 20, 285, 100)]
        return image+light, tracks

    def test_horizontal_vertical_diagonal_and_stop(self):
        for sx, sy in [(3, 0), (0, -3), (2, 2), (-2, 0)]:
            with self.subTest(sx=sx, sy=sy):
                c = self.counter()
                for i, t in enumerate([0]*10 + list(range(12)) + [11]*6 + list(range(11, -1, -1))):
                    im, tracks = self.scene(60+sx*t, 51+sy*t)
                    obs = c.observe(im, tracks, i, i)
                    if i < 12:
                        self.assertEqual(obs, [])
                    if i > 19:
                        self.assertEqual([a[0] for a in obs], [1])
                        self.assertEqual(c.visible(obs)["unknown"], 1)
                        self.assertEqual(c.counts["unknown"], 1)
                self.assertEqual(sum(sum(v.values()) for v in c.breakdown.values()), 1)
                self.assertEqual(sum(sum(v.values()) for v in c.motion.values()), 1)
                self.assertEqual([e[1] for e in c.finish()], [1])

    def test_short_partial_entry_waits_for_an_unclipped_view_or_five_frames(self):
        for advance_inward in (False, True):
            c = self.counter()
            for i in range(6):
                y = 107 if advance_inward and i >= 3 else 112
                obs = c.observe(*self.scene(x=60+i*5, y=y), i, i)
                self.assertEqual(bool(obs), i >= (3 if advance_inward else 4))
            self.assertEqual(len(c.finish()), 1)

    def test_event_time_does_not_precede_motion(self):
        c = self.counter()
        first_seen = None
        for i in range(30):
            obs = c.observe(*self.scene(x=60 + max(0, i-20)*3), i, i)
            if obs and first_seen is None:
                first_seen = i
        event, = c.finish()
        self.assertGreater(event[0], 20)
        self.assertEqual(event[0], first_seen)

    def test_motion_does_not_require_gender(self):
        c = self.counter(confirm=6)
        for i in range(6):
            obs = c.observe(*self.scene(60+6*i), i, i)
            self.assertEqual(len(obs), int(i == 5))
        self.assertEqual(c.counts["unknown"], 1)
        self.assertEqual(len(c.finish()), 1)

    def test_stationary_drift_brightness_and_background_motion(self):
        c = self.counter()
        for i in range(19):
            im, tracks = self.scene(dx=i, light=10*(i%3))
            im[130:] = np.roll(im[130:], i*4, axis=1)
            c.observe(im, tracks, i, i)
        self.assertEqual(c.finish(), [])
        self.pose.predict_with_gender.assert_not_called()

    def test_camera_shift_is_not_pedestrian_motion(self):
        c = self.counter()
        for i in range(14):
            im, tracks = self.scene()
            tracks = [(k, x+2*i, y+i, r+2*i, b+i) for k, x, y, r, b in tracks]
            c.observe(np.roll(im, (i, 2*i), (0, 1)), tracks, i, i)
        self.assertEqual(c.finish(), [])

    def test_only_camera_jitter_and_one_jump(self):
        c = self.counter()
        for i, delta in enumerate([0, 0, 0, 0, 16, 16, 16, 16]):
            c.observe(*self.scene(x=60+delta), i, i)
        self.assertEqual(c.finish(), [])

    def test_tiny_motion_before_one_jump_does_not_count(self):
        c = self.counter()
        for i, delta in enumerate([0, 1, 1, 1, 12, 12]):
            c.observe(*self.scene(x=60+delta), i, i)
        self.assertEqual(c.finish(), [])

    def test_reacquired_track_uses_first_frame_after_gap(self):
        c = self.counter(confirm=6)
        for i, delta in enumerate([0, 5, 10, None, 0, 6, 12, 12, 12, 12]):
            if delta is None:
                c.observe(self.background, [], i, i)
            else:
                c.observe(*self.scene(x=60+delta), i, i)
        self.assertEqual([e[1] for e in c.finish()], [1])

    def test_gap_and_exclusion_cannot_prove_movement(self):
        excluded = [(95, 0), (130, 0), (130, 190), (95, 190)]
        c = self.counter(omit=excluded)
        for i, x in enumerate([60, 60, 64, 76, 80, 90, 99, 106, 115, 116, 116]):
            c.observe(*self.scene(x=x), i, i)
        self.assertEqual(c.finish(), [])
        c = self.counter()
        for i, x in [(1, 60), (2, 65), (4, 81), (5, 86)]:
            c.observe(*self.scene(x=x), i, i)
        self.assertEqual(c.finish(), [])

    def test_short_and_legacy_clips(self):
        for length in (1, 2):
            for allowed in (True, False):
                c = self.counter(moving=allowed)
                for i in range(length):
                    c.observe(*self.scene(x=60+12*i), i, i)
                self.assertEqual(len(c.finish(single_frame=length == 1)), 0 if allowed else 2)

    def test_batch_output_and_spreadsheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"sample.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 192))
            self.assertTrue(writer.isOpened())
            detections = []
            for i in range(20):
                im, tracks = self.scene(x=60+3*i)
                writer.write(im)
                detections.append(np.array([[*t[1:], .95] for t in tracks], np.float32))
            writer.release()
            det = Mock()
            with patch("flow.get_detector", return_value=det), patch("orientation.get_orientation", return_value=self.pose):
                det.detect.side_effect = detections
                result = run_batch([str(path)], count_mode="screen", classify=False, moving_only=True, workers=1)
            row, = result
            self.assertFalse(row.get("error"), row.get("error"))
            self.assertTrue(row["moving_only"])
            self.assertEqual((row["total_people"], row["unknown"], len(row["events"])), (1, 1, 1))
            out = Path(tmp)/"motion.xlsx"
            write_flow_report(result, out)
            book = load_workbook(out)
            try:
                self.assertIn("移动行人", book["汇总"]["A1"].value)
                self.assertEqual(book["出现明细"]["C3"].value, "移动行人")
                self.assertEqual(list(book["汇总"].values)[-1][5], 1)
                self.assertTrue(any("只计移动" in str(line) for line in book["统计说明"].values))
            finally:
                book.close()
            merged = Path(tmp)/"merged.xlsx"
            merge_legacy([out], merged)
            book = load_workbook(merged)
            try:
                self.assertIn("移动行人", book["汇总"]["A1"].value)
                self.assertEqual(list(book["汇总"].values)[-1][5], 1)
            finally:
                book.close()
            plain = Path(tmp)/"plain.xlsx"
            write_flow_report([dict(row, moving_only=False)], plain)
            with self.assertRaisesRegex(ValueError, "口径"):
                merge_legacy([plain, merged], Path(tmp)/"mixed.xlsx")
            with self.assertRaisesRegex(ValueError, "口径"):
                write_flow_report(result + [dict(row, video="other", moving_only=False)], out)

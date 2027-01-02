"""Synthetic camera evidence and in-memory inputs only. No external models or video."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openpyxl import load_workbook

from batch_flow import retime_results, run_batch
from flow import analyze_video
from presence import empty_breakdown, empty_motion


FRONT = (.93, .03, .02, .5)
SIDE = (.02, .9, .06, .5)
BACK = (.05, .02, .96, .5)
UNCERTAIN = (.48, .04, .49, .5)
MALE = ("male", .92)
FEMALE = ("female", .95)


def total(matrix):
    return sum(sum(group.values()) for group in matrix.values())


class VirtualCapture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0

    def get(self, field):
        return {cv2.CAP_PROP_FRAME_COUNT: len(self.frames), cv2.CAP_PROP_FPS: 6}[field]

    def isOpened(self):
        return True

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        self.index += 1
        return True, self.frames[self.index - 1].copy()

    def release(self):
        pass


class DirectionCounts(unittest.TestCase):
    def setUp(self):
        self.poses = {}
        self.genders = {}

    def fake_scene(self, people):
        """Each synthetic crop has a unique byte value encoding its two predictions."""
        frames, detections = [], []
        for i, poses in enumerate(people):
            frame = np.zeros((220, 340, 3), dtype=np.uint8)
            boxes = []
            for j, (x, y, pose, gender) in enumerate(poses):
                value = i * 8 + j + 1
                self.poses[value] = pose
                self.genders[value] = gender
                frame[y-32:y+32, x-17:x+17, :] = value
                boxes.append([x-17, y-32, x+17, y+32, .95])
            frames.append(frame)
            detections.append(np.asarray(boxes, dtype=np.float32))
        capture = VirtualCapture(frames)
        det, orient, attr = Mock(), Mock(), Mock()
        det.detect.side_effect = detections
        orient.predict_with_gender.side_effect = lambda crops: [self.poses[int(c[0,0,0])] for c in crops]
        attr.predict.side_effect = lambda crops: [self.genders[int(c[0,0,0])] for c in crops]
        for name, obj in (("flow.cv2.VideoCapture", capture), ("flow.get_detector", det),
                          ("orientation.get_orientation", orient), ("attributes.get_classifier", attr)):
            fake = patch(name, return_value=obj)
            fake.start()
            self.addCleanup(fake.stop)
        return attr

    def test_screen_pose_is_not_motion_and_rear_is_not_counted_twice(self):
        self.fake_scene([[(40, 70+dy, FRONT, MALE), (130, 150-dy, BACK, FEMALE),
                          (200, 122, SIDE, MALE), (276, 128, UNCERTAIN, FEMALE)]
                         for dy in (0,8,16,24,32)])
        previews = []
        opts = dict(count_mode="screen", workers=1, progress=previews.append)
        result = run_batch(["virtual.mp4"], **opts)[0]
        self.assertEqual(result["error"], "")
        self.assertEqual(result["screen_direction"], "down")
        self.assertEqual([result[k] for k in ("total_people","male","female","back","unknown")], [4,2,1,1,1])
        self.assertEqual([event[10:] for event in result["events"]],
                         [("front", "male", "forward"), ("back", "female", "reverse"),
                          ("side", "male", "unknown"), ("unknown", "unknown", "unknown")])
        self.assertEqual(result["breakdown"]["back"]["female"], 1)
        self.assertEqual(result["motion"]["reverse"]["female"], 1)
        self.assertEqual(result["motion"]["unknown"]["male"], 1)
        self.assertEqual(total(previews[0]["breakdown"]), 0)
        self.assertEqual(total(previews[0]["motion"]), 0)
        for data in previews:
            self.assertEqual(total(data["breakdown"]), data["total_people"])
            self.assertEqual(total(data["motion"]), data["total_people"])
            self.assertEqual(data["screen_direction"], "down")
        self.assertEqual(previews[-1]["motion"], result["motion"])
        previews[-1]["motion"]["forward"]["male"] = 98
        self.assertEqual(result["motion"]["forward"]["male"], 1)
        shifted = retime_results([result], datetime(2026, 12, 30, 7))[0]
        self.assertEqual(shifted["events"][1][10:], ("back", "female", "reverse"))
        shifted["breakdown"]["back"]["female"] = 102
        self.assertEqual(result["breakdown"]["back"]["female"], 1)

    def test_all_positive_axes_displacement_and_short_tracks(self):
        for axis, vector, result in (("down", (0,1), "forward"), ("up", (0,1), "reverse"),
                                     ("left", (1,0), "reverse"), ("right", (1,0), "forward"),
                                     ("left", (0,1), "unknown"), ("down", (1,0), "unknown")):
            with self.subTest(axis=axis, vector=vector):
                self.fake_scene([[(90 + vector[0]*k, 90 + vector[1]*k, BACK, MALE)] for k in (0,7,14,21)])
                row = analyze_video("virtual", count_mode="screen", classify=True, screen_direction=axis)
                self.assertEqual(row["events"][0][10:], ("back", "male", result))
                self.assertEqual(row["motion"][result]["male"], 1)
                self.assertEqual(row["screen_direction"], axis)
                self.assertEqual(row["total_crossings"], 0)

    def test_turns_jitter_and_short_observations_remain_undirected(self):
        for seq in ((0, 4, 1, 2), (0, 7, 14, 7, 0), (0, 20), (0,)):
            with self.subTest(seq=seq):
                self.fake_scene([[(100, 105+d, FRONT, FEMALE)] for d in seq])
                row = analyze_video("virtual", count_mode="screen", classify=True)
                self.assertEqual(row["motion"]["unknown"]["female"], 1)
                self.assertEqual(row["events"][0][12], "unknown")
                self.assertEqual(total(row["motion"]), 1)

    def test_reclassification_uses_last_location_even_if_best_frame_is_earlier(self):
        self.fake_scene([[(100, 105+d, p, FEMALE)] for d,p in
                         [(0, FRONT), (10, FRONT), (20, BACK), (10, BACK), (-2, BACK), (-15, BACK)]])
        activity = []
        with patch("flow.perf_counter", side_effect=range(100)):
            row = analyze_video("virtual", count_mode="screen", classify=True, activity=activity.append)
        self.assertEqual(activity[1]["breakdown"]["front"]["female"], 1)
        self.assertEqual(activity[2]["motion"]["forward"]["female"], 1)
        self.assertEqual(activity[-1]["breakdown"]["back"]["female"], 1)
        self.assertEqual(row["motion"]["reverse"]["female"], 1)
        self.assertEqual(row["events"][0][3], 3)
        self.assertEqual([row[k] for k in ("male","female","back","unknown")], [0,1,1,0])
        self.assertTrue(all(total(item["motion"]) == total(item["breakdown"]) == item["total_people"]
                            for item in activity))

    def test_gender_disabled_low_or_conflicting_is_not_forced(self):
        for enabled, pose, gender in ((False, BACK, MALE), (True, BACK, ("male", .56)),
                                      (True, (.04,.02,.96,.98), MALE)):
            with self.subTest(enabled=enabled, pose=pose, gender=gender):
                attr = self.fake_scene([[(100, 100+k, pose, gender)] for k in (0, 10, 20, 30)])
                row = analyze_video("virtual", count_mode="screen", classify=enabled)
                self.assertEqual(row["breakdown"]["back"]["unknown"], 1)
                self.assertEqual(row["motion"]["forward"]["unknown"], 1)
                self.assertEqual(row["events"][0][8], "back")
                self.assertEqual(row["events"][0][11], "unknown")
                self.assertEqual(attr.predict.called, enabled)

    def test_crossing_matrix_is_independent_of_screen_and_legacy_export(self):
        self.fake_scene([[(45, 75+k, FRONT, MALE), (120, 145-k, FRONT, FEMALE),
                          (190, 75+k, SIDE, ("unknown", 0.))]
                         for k in (0,10,20,30,40,50,60,70)])
        activity = []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "forward.xlsx"
            row = analyze_video("virtual", [(0,110),(339,110)], classify=True, output=path,
                                activity=activity.append)
            self.assertEqual(row["breakdown"], {
                "forward": dict(male=1, female=0, unknown=1),
                "reverse": dict(male=0, female=1, unknown=0),
            })
            self.assertEqual([row[k] for k in ("forward","reverse","total_people")], [2,1,3])
            self.assertEqual(row["motion"], {})
            self.assertTrue(all(len(event) == 10 for event in row["events"]))
            self.assertEqual(activity[-1]["breakdown"], row["breakdown"])
            self.assertEqual(total(activity[0]["breakdown"]), 0)
            wb = load_workbook(path, read_only=True, data_only=True)
            try:
                column_names, values = list(wb["客流汇总"].values)
                self.assertEqual(values[column_names.index("forward_unknown")], 1)
                self.assertEqual(values[column_names.index("reverse_female")], 1)
            finally:
                wb.close()

    def test_failure_does_not_keep_partial_tallies(self):
        self.fake_scene([])
        activity = []
        row = run_batch(["unreadable"], count_mode="screen", workers=1, screen_direction="left",
                        progress=activity.append)[0]
        self.assertTrue(row["error"])
        for item in [row, *activity]:
            self.assertEqual(item["motion"], empty_motion())
            self.assertEqual(item["breakdown"], empty_breakdown("screen"))
            self.assertEqual(item["screen_direction"], "left")
        with self.assertRaises(ValueError):
            run_batch(["bad"], count_mode="screen", screen_direction="top")


if __name__ == "__main__":
    unittest.main()

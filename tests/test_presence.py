"""Screen counts must be independent from crossing, facing and motion."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from batch_flow import run_batch
from flow import analyze_video
from presence import ScreenCounter, scale_regions, validate_regions

FRONT = (.94, .03, .02, .45)
SIDE = (.05, .87, .03, .4)
BACK = (.03, .01, .93, .97)


class ScreenTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.det = Mock()
        self.orientation = Mock()
        self.classifier = Mock()
        self.orientation.predict_with_gender.side_effect = lambda images: [FRONT] * len(images)
        self.classifier.predict.side_effect = lambda images: [("female", .92)] * len(images)
        for mod, target in (("flow.get_detector", self.det), ("orientation.get_orientation", self.orientation),
                            ("attributes.get_classifier", self.classifier)):
            fake = patch(mod, return_value=target)
            fake.start()
            self.addCleanup(fake.stop)
        self.box = [18, 10, 65, 102, .9]

    def clip(self, length=6, name="录像.avi", width=200, height=120):
        path = self.root / name
        video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (width, height))
        self.assertTrue(video.isOpened())
        for i in range(length):
            video.write(np.full((height, width, 3), 175+i, np.uint8))
        video.release()
        return path

    def process(self, boxes, classify=True, **options):
        self.det.detect.side_effect = [np.array(x, np.float32) for x in boxes]
        row = analyze_video(self.clip(len(boxes)), count_mode="screen", classify=classify, **options)
        self.assertEqual((row["forward"], row["reverse"], row["total_crossings"]), (0, 0, 0))
        self.assertEqual(row["total_people"], sum(row[k] for k in ("male","female","back","unknown")))
        self.assertEqual(row["total_people"], len(row["events"]))
        self.assertEqual(row["total_people"], len({e[2] for e in row["events"]}))
        self.assertTrue(all(e[1] == "screen" for e in row["events"]))
        return row

    def test_stationary_and_occluded_and_single_frame_tracks(self):
        paused = self.process([[self.box]]*4 + [[]]*2 + [[self.box]]*12,
                              line=[(0, 2)], anchor="foot")
        self.assertEqual((paused["female"], paused["anchor"], paused["line"]), (1, "center", ""))
        self.assertEqual(self.process([[self.box], [], []])["total_people"], 0)
        self.assertEqual(self.process([[self.box], [], [self.box]])["total_people"], 0)
        self.assertEqual(self.process([[self.box]])["female"], 1)
        self.assertEqual(self.process([[self.box],[],[],[],[],[],[self.box],[self.box]])["female"], 1)

    def test_live_count_drops_when_person_exits_but_ledger_remains(self):
        records = []
        row = self.process([[self.box]]*3 + [[]]*3, activity=records.append)
        self.assertEqual(row["total_people"], 1)
        self.assertEqual(records[-1]["total_people"], 1)
        self.assertEqual(sum(records[-1]["visible"].values()), 0)
        records.clear()
        self.process([[self.box]]*4, activity=records.append)
        self.assertEqual(records[-1]["visible"], dict(male=0, female=1, back=0, unknown=0))

    def test_all_four_disjoint_labels_are_independent_of_position(self):
        self.orientation.predict_with_gender.side_effect = lambda imgs: [BACK, BACK, FRONT, FRONT, SIDE, SIDE]
        self.classifier.predict.side_effect = lambda imgs: [("male", .93)]*2 + [("female", .89)]*2
        tiny = [180, 70, 190, 95, .93]
        row = self.process([[self.box,[76, 3, 122, 110, .86],[124, 5, 174, 114, .87],tiny]]*2)
        self.assertEqual([row[x] for x in ("male","female","back","unknown")], [1,1,1,1])
        self.assertEqual([e[8] for e in row["events"]], ["back", "male", "female", "unknown"])
        self.assertEqual(row["orientation_model"], "orientation.onnx")

    def test_back_only_and_no_gender_fallback_when_disabled(self):
        self.orientation.predict_with_gender.side_effect = lambda imgs: [BACK]*len(imgs)
        row = self.process([[self.box]]*4, classify=False)
        self.assertEqual(row["back"], 1)
        self.classifier.predict.assert_not_called()
        self.orientation.predict_with_gender.side_effect = lambda imgs: [(.8,.02,.05,.99)]*len(imgs)
        row = self.process([[self.box]]*3, classify=False)
        self.assertEqual(row["unknown"], 1)

    def test_weak_gender_can_be_backed_up_but_conflict_and_ambiguous_pose_abstain(self):
        self.orientation.predict_with_gender.side_effect = lambda imgs: [(.85,.1,.05,.94)]*len(imgs)
        self.classifier.predict.side_effect = lambda imgs: [("unknown", 0)]*len(imgs)
        self.assertEqual(self.process([[self.box]]*3)["female"], 1)
        self.assertEqual(self.process([[self.box]]*3, attribute_threshold=.96)["unknown"], 1)
        self.classifier.predict.side_effect = lambda imgs: [("male", .97)]*len(imgs)
        self.assertEqual(self.process([[self.box]]*3)["unknown"], 1)
        self.orientation.predict_with_gender.side_effect = lambda imgs: [(.57,.01,.52,.03)]*len(imgs)
        self.assertEqual(self.process([[self.box]]*3)["unknown"], 1)

    def test_reclassification_replaces_prior_vote_and_points_to_real_decoded_frame(self):
        scores = iter([BACK, BACK, FRONT, FRONT, FRONT, FRONT])
        self.orientation.predict_with_gender.side_effect = lambda imgs: [next(scores) for _ in imgs]
        # At 5 fps with stride 2, classification sees decoded frames 1,3,5,7,9,11.
        row = self.process([[self.box]]*11, start_time=datetime(2026, 12, 30, 23, 59, 59), skip_frames=2)
        self.assertEqual((row["female"], row["back"]), (1,0))
        self.assertEqual(row["events"][0][3:8], (5,.8,"2026-12-30 23:59:59.800",41.5,56.))

    def test_center_test_and_scaled_camera_exclusion_override(self):
        roi = [(0,0),(99,0),(99,59),(0,59)]
        ignore = [(0,0),(30,0),(30,35),(0,35)]
        a,b = self.clip(name="1.avi"),self.clip(name="2.avi")
        self.det.detect.return_value = np.array([self.box])
        notifications = []
        rows = run_batch([a,b], [], reference_size=(100,60), roi=roi, exclude_roi=ignore,
                         overrides={str(b):{"exclude_roi":[]}}, count_mode="screen", workers=1,
                         start_time=datetime(2026,12,30,23,59,59), progress=notifications.append)
        self.assertEqual([r["error"] for r in rows], ["",""])
        self.assertEqual([r["total_people"] for r in rows], [0,1])
        self.assertEqual(rows[1]["events"][0][5], "2026-12-31 00:00:00.200")
        self.assertEqual(rows[1]["exclude_roi"], "")
        self.assertTrue(rows[0]["exclude_roi"])
        self.assertTrue(any(i["state"]=="running" and i["total_people"] for i in notifications))
        for data in notifications:
            self.assertEqual(data["count_mode"],"screen")
            self.assertEqual(data["total_people"],sum(data[x] for x in ("male","female","back","unknown")))

    def test_no_double_count_on_reentry_and_bounded_storage(self):
        frame = np.zeros((150, 200, 3), np.uint8)
        roi = [(10,5),(80,5),(80,130),(10,130)]
        c = ScreenCounter(self.orientation, self.classifier, .7, 5, 3, 2, roi, [])
        for i in range(35):
            track = (1, *self.box[:4]) if i < 5 or i > 25 else (1,101,1,159,120)
            c.observe(frame,[track],i+1,i+1)
            self.assertEqual(sum(c.counts.values()), int(i>0))
            self.assertLessEqual(len(c.tracks[1].pending),2)
        for i in range(36,50):
            c.observe(frame,[],i,i)
        self.assertFalse(c.tracks)
        self.assertEqual(len(c.finish()),1)

    def test_bad_masks_rejected_but_empty_valid(self):
        self.assertEqual(validate_regions([],None), ((),()))
        with self.assertRaises(ValueError):
            validate_regions(None, [(1,2),(3,4)])
        with self.assertRaises(ValueError):
            validate_regions([(0,0),(3,3),(0,3),(3,0)])
        with self.assertRaises(ValueError):
            scale_regions(None, [(0,0),(59,9),(9,8)], (50,60), 50, 60)
        with self.assertRaises(ValueError):
            run_batch([self.clip()], count_mode="bad-mode")


if __name__ == "__main__":
    unittest.main()

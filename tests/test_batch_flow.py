import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from batch_flow import list_videos, run_batch, worker_count
from prepare_model import DEFAULT_MODEL


class BatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "商场 测试"
        self.root.mkdir()
        self.first = self.clip("2.avi", 12)
        self.second = self.clip("10.avi", 6, (240, 200))
        self.args = dict(root=self.root, line=[(0, 50), (119, 50)], reference_size=(120, 100),
                         classify=False, start_time=datetime(2026, 12, 30, 23, 59, 59))

    def clip(self, file, length, size=(120, 100)):
        target = self.root / file
        target.parent.mkdir(exist_ok=True)
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
        self.assertTrue(writer.isOpened())
        for i in range(length):
            writer.write(np.full((*size[::-1], 3), 20+i, dtype=np.uint8))
        writer.release()
        return target

    def test_discover_and_limit(self):
        third = self.clip("sub/2.avi", 2)
        (self.root / "x.xlsx").touch()
        self.assertEqual(list_videos(self.root), [self.first, self.second, third])
        self.assertEqual(list_videos(self.root, recursive=False), [self.first, self.second])
        self.assertEqual(worker_count(5, device="cuda"), 1)
        self.assertLessEqual(worker_count(2, 99), 2)
        with self.assertRaisesRegex(ValueError, "重复"):
            run_batch([self.first, self.first], **self.args)

    def test_crossing_with_vote_and_report_clock(self):
        observations = [32, 33, 36, 45, 54, 57, 64, 65, 65, 64, 62, 61]
        detector, classifier = Mock(), Mock()
        detector.detect.side_effect = [np.array([[10, y-25, 38, y+25, .9]]) for y in observations]
        classifier.predict.side_effect = lambda crops: [("female", .91)]*len(crops)
        self.args.update(classify=True, workers=1, anchor="center")
        with patch("flow.get_detector", return_value=detector), patch.dict(
                "sys.modules", {"attributes": Mock(get_classifier=Mock(return_value=classifier))}):
            row = run_batch([self.first], **self.args)[0]
        self.assertFalse(row["error"], row["error"])
        self.assertEqual((row["female"], row["male"], row["unknown"]), (1, 0, 0))
        self.assertEqual(row["events"][0][8:], ("female", .91))
        self.assertEqual(row["events"][0][5], "2026-12-30 23:59:59.500")
        classifier.predict.assert_called_once()

    def test_stop_flag(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            run_batch([self.first], stop=stop, **self.args)

    @unittest.skipUnless(DEFAULT_MODEL.is_file(), "requires bundled ONNX")
    def test_real_parallel_order_clock_overrides_failures_and_progress(self):
        third = self.clip("副机位/2.avi", 4)
        broken = self.root / "损坏.avi"
        broken.touch()
        events = []
        override = {str(third): dict(line=[(10, 90), (80, 20), (110, 90)], roi=[])}
        rows = run_batch([self.first, self.second, broken, third], progress=events.append,
                         workers=2, overrides=override, **self.args)
        self.assertEqual([row["video"] for row in rows], ["2.avi", "10.avi", "损坏.avi", "副机位/2.avi"])
        self.assertEqual([bool(row["error"]) for row in rows], [False, False, True, False])
        self.assertEqual(rows[1]["start_time"], "2026-12-31 00:00:00.200000")
        self.assertIsNone(rows[3]["start_time"])
        self.assertEqual(rows[1]["line"].split(",")[2], "239")
        self.assertEqual(rows[3]["line"], "10,90,80,20,110,90")
        self.assertEqual(rows[3]["decoded_frames"], 4)
        self.assertEqual(events[-1]["completed"], 4)
        self.assertTrue(any(e["preview"] is not None for e in events))
        self.assertEqual(sum(e["state"] == "error" for e in events), 1)

    @unittest.skipUnless(DEFAULT_MODEL.is_file(), "requires bundled ONNX")
    def test_parallel_cancel(self):
        stop = threading.Event()
        def notify(info):
            if info["preview"] is not None:
                stop.set()
        with self.assertRaises(InterruptedError):
            run_batch([self.first, self.second], progress=notify, stop=stop, workers=2, **self.args)

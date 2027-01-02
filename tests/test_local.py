import hashlib
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openpyxl import load_workbook

from detector import LIGHT_MODEL, decode, get_detector, letterbox
from flow import analyze_video
from prepare_model import specialize


class DetectorTests(unittest.TestCase):
    def test_rgb_letterbox_and_unpad(self):
        frame = np.full((90, 160, 3), (0, 127, 255), dtype=np.uint8)
        tensor, transform = letterbox(frame, 640, 640)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(transform, (0, 140, 4, 4))
        np.testing.assert_allclose(tensor[0, :, 150, 0], [1, 127/255, 0])
        output = np.array([[[320, 320, 160, 80, .8], [321, 320, 160, 80, .5],
                            [100, 100, 30, 30, .6]]], dtype=np.float32).transpose(0, 2, 1)
        boxes = decode(output, transform, frame.shape, .1)
        np.testing.assert_allclose(boxes, [[60, 35, 100, 55, .8]])

    def test_decoded_filters_classes_and_clips(self):
        pred = np.array([[[-1, 1, 50, 52, .7, 0], [0, 3, 20, 20, .8, 1],
                          [0, 5, 8, 9, .01, 0]]], dtype=np.float32)
        boxes = decode(pred, (0, 0, 1, 1), (40, 60), .1)
        np.testing.assert_allclose(boxes, [[0, 1, 50, 40, .7]])

    def test_raw_coco_only_uses_person(self):
        raw = np.zeros((1, 84, 100), dtype=np.float32)
        raw[:, :4, :2] = 5
        raw[0, 5, 0] = .95
        self.assertEqual(decode(raw, (0, 0, 1, 1), (10, 10), .2).shape, (0, 5))

    def test_missing_model_and_wrong_source(self):
        with self.assertRaises(FileNotFoundError):
            get_detector("not-a-real-model.onnx")
        with self.assertRaisesRegex(ValueError, "校验"):
            specialize(b"not an ONNX model")

    @unittest.skipUnless(LIGHT_MODEL.is_file(), "run prepare_model.py for inference smoke test")
    def test_offline_model_on_blank_frame(self):
        self.assertEqual(hashlib.sha256(LIGHT_MODEL.read_bytes()).hexdigest(),
                         "4eb55e8fe99fd1ead09b3a219c1154813a672e263ffc911632317d0506c03b0c")
        model = get_detector(LIGHT_MODEL)
        self.assertIs(model, get_detector(LIGHT_MODEL))
        self.assertEqual(model.detect(np.zeros((360, 640, 3), np.uint8), .1).shape, (0, 5))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.video = self.path / "门店.avi"
        self.output = self.path / "表格.xlsx"
        self.line = (0, 50, 119, 50)
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 100))
        self.assertTrue(writer.isOpened())
        for _ in range(12):
            writer.write(np.zeros((100, 120, 3), dtype=np.uint8))
        writer.release()

    def run_video(self, positions, **options):
        detector = Mock()
        detector.detect.side_effect = [
            np.array([[10, y-15, 30, y+15, .8]], dtype=np.float32)
            for y in positions
        ]
        with patch("flow.get_detector", return_value=detector):
            return analyze_video(self.video, self.line, output=self.output, **options)

    def test_round_trip_export_and_independent_runs(self):
        for _ in range(2):
            row = self.run_video([40, 42, 46, 50, 56, 58, 54, 50, 42, 40, 42, 43],
                                 start_time=datetime(2026, 4, 4), video_key="=1+1")
            self.assertEqual((row["forward"], row["reverse"], row["total_crossings"]), (1, 1, 2))
            self.assertEqual(row["events"][0][3:6], (6, 0.5, "2026-04-04 00:00:00.500"))
        book = load_workbook(self.output)
        self.addCleanup(book.close)
        self.assertEqual(book.sheetnames, ["客流汇总", "过线明细"])
        self.assertEqual(book.worksheets[1].max_row, 3)
        self.assertEqual(book.worksheets[0]["A2"].data_type, "s")

    def test_stride_uses_original_timestamps(self):
        row = self.run_video([30, 31, 36, 40, 42, 40], skip_frames=2, anchor="foot")
        self.assertEqual((row["processed_frames"], row["decoded_frames"]), (6, 12))
        self.assertEqual(row["events"][0][3:5], (9, .8))

    def test_cancel_does_not_replace_report(self):
        stop = threading.Event()
        self.output.write_bytes(b"previous")
        with self.assertRaises(InterruptedError):
            self.run_video([40], stop=stop, progress=lambda *args: stop.set())
        self.assertEqual(self.output.read_bytes(), b"previous")

    def test_invalid_line_is_not_a_zero_count(self):
        self.line = (0, 1000, 2, 3)
        with self.assertRaisesRegex(ValueError, "超出"):
            self.run_video([])
        self.assertFalse(self.output.exists())

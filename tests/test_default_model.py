"""Keep the inference, pre-annotation and training defaults distinct."""
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import detector
import learning_ui
import local_app
import prepare_model
import quick_training
import storage
import train_local
import video_dataset
from flow import analyze_video
from training_ui import Training


class DefaultModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(storage, "DATA_ROOT", self.tmp / "Flow26Data"))
        self.enterContext(patch.object(local_app, "ACTIVE_MODEL", storage.settings_dir() / "active.json"))

    def desktop(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        return local_app.App(root)

    def test_inference_and_training_use_different_bases(self):
        self.assertEqual(detector.DEFAULT_MODEL.name, "yolo26s.onnx")
        self.assertEqual(quick_training.DEFAULT_MODEL, detector.DEFAULT_MODEL)
        self.assertEqual(prepare_model.DEFAULT_MODEL, detector.LIGHT_MODEL)
        self.assertEqual(detector.LIGHT_MODEL.name, "flow26n-person.onnx")
        self.assertEqual(train_local.BASE.name, "yolo26n.pt")

    def test_default_and_lightweight_remain_distinct_in_learning_center(self):
        app = self.desktop()
        with patch.object(learning_ui.LearningCenter, "poll"):
            center = learning_ui.open_learning(app)
        self.assertEqual(app.current_model.cget("text"), "YOLO26s")
        self.assertIn("YOLO26s", app.model.cget("text"))
        self.assertIn("YOLO26s", center.active.cget("text"))
        self.assertEqual(center.candidate, detector.LIGHT_MODEL)
        self.assertIn("YOLO26n", center.models_box.get())
        app.use_model(str(detector.LIGHT_MODEL), remember=False)
        center.refresh()
        self.assertEqual(app.current_model.cget("text"), "YOLO26n")
        self.assertIn("YOLO26n", center.active.cget("text"))
        self.assertEqual(center.candidate, detector.DEFAULT_MODEL)
        center.close()

    def test_saved_selection_is_kept_until_explicit_reset(self):
        chosen = self.tmp / "custom.onnx"
        chosen.touch()
        local_app.remember_model(chosen)
        app = self.desktop()
        self.assertEqual(app.weights, str(chosen))
        self.assertEqual(app.current_model.cget("text"), chosen.name)
        self.assertEqual(local_app.previous_model(), (True, None))
        app.reset_model()
        self.assertIsNone(local_app.last_model())
        self.assertEqual(local_app.previous_model(), (True, str(chosen)))
        self.assertEqual(app.current_model.cget("text"), "YOLO26s")
        with patch.object(Training, "start"), patch.object(Training, "log") as log:
            Training(tk.Toplevel(app.root), app.use_model, app.weights)
            self.assertIn("预标注模型 · YOLO26s", log.call_args.args[0])

    @unittest.skipUnless(detector.DEFAULT_MODEL.is_file(), "requires bundled YOLO26s")
    def test_real_default_detection_and_preannotation(self):
        model = detector.get_detector()
        self.assertIs(model, detector.get_detector(detector.DEFAULT_MODEL))
        self.assertEqual(model.session.get_outputs()[0].shape, [1, 84, 8400])
        clip = self.tmp / "sample.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
        self.assertTrue(writer.isOpened())
        writer.write(np.zeros((120, 160, 3), np.uint8))
        writer.release()
        with patch.object(model, "detect", wraps=model.detect) as detect:
            row = analyze_video(clip, line=[(0, 60), (159, 60)])
            self.assertEqual(row["model"], "yolo26s.onnx")
            self.assertEqual(detect.call_count, 1)
            video_dataset.extract_videos(self.tmp, [clip], limit=1)
            self.assertEqual(detect.call_count, 2)

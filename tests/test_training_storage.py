"""Desktop training writes only to managed projects, even while importing older material."""

import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from queue import Queue
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np

import attributes_ui
import quick_ui
import storage
from training_ui import Training, choose_local_project, named_project, run_task


class TrainingStorageTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data = root / "安装目录" / "Flow26Data"
        self.enterContext(patch.object(storage, "DATA_ROOT", self.data))
        self.enterContext(patch.dict("os.environ", LOCALAPPDATA=str(root / "旧用户目录")))
        self.source = root / "录像"
        self.source.mkdir()
        self.enterContext(chdir(self.source))
        self.default = self.data / "Training" / "Default"

    def task(self, name, project, **options):
        queue = Queue()
        run_task(name, project, options, Event(), queue)
        return {k: v for k, v in queue.queue}

    def test_default_and_named_projects_stay_under_installation(self):
        self.assertEqual(quick_ui.project_home(), self.default)
        self.assertEqual(attributes_ui.training_project(), self.default)
        self.assertEqual(self.task("open", self.default)["samples"], [])
        project = named_project("门店 1")
        self.assertEqual(project, self.data / "Training" / "门店 1")
        self.assertEqual(named_project(project.name), project)
        with patch("training_ui._ProjectDialog") as dialog:
            dialog.return_value.result = project
            parent = Mock()
            self.assertEqual(choose_local_project(parent, self.default), project)
            dialog.assert_called_once_with(parent, "Default", ["Default", "门店 1"])
        self.assertFalse(storage.legacy_project().exists())
        self.assertEqual(list(self.source.iterdir()), [])

    def test_path_names_and_external_projects_are_rejected_before_writing(self):
        for name in ("", " ", "..", ".", "sub/path", r"sub\\path", r"D:\录像", "CON", "nul.txt", "abc.", "a:b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                named_project(name)
        with patch("train_local.train_project") as detector, patch("attributes.train_attributes") as classifier:
            for kind in ("train", "attributes", "extract", "folder", "open", "history"):
                self.assertIn("error", self.task(kind, self.source))
            detector.assert_not_called()
            classifier.assert_not_called()
        with patch("attributes_ui.messagebox.showerror") as fail:
            self.assertIsNone(attributes_ui.open_attributes(Mock(), self.source))
            fail.assert_called_once()
        self.assertEqual(list(self.source.iterdir()), [])

    def test_video_source_and_project_are_separate(self):
        video = self.source / "录像.avi"
        video.write_bytes(b"synthetic clip")
        panel = Mock(project=None, weights=None)
        panel.limit.get.return_value = "2"
        with patch("training_ui.filedialog.askopenfilenames", return_value=(str(video),)), \
                patch("training_ui.filedialog.askdirectory") as picker:
            Training.import_videos(panel)
            picker.assert_not_called()
        args, options = panel.start.call_args
        self.assertEqual(args, ("extract", self.default))
        frame = np.full((96, 96, 3), 145, np.uint8)
        with patch("video_dataset.cv2.VideoCapture") as capture, patch("video_dataset.get_detector") as model, \
                patch("attributes.get_classifier", return_value=None):
            capture.return_value.get.return_value = 25.0
            capture.return_value.grab.side_effect = [True, False, True]
            capture.return_value.retrieve.return_value = True, frame
            model.return_value.detect.return_value = []
            result = self.task(*args, **options)
        self.assertNotIn("error", result)
        row, = result["samples"]
        self.assertEqual(Path(row["image"]).parent, self.default / "samples")
        self.assertEqual(self.task("open", self.default)["samples"], [row])
        self.assertEqual(list(self.source.iterdir()), [video])
        self.assertEqual(video.read_bytes(), b"synthetic clip")

    def test_redirected_history_cannot_be_imported_as_reviewed_labels(self):
        old = storage.legacy_project()
        old.mkdir(parents=True)
        try:
            (old / "samples").symlink_to(self.source, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Directory links unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "链接"):
            quick_ui.merge_history(self.default, old, lambda line: None, Event())
        self.assertEqual(list(self.source.iterdir()), [])

    def test_merge_copies_labels_and_photos_once_and_never_writes_to_old_project(self):
        old = storage.legacy_project()
        samples, photos = old / "samples", old / "attribute_photos" / "female"
        samples.mkdir(parents=True)
        photos.mkdir(parents=True)
        key = "a" * 24 + "_000000001"
        annotation = dict(id=key, frame=1, width=60, height=90, boxes=[[5, 5, 48, 88]],
                          attributes=["male"], video="旧录像.mp4", reviewed=True)
        (samples / f"{key}.json").write_text(json.dumps(annotation), encoding="utf-8")
        for file, value in ((samples / f"{key}.jpg", 50), (photos / "照片.jpg", 100)):
            file.write_bytes(cv2.imencode(".jpg", np.full((90, 60, 3), value, np.uint8))[1].tobytes())

        def snapshot():
            return {file: (file.stat().st_mtime_ns, file.read_bytes() if file.is_file() else None)
                    for file in old.rglob("*")}

        before = snapshot()
        panel = Mock(project=self.default)
        with patch("training_ui.filedialog.askdirectory", return_value=str(old)) as picker:
            Training.import_old(panel)
            self.assertEqual(picker.call_args.kwargs["initialdir"], str(old))
        args, options = panel.start.call_args
        self.assertEqual(args, ("history", self.default))
        result = self.task(*args, **options)
        self.assertNotIn("error", result)
        row, = result["samples"]
        self.assertTrue(row["reviewed"])
        self.assertEqual(row["attributes"], ["male"])
        self.assertEqual(Path(row["image"]).parent, self.default / "samples")
        quick_ui.merge_history(self.default, samples, lambda line: None, Event())
        self.assertEqual(len(list((self.default / "attribute_photos" / "female").glob("*.jpg"))), 1)
        self.assertEqual(len(list((self.default / "samples").glob("*.json"))), 1)
        self.assertEqual(before, snapshot())
        self.assertEqual(list(self.source.iterdir()), [])

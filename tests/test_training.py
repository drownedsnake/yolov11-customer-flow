import runpy
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import local_app
import train_local
from video_dataset import build_dataset

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_selection_survives_restart_and_reset(self):
        path = self.path / "本地导出" / "best.onnx"
        path.parent.mkdir()
        path.touch()
        with patch.object(local_app, "ACTIVE_MODEL", self.path / "models" / "active.json"):
            local_app.remember_model(path)
            self.assertEqual(local_app.last_model(), str(path.resolve()))
            path.unlink()
            self.assertIsNone(local_app.last_model())
            path.touch()
            local_app.remember_model(None)
            self.assertIsNone(local_app.last_model())

    def test_parent_does_not_close_while_training(self):
        app = Mock()
        local_app.App.close(app)
        app.root.training_window.lift.assert_called_once()
        app.root.destroy.assert_not_called()

    def test_pretrained_file_integrity_before_loading(self):
        file = self.path / "yolo26n.pt"
        with patch.object(train_local, "BASE", file):
            with self.assertRaises(FileNotFoundError):
                train_local.check_base()
            file.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                train_local.check_base()

    def test_reject_invalid_options_and_cancel(self):
        for key, bad in (("device", "gpu"), ("batch", 0), ("imgsz", 161), ("epochs", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                train_local.train_project(self.path, **{key: bad})
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            train_local.train_project(self.path, stop=stop)

    def test_empty_project_is_not_a_model(self):
        (self.path / "samples").mkdir()
        with patch.object(train_local, "check_base"), patch("subprocess.Popen") as child:
            with self.assertRaisesRegex(ValueError, "至少"):
                train_local.train_project(self.path)
            child.assert_not_called()
        self.assertEqual(list((self.path / "training").iterdir()), [])

    def test_failed_download_is_never_published(self):
        base = self.path / "yolo26n.pt"
        with patch.object(train_local, "BASE", base), patch.object(train_local, "urlopen") as request:
            request.return_value.__enter__.return_value.read.return_value = b"partial weights"
            with self.assertRaises(ValueError):
                train_local.check_base(download=True)
            self.assertFalse(base.exists())

    def test_different_clip_durations(self):
        assign = runpy.run_path(str(ROOT / "multi-process.py"))["apply_timeline"]
        rows = [dict(video_seconds=duration, events=[("v", "forward", 1, 2, .125, None, 0, 0)])
                for duration in (1.5, 25, 90)]
        assign(rows, datetime(2026, 12, 25, 23, 59, 50))
        self.assertEqual(rows[2]["events"][0][5], "2026-12-26 00:00:16.625")
        assign(rows, datetime(2026, 12, 25, 8), 3)
        self.assertEqual(rows[1]["start_time"], "2026-12-25 08:03:00")

    def test_unreviewed_samples_not_used_by_default(self):
        with patch("video_dataset.list_samples", return_value=[{"reviewed": False}] * 6):
            with self.assertRaisesRegex(ValueError, "至少"):
                build_dataset(self.path, self.path / "export")
        self.assertFalse((self.path / "export").exists())

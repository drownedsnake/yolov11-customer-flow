"""Check the learning center's decisions without opening Tk windows."""
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import learning_ui as learning
import storage
from training_state import digest


class LearningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.enterContext(patch.object(storage, "DATA_ROOT", root))
        self.batch = storage.training_project() / "training" / "20270102-171212"
        images = self.batch / "dataset/images/val"
        images.mkdir(parents=True)
        (images / "frame.jpg").write_bytes(b"test")
        self.config = self.batch / "config.json"
        self.config.write_text('{"include_unreviewed":false}')
        self.old = root / "current.onnx"
        self.old.write_bytes(b"before")
        self.new = self.batch / "run/weights/best.onnx"
        self.new.parent.mkdir(parents=True)
        self.new.write_bytes(b"after")
        self.marker = self.batch / "quick_candidate.json"
        self.marker.write_text(json.dumps({"sha256": digest(self.new)}))
        self.approval = dict(activate=True, old_sha256=digest(self.old), new_sha256=digest(self.new),
                             hard_cases=[{"image": "frame.jpg", "new_fn": 1, "new_fp": 0}])
        self.stop = Event()

    def test_discovery_requires_reviewed_batch_and_detector_export(self):
        self.assertEqual(learning.catalog(), ([self.batch], [*learning.BUILTINS, self.new]))
        self.marker.unlink()
        self.assertEqual(learning.catalog(), ([self.batch], list(learning.BUILTINS)))
        for content in ('{"include_unreviewed":true}', '{}', 'bad'):
            self.config.write_text(content)
            self.assertEqual(learning.catalog(), ([], list(learning.BUILTINS)))

    def test_history_keeps_training_log_and_independent_comparisons(self):
        original = self.batch / "quick_validation.json"
        original.write_text('{"activate":false}')
        with patch.object(learning.quick, "check_detector", return_value=self.approval) as check:
            detail, log = learning.compare_pair(self.batch, self.old, self.new, None, self.stop)
        check.assert_called_once_with(dataset=self.batch / "dataset", model=self.new, weights=self.old,
                                     stop=self.stop, progress=None)
        self.assertEqual(learning.history(self.batch), [original, log])
        self.assertEqual(learning.record(original), {"activate": False})
        self.assertEqual(learning.record(log), detail)
        self.assertEqual(detail["hard_cases"][0]["new_fn"], 1)

    def test_cancel_does_not_publish_partial_comparison(self):
        def cancel(**kwargs):
            kwargs["stop"].set()
            return self.approval
        with patch.object(learning.quick, "check_detector", side_effect=cancel), self.assertRaises(InterruptedError):
            learning.compare_pair(self.batch, self.old, self.new, None, self.stop)
        self.assertEqual(learning.history(self.batch), [])

    @patch.object(learning, "get_detector")
    def test_activation_requires_live_approval_and_identical_models(self, load):
        for verdict in (None, {"activate": False}, dict(self.approval, old_sha256="wrong"),
                        dict(self.approval, new_sha256="wrong")):
            with self.assertRaises(ValueError):
                learning.ready_to_use(self.old, self.new, verdict, self.stop)
        load.assert_not_called()
        marker = learning.ready_to_use(self.old, self.new, self.approval, self.stop)
        self.assertEqual(marker, self.marker)
        self.assertTrue(marker.is_file())
        load.assert_called_once_with(self.new)
        self.new.write_bytes(b"different")
        with self.assertRaises(ValueError):
            learning.ready_to_use(self.old, self.new, self.approval, self.stop)

    @patch.object(learning, "get_detector")
    def test_non_detector_path_cannot_be_activated(self, load):
        other = self.batch / "attribute.onnx"
        other.write_bytes(self.new.read_bytes())
        with self.assertRaises(ValueError):
            learning.ready_to_use(self.old, other, self.approval, self.stop)
        load.assert_not_called()

    @patch.object(learning, "get_detector")
    def test_builtin_switch_checks_load_and_file_change(self, load):
        with patch.object(learning, "BUILTINS", {self.new: "test detector"}):
            self.assertIsNone(learning.ready_to_use(self.old, self.new, None, self.stop))
            load.side_effect = lambda p: p.write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                learning.ready_to_use(self.old, self.new, None, self.stop)

    def test_unavailable_metrics_do_not_look_like_zeros(self):
        self.assertEqual(learning.metric_values({"old_recall": .125, "old_fp": 0}, "old"),
                         ["—", "12.5%", "—", "—", "0", "—"])

"""Audit decisions on local holdouts, including a real ONNX Runtime comparison."""
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import quick_training as quick


HIT = [(25, 25, 75, 75, .9)]
MISS = [(0, 0, 20, 20, .7)]


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.old, self.new = self.root / "old.onnx", self.root / "new.onnx"
        self.old.write_bytes(b"old")
        self.new.write_bytes(b"new")
        self.dataset = self.root / "dataset"
        self.labels = self.dataset / "labels/val"
        self.images = self.dataset / "images/val"
        self.labels.mkdir(parents=True)
        self.images.mkdir(parents=True)
        self.config = self.root / "config.json"
        self.config.write_text('{"include_unreviewed":false,"val_images":4}')
        for n in range(4):
            image = np.full((100, 100, 3), n * 20, np.uint8)
            (self.images / f"{n}.jpg").write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
            (self.labels / f"{n}.txt").write_text("0 .5 .5 .5 .5" if n < 3 else "")

    def compare(self, **kwargs):
        return quick.check_detector(self.new, self.old, dataset=self.dataset, **kwargs)

    def mock_pair(self, old, new):
        detectors = [Mock(), Mock()]
        for detector, predictions in zip(detectors, (old, new)):
            detector.detect.side_effect = predictions
        self.enterContext(patch.object(quick, "get_detector", side_effect=detectors))
        return detectors

    def test_real_onnx_session_counts_negative_frames_and_saves_relative_hard_cases(self):
        import onnx
        from onnx import TensorProto, helper

        def write(path, n):
            # A real ONNX constant detector, not an accuracy test of YOLO weights.
            values = [25., 25., 75., 75., .9, 0.] * n
            tensor = helper.make_tensor("predictions", TensorProto.FLOAT, [1, n, 6], values)
            node = helper.make_node("Constant", [], ["boxes"], value=tensor)
            graph = helper.make_graph(
                [node], "test", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 100, 100])],
                [helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, n, 6])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
            onnx.save(model, path)

        write(self.old, 2)
        write(self.new, 1)
        result = self.compare()
        self.assertTrue(result["activate"])
        self.assertEqual(result["old_mae"], 1.25)
        self.assertEqual(result["new_mae"], .25)
        self.assertEqual(result["old_precision"], .375)
        self.assertEqual(result["new_precision"], .75)
        self.assertEqual(result["new_recall"], 1.)
        self.assertEqual(result["new_tp"], 3)
        self.assertEqual(result["new_fp"], 1)
        self.assertEqual(result["new_fn"], 0)
        self.assertEqual(result["old_sha256"], quick.digest(self.old))
        self.assertEqual(result["new_sha256"], quick.digest(self.new))
        self.assertEqual(result["hard_cases"][0]["image"], "images/val/3.jpg")
        self.assertEqual(result["hard_cases"][0]["truth"], 0)
        self.assertEqual(result["hard_cases"][0]["new_fp"], 1)
        self.assertLessEqual(result["old_seconds"] + result["new_seconds"], result["seconds"])
        self.assertNotIn(str(self.root), json.dumps(result, allow_nan=False))
        self.assertEqual(result["dataset_sha256"], self.compare()["dataset_sha256"])

    def test_same_metrics_do_not_switch_and_misses_rank_first(self):
        pair = self.mock_pair([HIT, [], HIT, MISS], [HIT, [], HIT, MISS])
        result = self.compare()
        self.assertFalse(result["activate"])
        self.assertEqual(result["hard_cases"][0]["image"], "images/val/1.jpg")
        self.assertEqual(result["hard_cases"][0]["new_fn"], 1)
        for detector in pair:
            self.assertEqual([call.args[1] for call in detector.detect.call_args_list], [.25]*4)

    def test_higher_f1_and_recall_but_higher_count_error(self):
        self.mock_pair([MISS, MISS, HIT, []], [HIT, HIT, HIT, MISS])
        result = self.compare()
        for metric in ("f1", "recall", "mae"):
            self.assertGreater(result["new_" + metric], result["old_" + metric])
        self.assertFalse(result["activate"])

    def test_duplicate_model_skipped_before_inference(self):
        shutil.copyfile(self.old, self.new)
        with patch.object(quick, "get_detector") as loader:
            result = self.compare()
        self.assertFalse(result["activate"])
        self.assertIsNone(result["new_mae"])
        self.assertIn("相同", result["message"])
        loader.assert_not_called()

    def test_missing_or_unreviewed_metadata_prevents_promotion(self):
        self.config.unlink()
        with patch.object(quick, "get_detector") as loader:
            self.assertFalse(self.compare()["activate"])
            self.config.write_text('{"include_unreviewed":true}')
            self.assertFalse(self.compare()["activate"])
        loader.assert_not_called()

    def test_duplicate_images_and_training_overlap_rejected(self):
        train = self.dataset / "images/train"
        train.mkdir()
        shutil.copy(self.images / "2.jpg", train / "dup.jpg")
        with self.assertRaisesRegex(ValueError, "相同画面"):
            self.compare()
        shutil.copy(self.images / "0.jpg", self.images / "1.jpg")
        with self.assertRaisesRegex(ValueError, "重复画面"):
            self.compare()

    def test_previous_run_with_a_different_split_cannot_leak_validation_frames(self):
        other = self.root / "earlier"
        train = other / "dataset/images/train"
        train.mkdir(parents=True)
        shutil.copy(self.images / "1.jpg", train / "seen.jpg")
        (other / "config.json").write_text('{"include_unreviewed":false,"val_images":5,"train_images":1}')
        self.old = other / "run/weights/best.onnx"
        self.old.parent.mkdir(parents=True)
        self.old.write_bytes(b"active")
        with self.assertRaisesRegex(ValueError, "相同画面"):
            self.compare()

    def test_bad_labels_and_missing_images_rejected(self):
        for row in ("0 nan .5 .5 .5", "1 .5 .5 .5 .5", "0 .5 .5 0 .5", "0 .99 .5 .5 .5", "0 .5 .5"):
            (self.labels / "1.txt").write_text(row)
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "1.txt"):
                self.compare()
        (self.labels / "1.txt").write_text("0 .5 .5 .5 .5")
        (self.images / "3.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "数量"):
            self.compare()

    def test_cancellation_and_active_model_mutation_abort(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            self.compare(stop=stop)
        self.mock_pair([HIT]*4, [HIT]*4)
        with self.assertRaisesRegex(ValueError, "发生变化"):
            self.compare(progress=lambda _: self.old.write_bytes(b"changed"))


if __name__ == "__main__":
    unittest.main()

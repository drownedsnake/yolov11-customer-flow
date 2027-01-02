"""Regressions for label provenance, merges, and safe checkpoint reuse."""

import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from dataset_import import import_dataset
from training_state import choose_checkpoint, digest, latest_checkpoint, stage_checkpoint
from video_dataset import attribute_suggestions, build_dataset, list_samples, save_labels, suggest_existing


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.old = self.root / "原项目"
        self.project = self.root / "新项目"
        self.yolo = self.root / "检测数据"

    def sample(self, project, number=1, label=None, reviewed=True, level=31):
        folder = project / "samples"
        folder.mkdir(parents=True, exist_ok=True)
        key = f"{'1'*24}_{number:09d}"
        image = np.full((100, 60, 3), level, np.uint8)
        row = dict(id=key, video="门店-01.mp4", frame=number, width=60, height=100,
                   boxes=[[15, 10, 45, 90]], reviewed=reviewed)
        if label:
            row["attributes"] = [label]
        (folder / f"{key}.jpg").write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
        (folder / f"{key}.json").write_text(json.dumps(row))
        return key

    def yolo_file(self, text, config="names: [male, female, car]", layout="train/images"):
        images = self.yolo / layout
        labels = self.yolo / layout.replace("images", "labels")
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        (self.yolo / "data.yaml").write_text(config, encoding="utf8")
        image = np.full((100, 60, 3), 31, np.uint8)
        (images / "图.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
        if text is not None:
            (labels / "图.txt").write_text(text)

    def test_adopt_hints_explicitly_then_edit_boxes(self):
        key = self.sample(self.project)
        model = Mock()
        model.predict.return_value = [("female", .94)]
        with patch("attributes.get_classifier", return_value=model):
            sample, = suggest_existing(self.project)
        self.assertEqual(sample["attribute_hints"], ["female"])
        self.assertEqual(sample["attributes"], ["unknown"])
        unchanged = save_labels(self.project, key, sample["boxes"])
        self.assertEqual(unchanged["attributes"], ["unknown"])
        changed = save_labels(self.project, key, sample["boxes"], sample["attribute_hints"])
        self.assertEqual(changed["attributes"], ["female"])
        different = save_labels(self.project, key, [[0, 0, 30, 80]])
        self.assertEqual(different["attributes"], ["unknown"])
        for attrs in ([], ["invalid"], ["male", "female"]):
            with self.assertRaises(ValueError):
                save_labels(self.project, key, sample["boxes"], attrs)
        self.assertEqual(list_samples(self.project), [different])

    def test_suggestions_batched_and_low_confidence_unknown(self):
        model = Mock()
        model.predict.side_effect = lambda batch: [("male", .4)] + [("female", .9)] * (len(batch)-1)
        boxes = [[i*60+5, 5, i*60+55, 95] for i in range(34)]
        tags = attribute_suggestions(np.zeros((100, 60*34, 3), np.uint8), boxes, model)
        self.assertEqual(model.predict.call_count, 2)
        self.assertEqual(tags.count("female"), 32)
        self.assertEqual(tags.count("unknown"), 2)

    def test_project_merge_is_idempotent_without_overwriting_conflicts(self):
        self.sample(self.project)
        self.sample(self.old, label="male")
        self.sample(self.old, 2, label="female", level=99)
        import_dataset(self.project, self.old)
        result = import_dataset(self.project, self.old / "samples")
        self.assertEqual([r["attributes"] for r in result], [["male"], ["female"]])
        self.sample(self.old, label="female")
        messages = []
        self.assertEqual(import_dataset(self.project, self.old, messages.append), result)
        self.assertTrue(any("冲突" in m for m in messages))
        self.sample(self.old, label="female", level=54)
        self.assertEqual(import_dataset(self.project, self.old), result)
        self.assertEqual(list_samples(self.old)[0]["attributes"], ["female"])

    def test_duplicate_camera_frame_different_id(self):
        self.sample(self.project, reviewed=False)
        self.sample(self.old, 7, label="male")
        row, = import_dataset(self.project, self.old)
        self.assertTrue(row["reviewed"])
        self.assertEqual(row["frame"], 1)
        self.assertEqual(row["attributes"], ["male"])

    def test_import_yolo_named_classes_with_nonhuman_rows(self):
        self.yolo_file("1 0.5 0.5 0.5 0.8\n2 0.1 0.2 0.1 0.3")
        row, = import_dataset(self.project, self.yolo)
        self.assertTrue(row["reviewed"])
        self.assertEqual(row["attributes"], ["female"])
        np.testing.assert_allclose(row["boxes"], [[15, 10, 45, 90]])
        self.assertEqual(import_dataset(self.project, self.yolo), [row])
        shutil.rmtree(self.yolo)
        self.yolo_file("0 0.5 0.5 0.5 0.8", "names: {0: person}", "images/val")
        self.assertEqual(import_dataset(self.project, self.yolo), [row])

    def test_yolo_invalid_class_and_annotation_or_cancel(self):
        for classes in ("car", "unknown", "未判定"):
            self.yolo_file("0 0.5 0.5 0.5 0.8", f"names: [{classes}]")
            with self.assertRaisesRegex(ValueError, "人体"):
                import_dataset(self.project, self.yolo)
        for row in ("5 0.5 0.5 0.5 0.8", "0 NaN 0.5 0.5 0.8", "1 0.5 0 0 0"):
            self.yolo_file(row)
            with self.assertRaisesRegex(ValueError, "图.txt"):
                import_dataset(self.project, self.yolo)
        self.assertEqual(list_samples(self.project), [])
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            import_dataset(self.project, self.yolo, stop=stop)

    def test_import_yolo_photo_holdout_and_unknown(self):
        annotation = "2 0.5 0.5 0.5 0.8"
        self.yolo_file(annotation, "names: [男, 女, 未判定]")
        for n in range(1, 25):
            image = np.full((100, 60, 3), n, np.uint8)
            (self.yolo / "train/images" / f"{n}.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
            (self.yolo / "train/labels" / f"{n}.txt").write_text(annotation)
        samples = import_dataset(self.project, self.yolo)
        self.assertEqual(len(samples), 25)
        self.assertTrue(all(row["attributes"] == ["unknown"] for row in samples))
        dataset = build_dataset(self.project, self.root / "snapshot").parent
        self.assertEqual(len(list((dataset / "images/val").glob("*.jpg"))), 5)
        self.assertEqual(len(list((dataset / "images/train").glob("*.jpg"))), 20)

    def test_empty_and_missing_annotations_are_distinct(self):
        self.yolo_file(None)
        self.assertEqual(import_dataset(self.project, self.yolo), [])
        self.yolo_file("")
        row, = import_dataset(self.project, self.yolo)
        self.assertTrue(row["reviewed"])
        self.assertFalse(row["boxes"])

    def test_legacy_checkpoint_never_automatically_deserialized(self):
        run = self.project / "training" / "legacy"
        folder = run / "run" / "weights"
        folder.mkdir(parents=True)
        old = folder / "best.pt"
        old.write_bytes(b"example")
        (run / "verified.json").write_text('{"sha256":"test"}')
        self.assertEqual(latest_checkpoint(self.project), old)
        self.assertIsNone(choose_checkpoint(self.project, "base"))
        with self.assertRaisesRegex(ValueError, "可执行"):
            choose_checkpoint(self.project)
        with self.assertRaisesRegex(ValueError, "可执行"):
            choose_checkpoint(self.project, old, "wrong")
        chk = choose_checkpoint(self.project, old, digest(old))
        old.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "变更"):
            stage_checkpoint(chk, self.project)

    def test_verified_npz_and_snapshots(self):
        run = self.project / "training" / "run1"
        folder = run / "run" / "weights"
        folder.mkdir(parents=True)
        prior = folder / "person_state.npz"
        np.savez(prior, simple=np.ones(3))
        self.assertIsNone(latest_checkpoint(self.project))
        meta = dict(sha256="test", state_sha256=digest(prior))
        (run / "verified.json").write_text(json.dumps(meta))
        self.assertEqual(latest_checkpoint(self.project), prior)
        selected = choose_checkpoint(self.project)
        self.assertEqual(Path(selected["path"]), prior)
        staged = stage_checkpoint(selected, self.project)
        self.assertEqual(staged.read_bytes(), prior.read_bytes())
        prior.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "不完整"):
            choose_checkpoint(self.project)

"""Appearance data and model selection, without downloading or loading weights."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import attributes as attr


class AppearanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.project = self.root / "项目"
        self.enterContext(patch.object(attr, "ACTIVE", self.root / "active.json"))

    def test_photo_import_deduplicates_renames_and_conflicting_folders(self):
        src = self.root / "照片"
        (src / "子目录").mkdir(parents=True)
        data = cv2.imencode(".png", np.full((96, 48, 3), 72, np.uint8))[1].tobytes()
        (src / "样本.png").write_bytes(data)
        (src / "子目录" / "改名.png").write_bytes(data)
        (src / "损坏.jpg").write_bytes(b"bad image")
        self.assertEqual(attr.import_photos(self.project, src, "male"), (1, 1, 1))
        for label in ("male", "female"):
            self.assertEqual(attr.import_photos(self.project, src, label), (0, 2, 1))
        notices = []
        attr.import_photos(self.project, src, "female", progress=notices.append)
        self.assertIn("2 张图片与已有分类冲突", notices[0])
        self.assertEqual([t for _, t, _ in attr._crops(self.project)], ["male"])
        with self.assertRaises(ValueError):
            attr.import_photos(self.project, src, "unknown")

    def test_only_confirmed_labels_become_training_crops(self):
        image = np.full((100, 120, 3), 50, np.uint8)
        image[:, 80:] = 190
        row = dict(id="clip_000000001", image="frame.jpg", reviewed=True,
                   boxes=[[0, 0, 40, 100], [40, 0, 80, 100], [80, 0, 120, 100]],
                   attributes=["female", "unknown", "male"],
                   attribute_hints=["male", "female", "unknown"])
        rows = [dict(row, reviewed=False), row, dict(row, attributes=[])]
        with patch("video_dataset.list_samples", return_value=rows), patch.object(attr, "decode", return_value=image):
            crops = list(attr._crops(self.project))
        self.assertEqual([(c.mean(), tag, group) for c, tag, group in crops],
                         [(50, "female", "clip"), (190, "male", "clip")])

    def test_invalid_shapes_and_bad_scores_remain_unknown(self):
        model = object.__new__(attr.Appearance)
        full = np.zeros((160, 80, 3), np.uint8)
        bad = [None, full[:32], full[:, :20], full[:, :, 0], full[:80]]
        scores = np.array([np.nan, -0.01, 1.1, .95, .1, .9])
        with patch.object(model, "run", return_value=scores) as inference:
            result = model.predict(bad + [full]*5 + [full[:, :40]])
        self.assertEqual(len(inference.call_args.args[0]), 6)
        self.assertEqual(result[:-3], [("unknown", 0.)] * (len(bad)+3))
        self.assertEqual(result[-3:], [("male", .95), ("female", .9), ("male", .7)])

    def test_features_replay_unique_valid_crops_and_reject_conflicts(self):
        crops = [(np.full((96, 48, 3), i, np.uint8), attr.TAGS[i % 2], str(i)) for i in range(8)]
        crops.extend([crops[0], (np.zeros((8, 8, 3), np.uint8), "male", "small")])
        with patch.object(attr, "_crops", return_value=crops), patch.object(attr, "get_classifier") as model:
            model.return_value.run.return_value = np.zeros((8, 256, 10, 5), np.float32)
            info = attr._features(self.project, self.root, None, lambda _: None)
            self.assertEqual((info["male"], info["female"], info["ignored"]), (4, 4, 2))
            with np.load(self.root / "split.npz") as split:
                np.testing.assert_array_equal(split["y"], [1, 0]*4)
            crops.append((crops[0][0], "female", "another"))
            with self.assertRaisesRegex(ValueError, "不同类别"):
                attr._features(self.project, self.root, None, lambda _: None)

    def test_whole_videos_stay_together_for_validation(self):
        labels = np.array([0, 1]*6)
        groups = np.repeat(["A", "B", "C"], 4)
        train, val, grouped = attr._split(labels, groups)
        self.assertTrue(grouped)
        self.assertFalse(set(groups[train]) & set(groups[val]))
        self.assertEqual(sorted([*train, *val]), list(range(len(labels))))
        for ids in (train, val):
            self.assertEqual(set(labels[ids]), {0, 1})

    def test_single_video_fallback_and_minimum_per_class(self):
        labels = np.array([1, 0]*4)
        train, val, grouped = attr._split(labels, ["same"]*8)
        self.assertFalse(grouped)
        self.assertEqual(sorted([*train, *val]), list(range(8)))
        self.assertEqual(set(labels[val]), {0, 1})
        with self.assertRaises(ValueError):
            attr._split(labels[:-1], ["same"]*7)

    def test_resume_uses_active_version_instead_of_latest_candidate(self):
        models = []
        for name in ("01", "02", "03", "04"):
            run = self.project / "attribute_runs" / name
            run.mkdir(parents=True)
            path = run / "attributes.onnx"
            data = name.encode()
            path.write_bytes(data)
            models.append(path)
            if name != "04":
                meta = {"sha256": hashlib.sha256(data).hexdigest()}
                (run / "verified.json").write_text(json.dumps(meta))
        models[2].write_bytes(b"damaged")
        self.assertEqual(attr.versions(self.project), [models[1], models[0]])
        # Stop as soon as the trainer asks for the initial weights.
        with patch.object(attr, "_features"), patch.object(attr, "_heads", side_effect=InterruptedError) as heads:
            for project, expected in [(self.project, attr.BASE), (self.project, models[0]), (self.root / "new", attr.BASE)]:
                with patch.object(attr, "get_classifier"):
                    attr._set_active(expected if expected != attr.BASE else None)
                with self.assertRaises(InterruptedError):
                    attr.train_attributes(project)
                heads.assert_called_with(expected)

    def test_failed_switch_preserves_previous_active_model(self):
        model = self.root / "chosen.onnx"
        model.touch()
        with patch.object(attr, "get_classifier") as load:
            attr._set_active(model)
            load.side_effect = ValueError("invalid model")
            with self.assertRaises(ValueError):
                attr._set_active(self.root / "invalid.onnx")
        self.assertEqual(attr.active_model(), model)
        attr._set_active(None)
        self.assertIsNone(attr.active_model())

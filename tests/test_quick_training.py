import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import attributes
import quick_training as quick
import train_local
import video_dataset as data


BOXES = [[10, 14, 55, 134], [70, 16, 111, 146]]
TAGS = ["male", "female"]
PRED = [(*box, .94) for box in BOXES]


class QuickTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name).resolve()
        self.predictor = self.enterContext(patch.object(data, "get_detector")).return_value
        self.predictor.detect.return_value = PRED
        classifier = self.enterContext(patch.object(attributes, "get_classifier")).return_value
        classifier.predict.return_value = [("male", .95), ("female", .96)]
        self.detector = self.enterContext(patch.object(quick, "train_project", side_effect=self.fake_detection))
        self.classifier = self.enterContext(patch.object(attributes, "train_attributes", side_effect=self.fake_attrs))
        self.validate = self.enterContext(patch.object(quick, "check_detector",
                                                       return_value=dict(activate=True, message="ok")))

    def clip(self, seed=0, count=5):
        path = self.project / f"scene{seed}.avi"
        rng = np.random.default_rng(seed)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (128, 160))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(count):
                writer.write(rng.integers(0, 256, (160, 128, 3), np.uint8))
        finally:
            writer.release()
        return path

    def fake_detection(self, project, **kwargs):
        run = project / "training" / str(self.detector.call_count)
        model = run / "run" / "weights" / "best.onnx"
        model.parent.mkdir(parents=True)
        state = model.with_name("person_state.npz")
        state.write_bytes(b"mock state")
        model.write_bytes(b"mock model")
        marker = "quick_candidate.json" if kwargs.get("candidate_only") else "verified.json"
        (run / marker).write_text(json.dumps(dict(sha256=quick.digest(model), state_sha256=quick.digest(state))))
        return model

    def fake_attrs(self, project, **kwargs):
        model = project / "attribute_runs" / str(self.classifier.call_count) / "attributes.onnx"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"mock classifier")
        (model.parent / "verified.json").write_text('{"improved":true}')
        return model

    def confirmed(self, count=5):
        rows = quick.run_quick(self.project, self.clip(count=count))["samples"]
        for row in rows:
            data.save_labels(self.project, row["id"], BOXES, TAGS)
        return rows

    def test_review_prefers_people_and_skips_unchanged_or_renamed(self):
        video = self.clip()
        self.predictor.detect.side_effect = [[], PRED, []]
        res = quick.run_quick(self.project, video, limit=3)
        self.assertEqual((res["status"], res["added"]), ("review", 3))
        row = res["samples"][1]
        self.assertEqual(res["pending"][0], row["id"])
        self.assertEqual(row["attribute_hints"], TAGS)
        self.assertEqual(row["attributes"], ["unknown", "unknown"])
        data.save_labels(self.project, row["id"], BOXES, TAGS)
        with patch.object(data, "_source_id", side_effect=AssertionError("unchanged")):
            again = quick.run_quick(self.project, [video, video])
            self.assertEqual((again["skipped"], again["added"], len(again["pending"])), (1, 0, 2))
        renamed = video.rename(video.with_name("move.avi"))
        again = quick.run_quick(self.project, renamed)
        self.assertEqual((again["skipped"], again["added"]), (1, 0))
        self.assertEqual(again["samples"][1]["attributes"], TAGS)
        self.assertEqual(self.predictor.detect.call_count, 3)
        self.assertEqual(quick.run_quick(self.project)["status"], "insufficient")
        self.detector.assert_not_called()
        self.classifier.assert_not_called()

    def test_budget_resumes_and_limits_pending_to_selection(self):
        paths = [self.clip(i) for i in range(4)]
        res = quick.run_quick(self.project, paths, budget=3)
        self.assertEqual((res["added"], res["deferred"]), (3, 1))
        self.assertEqual([sample["frame"] for sample in res["samples"]], [3, 3, 3])
        res = quick.run_quick(self.project, paths, budget=3)
        self.assertEqual((res["skipped"], res["added"], res["deferred"]), (3, 3, 0))
        res = quick.run_quick(self.project, paths[-1])
        self.assertEqual((len(res["samples"]), len(res["pending"])), (6, 3))
        with self.assertRaises(ValueError):
            quick.run_quick(self.project, paths, budget=0)

    def test_stop_mid_import_preserves_work_and_recovers_missing_frames(self):
        stop = threading.Event()
        video = self.clip()

        def progress(text):
            if "预标注 2 人" in text:
                stop.set()

        with self.assertRaises(InterruptedError):
            quick.run_quick(self.project, video, stop=stop, progress=progress)
        row, = data.list_samples(self.project)
        data.save_labels(self.project, row["id"], BOXES, TAGS)
        res = quick.run_quick(self.project, video)
        self.assertEqual((res["reviewed"], res["added"], len(res["pending"])), (1, 4, 4))

    def test_train_independently_replay_and_skip_data_already_seen(self):
        rows = self.confirmed()
        first = quick.run_quick(self.project)
        self.assertEqual((first["status"], first["male"], first["female"]), ("done", 5, 5))
        self.assertTrue(first["activate"] and first["improved"])
        self.assertFalse(self.detector.call_args.kwargs["include_unreviewed"])
        self.assertTrue(self.detector.call_args.kwargs["candidate_only"])
        self.assertEqual(self.detector.call_args.kwargs["initial"], "base")
        self.assertEqual(quick.run_quick(self.project)["status"], "unchanged")
        data.save_labels(self.project, rows[0]["id"], BOXES, TAGS[::-1])
        updated = quick.run_quick(self.project)
        self.assertIsNone(updated["detector"])
        self.assertIsNotNone(updated["attributes"])
        self.assertEqual((self.detector.call_count, self.classifier.call_count), (1, 2))
        # Add one new confirmed negative and leave four unreviewed samples.
        pending = quick.run_quick(self.project, self.clip(1))["pending"]
        data.save_labels(self.project, pending[0], [])
        self.validate.return_value = dict(activate=False, message="rejected")
        rejected = quick.run_quick(self.project)
        self.assertEqual((rejected["unique"], rejected["male"], len(rejected["pending"])), (6, 5, 4))
        self.assertEqual((self.detector.call_count, self.classifier.call_count), (2, 2))
        self.assertFalse(rejected["activate"])
        self.assertTrue(rejected["detector"].is_file())
        self.assertEqual(quick.latest_checkpoint(self.project), first["detector"].with_name("person_state.npz"))
        # No selected model means built-in even if a successful run is on disk.
        self.assertIsNone(self.validate.call_args.args[1])
        self.assertEqual(quick.run_quick(self.project)["status"], "unchanged")
        rejected["detector"].unlink()
        self.assertIsNotNone(quick.run_quick(self.project)["detector"])

    def test_rollback_evaluates_and_resumes_the_selected_model(self):
        self.confirmed()
        first = quick.run_quick(self.project)["detector"]
        newer = self.detector(self.project)
        self.assertEqual(quick.latest_checkpoint(self.project), newer.with_name("person_state.npz"))
        pending = quick.run_quick(self.project, self.clip(1))["pending"]
        data.save_labels(self.project, pending[0], [])
        quick.run_quick(self.project, weights=first)
        self.assertEqual(self.detector.call_args.kwargs["initial"], first.with_name("person_state.npz"))
        self.assertEqual(self.validate.call_args.args[1], first)

    def test_tampered_candidate_is_not_promoted(self):
        self.confirmed()

        def mutate(model, *args):
            model.write_bytes(b"changed")
            return dict(activate=True, message="ok")

        self.validate.side_effect = mutate
        result = quick.run_quick(self.project)
        self.assertFalse(result["activate"])
        self.assertIn("候选模型已变更", result["message"])
        self.assertIsNone(quick.latest_checkpoint(self.project))

    def test_failure_of_one_task_does_not_retrain_the_other(self):
        self.confirmed()
        self.detector.side_effect = RuntimeError("failed")
        failed = quick.run_quick(self.project)
        self.assertEqual(failed["status"], "partial")
        self.assertIn("failed", failed["message"])
        self.detector.side_effect = self.fake_detection
        recovered = quick.run_quick(self.project)
        self.assertEqual(recovered["status"], "done")
        self.assertEqual((self.detector.call_count, self.classifier.call_count), (2, 1))

    def test_selected_clip_failure_does_not_start_training_old_data(self):
        self.confirmed()
        video = self.clip(2)
        with patch.object(data, "_auto_frames", side_effect=ValueError("decode failure")):
            failed = quick.run_quick(self.project, video)
        self.assertEqual(failed["status"], "error")
        self.assertIn("decode failure", failed["message"])
        self.detector.assert_not_called()
        self.classifier.assert_not_called()
        self.assertEqual(quick.run_quick(self.project, video)["status"], "review")

    def test_damaged_classification_photo_does_not_prevent_detection(self):
        self.confirmed()
        with patch.object(attributes, "_crops", side_effect=OSError("damaged crop")):
            result = quick.run_quick(self.project)
        self.assertEqual(result["status"], "partial")
        self.assertIn("damaged crop", result["message"])
        self.detector.assert_called_once()
        self.classifier.assert_not_called()

    def test_cancelled_or_unvalidated_detector_never_becomes_parent(self):
        self.confirmed()
        self.validate.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            quick.run_quick(self.project)
        self.assertIsNone(quick.latest_checkpoint(self.project))
        self.classifier.assert_not_called()
        self.validate.side_effect = ValueError("invalid model")
        result = quick.run_quick(self.project)
        self.assertIn("invalid model", result["message"])
        self.assertFalse(result["activate"])
        self.assertIsNone(quick.latest_checkpoint(self.project))

    def test_real_training_controller_accepts_only_candidate_marker_for_quick_jobs(self):
        self.confirmed()

        def child(binary, script, run, argument, env, log, stop, report):
            options = json.loads((run / "config.json").read_text(encoding="utf8"))
            self.assertTrue(options["candidate_only"])
            self.assertFalse(options["include_unreviewed"])
            model = run / "run" / "weights" / "best.onnx"
            model.parent.mkdir(parents=True)
            model.touch()
            (run / "quick_candidate.json").write_text('{"sha256":"test"}')
            return 0

        with patch.object(train_local, "check_base"), patch.object(train_local, "_run_child", side_effect=child):
            model = train_local.train_project(self.project, candidate_only=True, device="cpu")
        self.assertTrue(model.is_file())
        self.assertFalse((model.parents[2] / "verified.json").exists())

    def test_photos_can_train_alone_and_conflicting_crops_are_rejected(self):
        for i, tag in enumerate(TAGS):
            folder = self.project / "attribute_photos" / tag
            folder.mkdir(parents=True)
            for j in range(4):
                photo = np.full((90, 42, 3), i*100 + j*20, np.uint8)
                (folder / f"{j}.jpg").write_bytes(cv2.imencode(".jpg", photo)[1].tobytes())
        result = quick.run_quick(self.project)
        self.assertEqual((result["status"], result["male"], result["female"]), ("partial", 4, 4))
        self.detector.assert_not_called()
        (folder / "dup.jpg").write_bytes((folder.parent / "male" / "1.jpg").read_bytes())
        self.assertIn("冲突", quick.run_quick(self.project)["message"])
        self.classifier.assert_called_once()


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.model = self.run / "run" / "weights" / "best.onnx"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"candidate")
        baseline = self.run / "built-in.onnx"
        baseline.write_bytes(b"built-in")
        self.enterContext(patch.object(quick, "DEFAULT_MODEL", baseline))
        (self.run / "config.json").write_text('{"include_unreviewed":false}')
        self.old, self.new = Mock(), Mock()
        self.get = self.enterContext(patch.object(quick, "get_detector", side_effect=[self.old, self.new]))
        for i in range(3):
            self.frame(i)

    def frame(self, i, label="0 0.5 0.5 0.5 0.5"):
        image = self.run / "dataset" / "images" / "val" / f"{i}.jpg"
        truth = self.run / "dataset" / "labels" / "val" / f"{i}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        truth.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(cv2.imencode(".jpg", np.full((100, 100, 3), i, np.uint8))[1].tobytes())
        truth.write_text(label)

    def test_small_holdout_is_retained_but_not_activated(self):
        self.frame(2, "")
        result = quick.check_detector(self.model)
        self.assertEqual((result["positives"], result["activate"]), (2, False))
        self.get.assert_not_called()

    def test_improvement_with_duplicate_predictions(self):
        self.old.detect.return_value = [(25, 25, 75, 75, .95)] * 2
        self.new.detect.return_value = [(25, 25, 75, 75, .95)]
        result = quick.check_detector(self.model)
        self.assertTrue(result["activate"])
        self.assertAlmostEqual(result["old_f1"], 2/3)
        self.assertEqual(result["new_f1"], 1.)

    def test_lost_recall_fails_despite_higher_f1(self):
        hit = [(25, 25, 75, 75, .95)]
        self.old.detect.return_value = hit * 2
        self.new.detect.side_effect = [hit, [], hit]
        result = quick.check_detector(self.model)
        self.assertGreater(result["new_f1"], result["old_f1"])
        self.assertFalse(result["activate"])

    def test_no_useful_detections(self):
        self.old.detect.return_value = self.new.detect.return_value = []
        self.assertFalse(quick.check_detector(self.model)["activate"])

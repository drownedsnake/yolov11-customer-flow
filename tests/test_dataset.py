import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_dataset import build_dataset, extract_videos, list_samples, save_labels


class Capture:
    """A clip with a known frame sequence and deliberately wrong length metadata."""

    def __init__(self, path):
        self.total, self.offset, self.fps = map(int, Path(path).read_text().split())
        self.index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 987654

    def grab(self):
        self.index += 1
        return self.index <= self.total

    def retrieve(self):
        level = (self.index + self.offset) % 255
        return True, np.full((20, 40, 3), level, dtype=np.uint8)

    def release(self):
        pass


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = self.root / "门店 项目"
        self.dest = self.project / "数据快照"
        self.video = self.clip("门口.mp4", 47)
        camera = patch("video_dataset.cv2.VideoCapture", side_effect=Capture)
        detector = patch("video_dataset.get_detector")
        camera.start()
        self.addCleanup(camera.stop)
        self.detector = detector.start().return_value
        self.addCleanup(detector.stop)
        self.detector.detect.return_value = np.array([[0, 5, 20, 15, 0.8]])

    def clip(self, name, frames, offset=0, fps=25):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{frames} {offset} {fps}")
        return path

    def test_auto_covers_different_lengths_and_ignores_incorrect_counts(self):
        videos = [self.video, self.clip("long.mp4", 1001), self.clip("tiny.mp4", 3, fps=0)]
        rows = extract_videos(self.project, videos)
        for clip, total, expected in zip(videos, (47, 1001, 3), (8, 21, 3)):
            frames = [r["frame"] for r in rows if r["video"] == clip.name]
            self.assertEqual((len(frames), frames[0], frames[-1]), (expected, 1, total))
            gaps = np.diff(frames)
            self.assertLessEqual(max(gaps) - min(gaps), 1)

    def test_zero_interval_and_limit_apply_per_video(self):
        videos = [self.video, self.clip("2.mp4", 101)]
        rows = extract_videos(self.project, videos, interval=0, limit=3)
        self.assertEqual([r["frame"] for r in rows], [1, 51, 101, 1, 24, 47])

    def test_explicit_interval_keeps_fixed_step_and_limit(self):
        rows = extract_videos(self.project, self.video, interval=0.4, limit=3)
        self.assertEqual([r["frame"] for r in rows], [1, 11, 21])

    def test_cancel_resume_and_preserve_manual_empty_labels(self):
        stop = threading.Event()

        def cancel_after_first(message):
            if "预标注" in message:
                stop.set()

        self.assertEqual(list_samples(self.project), [])
        with self.assertRaises(InterruptedError):
            extract_videos(self.project, [self.video], progress=cancel_after_first, stop=stop)
        first, = list_samples(self.project)
        self.assertFalse(first["reviewed"])
        self.assertTrue(Path(first["image"]).is_absolute())
        save_labels(self.project, first["id"], [])
        renamed = self.root / "改名.mp4"
        shutil.copyfile(self.video, renamed)
        rows = extract_videos(self.project, [renamed])
        self.assertEqual(len(rows), 8)
        self.assertEqual(self.detector.detect.call_count, 8)
        self.assertTrue(rows[0]["reviewed"])
        self.assertEqual(rows[0]["boxes"], [])

    def test_validate_boxes_and_ids_before_writing(self):
        row, = extract_videos(self.project, self.video, limit=1)
        for box in ([0, 0, 41, 20], [-1, 0, 20, 20], [0, 0, 0, 3], [0, 0, float("nan"), 3]):
            with self.assertRaises(ValueError):
                save_labels(self.project, row["id"], [box])
        with self.assertRaises(ValueError):
            save_labels(self.project, "../outside", [])
        self.assertEqual(list_samples(self.project), [row])

    def test_reviewed_only_default_and_single_clip_temporal_gap(self):
        rows = extract_videos(self.project, self.video)
        with self.assertRaisesRegex(ValueError, "4"):
            build_dataset(self.project, self.dest)
        for row in rows[:-1]:
            save_labels(self.project, row["id"], row["boxes"])
        yaml = build_dataset(self.project, self.dest)
        self.assertEqual(yaml, self.dest / "data.yaml")
        self.assertIn(json.dumps(self.dest.as_posix(), ensure_ascii=False), yaml.read_text(encoding="utf8"))
        train, val = (sorted((self.dest / "labels" / part).glob("*.txt")) for part in ("train", "val"))
        self.assertEqual((len(train), len(val)), (5, 1))
        self.assertEqual(train[0].read_text().strip(), "0 0.25 0.5 0.5 0.5")
        self.assertEqual(val[0].stem, rows[-2]["id"])
        self.assertEqual(train[-1].stem, rows[-4]["id"])
        with self.assertRaises(FileExistsError):
            build_dataset(self.project, self.dest)

    def test_same_filename_different_sources_never_mix(self):
        other = self.clip("其他/门口.mp4", 48, offset=100)
        extract_videos(self.project, [self.video, other], limit=4)
        build_dataset(self.project, self.dest, include_unreviewed=True)
        parts = []
        for part in ("train", "val"):
            images = list((self.dest / "images" / part).glob("*.jpg"))
            self.assertEqual(len(images), 4)
            parts.append({f.stem.split("_")[0] for f in images})
        self.assertFalse(parts[0] & parts[1])

    def test_no_positives_or_too_few_distinct_frames(self):
        rows = extract_videos(self.project, self.video, limit=4)
        for row in rows:
            save_labels(self.project, row["id"], [])
        with self.assertRaisesRegex(ValueError, "行人"):
            build_dataset(self.project, self.dest)
        save_labels(self.project, rows[0]["id"], rows[0]["boxes"])
        shutil.copyfile(rows[0]["image"], rows[1]["image"])
        with self.assertRaisesRegex(ValueError, "4"):
            build_dataset(self.project, self.dest)
        self.assertFalse(self.dest.exists())

    def test_four_frames_with_one_person_keep_them_in_training(self):
        rows = extract_videos(self.project, self.video, limit=4)
        for row in rows[:-1]:
            save_labels(self.project, row["id"], [])
        build_dataset(self.project, self.dest, include_unreviewed=True)
        self.assertTrue((self.dest / "labels" / "train" / (rows[-1]["id"] + ".txt")).is_file())
        self.assertEqual(next((self.dest / "labels" / "val").glob("*.txt")).read_bytes(), b"")

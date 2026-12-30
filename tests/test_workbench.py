import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from local_app import App, split_text, update_directions
from presence import empty_motion
from quick_ui import merge_history, project_home
from video_dataset import list_samples


class WorkbenchTests(unittest.TestCase):
    def test_motion_snapshot_replaces_preview_and_preserves_other_clips(self):
        totals = empty_motion()
        other, first, final = empty_motion(), empty_motion(), empty_motion()
        other["forward"]["female"] = 2
        first["unknown"]["unknown"] = 1
        final["reverse"]["male"] = 1
        for screen in (False, True):
            key = "motion" if screen else "breakdown"
            totals = empty_motion()
            update_directions(totals, {}, {key: other}, screen)
            update_directions(totals, {}, {key: first}, screen)
            update_directions(totals, {key: first}, {key: final}, screen)
            update_directions(totals, {key: final}, {key: final}, screen)
            self.assertEqual(totals["forward"], other["forward"])
            self.assertEqual(totals["reverse"], final["reverse"])
            self.assertEqual(sum(totals["unknown"].values()), 0)
            self.assertIn("男 1", split_text(totals["reverse"]))

    def test_training_uses_checked_videos_in_queue_order(self):
        app = Mock()
        app.videos = [Path(f"video{i}.avi") for i in range(6)]
        app.checked = {5, 1, 4}
        with patch("quick_ui.open_quick") as launch:
            App.quick_train(app)
            launch.assert_called_once_with(app.root, app.use_model, app.weights,
                                           [app.videos[i] for i in (1, 4, 5)])
        app.checked = set()
        with patch("quick_ui.open_quick") as launch, patch("local_app.messagebox.showinfo"):
            App.quick_train(app)
            launch.assert_not_called()

    def test_old_photo_import_is_deduplicated_and_project_is_inside_installation(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", LOCALAPPDATA=temp), \
                patch("storage.DATA_ROOT", Path(temp).resolve() / "安装" / "Flow26Data") as root:
            path = project_home()
            self.assertEqual(path, root / "Training" / "Default")
            old = Path(temp) / "old"
            for tag, level in (("male", 10), ("female", 120)):
                folder = old / "attribute_photos" / tag
                folder.mkdir(parents=True)
                (folder / "crop.jpg").write_bytes(cv2.imencode(".jpg", np.full((60, 40, 3), level, np.uint8))[1].tobytes())
            for _ in range(2):
                merge_history(path, old, lambda line: None, None)
            self.assertEqual(len(list((path / "attribute_photos").glob("*/*.jpg"))), 2)
            self.assertFalse((Path(temp) / "Flow26").exists())
            self.assertEqual(list_samples(path), [])
            with self.assertRaises(ValueError):
                merge_history(path, path, lambda line: None, None)

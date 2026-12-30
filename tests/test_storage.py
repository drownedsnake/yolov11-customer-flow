import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

import local_app
import storage


class StorageTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        base = Path(temporary).resolve()
        self.data = base / "我的安装目录" / "Flow26Data"
        self.source = base / "视频文件"
        self.source.mkdir()
        self.enterContext(chdir(self.source))
        self.enterContext(patch.object(storage, "DATA_ROOT", self.data))
        self.enterContext(patch.object(tempfile, "tempdir", tempfile.tempdir))

    def test_installation_is_the_only_desktop_storage_root(self):
        storage.prepare_desktop()
        self.assertEqual({p.name for p in self.data.iterdir()}, {"Training", "Settings", "Reports", "Cache"})
        self.assertEqual(Path(tempfile.gettempdir()), self.data / "Cache")
        self.assertEqual(storage.ensure_presets(), self.data / "Settings" / "Presets")
        self.assertFalse(any(self.source.iterdir()))
        self.assertFalse(list(self.data.rglob("*.xlsx")))

    def test_report_source_provides_label_but_not_destination(self):
        app = Mock(run_videos=[self.source / "入口.mp4"], source_root=None)
        for folder, expected in ((None, "入口"), (self.source, self.source.name)):
            app.source_root = folder
            result = local_app.App.suggested_report(app)
            self.assertEqual(result.parent.parent, self.data / "Reports")
            self.assertRegex(result.parent.name, r"^\d{4}-\d{2}$")
            self.assertTrue(result.name.endswith(f"_{expected}_客流.xlsx"))
            self.assertFalse(result.exists())
        self.assertFalse(any(self.source.iterdir()))

    def test_blocked_data_root_has_no_fallback_and_does_not_discard_results(self):
        self.data.parent.mkdir()
        self.data.write_text("blocked")
        with self.assertRaises(OSError):
            storage.prepare_desktop()
        app = Mock(running=False, results=[{"video": "录像"}], report_dialog=None)
        app.suggested_report.side_effect = PermissionError("read only")
        with patch.object(local_app, "SaveDialog") as dialog:
            local_app.App.save_report(app)
            dialog.assert_not_called()
            app.report_error.assert_called_once()
        self.assertTrue(app.results)
        self.assertFalse(any(self.source.iterdir()))

    def test_presets_cannot_be_saved_in_the_source_directory(self):
        folder = storage.ensure_presets()
        allowed = folder / "门口.json"
        local_app._save_json(storage.check_preset(allowed), {"id": 10})
        self.assertTrue(allowed.is_file())
        for invalid in (self.source / "门口.json", folder / ".." / "active.json", folder / "a.mp4"):
            with self.assertRaises(ValueError):
                storage.check_preset(invalid)
        self.assertFalse(any(self.source.iterdir()))

    def test_linked_data_folder_does_not_redirect_setup_to_videos(self):
        self.data.parent.mkdir()
        try:
            self.data.symlink_to(self.source, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaises(ValueError):
            storage.prepare_desktop()
        self.assertFalse(any(self.source.iterdir()))

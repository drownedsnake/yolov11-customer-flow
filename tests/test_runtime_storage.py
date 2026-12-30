"""Exercise the worker boundary without loading a detector, CUDA or real videos."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import attributes
import storage
import train_local
from training_state import choose_checkpoint, stage_checkpoint


class RuntimeStorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.source = root / "原始录像"
        self.source.mkdir()
        self.data = root / "模拟安装目录 Flow26" / "Flow26Data"
        self.enterContext(patch.object(storage, "DATA_ROOT", self.data))
        self.project = storage.training_project()
        self.run = self.project / "training" / "run-1"
        self.run.mkdir(parents=True)

    def test_child_process_never_inherits_video_folder_for_files_or_caches(self):
        keys = ("TEMP", "TMP", "TMPDIR", "YOLO_CONFIG_DIR", "MPLCONFIGDIR", "TORCH_HOME",
                "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH",
                "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME", "XDG_CONFIG_HOME")
        env = {**os.environ, **dict.fromkeys(keys, str(self.source)), "CUDA_VISIBLE_DEVICES": "2"}
        worker = self.run / "worker.py"
        worker.write_text(
            "import json, os, tempfile\n"
            "from pathlib import Path\n"
            f"keys = {keys!r}\n"
            "for key in keys:\n"
            "    (Path(os.environ[key]) / key).write_text('cache')\n"
            "with tempfile.NamedTemporaryFile() as f:\n"
            "    result = [str(Path.cwd()), f.name, os.environ['CUDA_VISIBLE_DEVICES']]\n"
            "    Path('result.json').write_text(json.dumps(result))\n", encoding="utf-8")
        log = self.run / "run.log"
        code = train_local._run_child(sys.executable, worker, self.run, "test", env, log, None)
        self.assertEqual(code, 0, log.read_text(errors="replace"))
        workdir, scratch, visible = json.loads((self.run / "result.json").read_text())
        self.assertEqual(Path(workdir), self.run)
        self.assertTrue(Path(scratch).is_relative_to(storage.cache_dir()))
        self.assertEqual(visible, "2")
        self.assertEqual(env["TEMP"], str(self.source))
        self.assertEqual(list(self.source.iterdir()), [])
        for key in keys:
            self.assertEqual(sum(p.is_file() for p in self.data.rglob(key)), 1, key)

    def test_external_checkpoint_only_copied_into_run(self):
        source = self.source / "person_state.npz"
        source.write_bytes(b"test snapshot")
        before = source.stat().st_mtime_ns
        dest = stage_checkpoint(choose_checkpoint(self.project, source), self.run)
        self.assertEqual(dest.parent, self.run)
        self.assertEqual(dest.read_bytes(), source.read_bytes())
        self.assertEqual(source.stat().st_mtime_ns, before)
        self.assertEqual(list(self.source.iterdir()), [source])

    def test_settings_and_model_history_stay_separate(self):
        setting = storage.settings_dir() / "active-attributes.json"
        folder = attributes._run_folder(self.project)
        self.assertEqual(folder.parent, self.project / "attribute_runs")
        model = folder / "attributes.onnx"
        model.touch()
        with patch.object(attributes, "ACTIVE", setting), patch.object(attributes, "get_classifier"):
            attributes._set_active(model)
            self.assertEqual(attributes.active_model(), model)
            self.assertTrue(setting.is_file())
            attributes._set_active(None)
            self.assertFalse(setting.exists())
        self.assertTrue(model.exists())

    def test_cache_and_photo_links_cannot_create_files_in_video_folder(self):
        cache = storage.ensure_cache()
        try:
            (cache / "tmp").symlink_to(self.source, target_is_directory=True)
            (self.project / "attribute_photos").symlink_to(self.source, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"directory links unavailable: {exc}")
        with self.assertRaises(ValueError):
            train_local._worker_env({}, self.run)
        with self.assertRaises(ValueError):
            attributes.import_photos(self.project, self.source, "male")
        self.assertEqual(list(self.source.iterdir()), [])

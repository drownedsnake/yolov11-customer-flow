import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import train_local as trainer


class AutoTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()
        self.enterContext(patch("storage.DATA_ROOT", self.run_dir / "Flow26Data"))
        self.logs = []
        self.stop = threading.Event()
        self.options = {"requested_device": "auto"}
        self.gpu = dict(device="cuda", name="NVIDIA test", index=1, free_bytes=8000000000)

    def select(self, request="auto", env=None):
        return trainer._select_device(request, sys.executable, self.run_dir,
                                      env or {}, self.logs.append, self.stop)

    def train(self, decision):
        return trainer._train_worker(sys.executable, self.run_dir, self.options, decision,
                                     {}, self.logs.append, self.stop)

    def test_cpu_does_not_launch_probe(self):
        with patch.object(trainer, "_run_child") as call:
            self.assertEqual(self.select("cpu")["device"], "cpu")
            call.assert_not_called()

    def test_probe_exit_error_and_explicit_cuda(self):
        with patch.object(trainer, "_run_child", return_value=55):
            self.assertEqual(self.select()["device"], "cpu")
            with self.assertRaisesRegex(RuntimeError, "55"):
                self.select("cuda")

    def test_probe_timeout_corruption_and_stop(self):
        for result in [TimeoutError("超时"), 0]:
            with patch.object(trainer, "_run_child", side_effect=[result]):
                (self.run_dir / "probe.json").write_text("{", encoding="utf-8")
                self.assertEqual(self.select()["device"], "cpu")
        with patch.object(trainer, "_run_child", side_effect=InterruptedError()):
            with self.assertRaises(InterruptedError):
                self.select()

    def test_hung_probe_is_killed(self):
        (self.run_dir / "hang.py").write_text("import time; time.sleep(100)", encoding="utf-8")
        with self.assertRaises(TimeoutError):
            trainer._run_child(sys.executable, self.run_dir / "hang.py", self.run_dir,
                               "unused", os.environ.copy(), self.run_dir / "probe.log", None, timeout=0.15)

    def test_gpu_mapping_then_failed_first_epoch_retries_cpu(self):
        (self.run_dir / "probe.json").write_text(json.dumps(self.gpu), encoding="utf-8")
        with patch.object(trainer, "_run_child", return_value=0):
            self.assertEqual(self.select()["visible"], "1")
            gpu = self.select(env={"CUDA_VISIBLE_DEVICES": "4,7"})
            self.assertEqual(gpu["visible"], "7")
        visible = []

        def worker(binary, script, run, arg, env, log, stop, report):
            visible.append(env["CUDA_VISIBLE_DEVICES"])
            log.write_text("cuda failure" if len(visible) == 1 else "OK", encoding="utf-8")
            weights = run / "run" / "weights"
            weights.mkdir(parents=True)
            if len(visible) == 1:
                return 1
            (weights / "best.onnx").touch()
            (run / "verified.json").touch()
            return 0

        with patch.object(trainer, "_run_child", side_effect=worker):
            self.assertTrue(self.train(gpu).exists())
        self.assertEqual(visible, ["7", "-1"])
        self.assertEqual(self.options["device"], "cpu")
        self.assertTrue((self.run_dir / "gpu-attempt" / "train.log").exists())

    def test_never_restart_after_saved_epoch_or_when_cuda_required(self):
        def error(*args):
            (self.run_dir / "train.log").write_text("failed", encoding="utf-8")
            return 1

        for explicit in (True, False):
            if not explicit:
                folder = self.run_dir / "run" / "weights"
                folder.mkdir(parents=True)
                (folder / "last.pt").touch()
            self.options["requested_device"] = "cuda" if explicit else "auto"
            with patch.object(trainer, "_run_child", side_effect=error) as call:
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    self.train(dict(self.gpu, visible="1"))
                self.assertEqual(call.call_count, 1)

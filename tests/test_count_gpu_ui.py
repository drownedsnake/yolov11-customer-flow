"""The detector selection is independent of the training device."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import tkinter as tk
import unittest
from unittest.mock import patch

from PIL import Image
import local_app as ui
import storage

GPU = dict(device="cuda", name="NVIDIA GeForce RTX 5070 Ti", reason="通过")
CPU = dict(device="cpu", name="CPU", reason="未检测到 NVIDIA 驱动。")


class CountDeviceUI(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(self.root.destroy)
        self.enterContext(patch.object(storage, "DATA_ROOT", Path(self.enterContext(TemporaryDirectory())).resolve()))
        self.enterContext(patch("local_app.last_model", return_value=None))
        self.enterContext(patch("local_app.read_first", return_value=Image.new("RGB", (320, 180))))
        self.enterContext(patch("orientation.get_orientation"))
        self.enterContext(patch("attributes.active_model", return_value=None))
        self.probe = self.enterContext(patch.object(ui, "_probe_count_device", return_value=GPU))
        self.app = ui.App(self.root)
        self.app.classify.set(False)
        self.app.load_videos([Path("1.mp4"), Path("2.mp4")])
        self.root.update()
        self.enterContext(patch("local_app.WINDOWS_COUNT", True))

    def wait(self):
        end = time.monotonic() + 6
        while self.app.device_check is not None:
            self.root.update()
            self.assertLess(time.monotonic(), end)
            time.sleep(.01)

    def select(self, key):
        self.app.device_box.set(ui.COUNT_DEVICES[key])
        self.app.device_box.event_generate("<<ComboboxSelected>>")
        self.root.update()

    def test_options_and_saved_choice(self):
        app = self.app
        self.assertEqual(app.device.get(), ui.COUNT_DEVICES["auto"])
        self.assertEqual(len(app.device_box["values"]), 3)
        self.assertFalse(storage.settings_dir().exists())
        self.select("cpu")
        self.assertEqual(ui.count_preference(), "cpu")
        self.probe.assert_not_called()
        app.show_options(1)
        app.options_window.geometry("370x490")
        self.root.update()
        self.probe.assert_not_called()
        app.probe_button.invoke()
        self.wait()
        self.assertIn("5070 Ti", app.device_status.cget("text"))
        self.assertEqual(app.settings()["device"], "cpu")
        self.assertTrue(app.example_btn.winfo_ismapped())
        self.assertGreaterEqual(app.example_btn.winfo_height(), app.example_btn.winfo_reqheight())
        self.assertGreaterEqual(app.device_status.winfo_height(), app.device_status.winfo_reqheight())
        self.assertGreaterEqual(app.device_box.winfo_width(), app.device_box.winfo_reqwidth())
        self.select("cuda")
        self.assertEqual(ui.count_preference(), "cuda")
        (storage.settings_dir() / "count_device.json").write_text(json.dumps({"device": "invalid"}))
        self.assertEqual(ui.count_preference(), "auto")

    def test_detailed_error_does_not_hide_the_bottom_controls(self):
        app = self.app
        detail = "无法加载显卡运行库。" * 12
        self.probe.return_value = dict(CPU, reason=detail)
        app.show_options(1)
        app.options_window.geometry("370x490")
        self.root.update()
        self.wait()
        self.root.update()
        self.assertIn("查看详情", app.device_status.cget("text"))
        with patch("local_app.messagebox.showinfo") as info:
            app.device_status.event_generate("<Button-1>")
            self.assertIn(detail, info.call_args.args[1])
        panel = app.model.master
        for widget in panel.winfo_children():
            self.assertTrue(widget.winfo_ismapped())
            self.assertGreaterEqual(widget.winfo_height(), widget.winfo_reqheight())

    def test_auto_device_is_resolved_before_launch(self):
        for result in (GPU, CPU):
            self.probe.return_value = result
            with patch.object(self.app, "launch") as launch:
                self.app.toggle()
                self.wait()
                options, = launch.call_args.args
                self.assertEqual(options["device"], result["device"])
                self.assertEqual(options["workers"], 0)
                if result is CPU:
                    self.assertIn(CPU["reason"], self.app.device_status.cget("text"))
                    self.assertIn("CPU", self.app.device_status.cget("text"))

    def test_explicit_gpu_failure_never_runs_cpu_or_clears_last_results(self):
        self.probe.return_value = CPU
        self.select("cuda")
        self.app.results = [{"total_people": 18}]
        with patch.object(self.app, "launch") as launch, patch("local_app.messagebox.showerror") as error:
            self.app.toggle()
            self.wait()
            error.assert_called_once()
            self.assertIn(CPU["reason"], error.call_args.args[1])
            launch.assert_not_called()
        self.assertFalse(self.app.running)
        self.assertEqual(self.app.results, [{"total_people": 18}])

    def test_cancel_before_start(self):
        release = Event()
        self.addCleanup(release.set)
        self.probe.side_effect = lambda model: GPU if release.wait(5) else CPU
        with patch.object(self.app, "launch") as launch:
            self.app.toggle()
            self.assertTrue(self.app.running)
            self.app.toggle()
            self.assertFalse(self.app.running)
            release.set()
            self.wait()
            launch.assert_not_called()

    def test_old_result_cannot_enable_a_new_model(self):
        release = Event()
        self.addCleanup(release.set)
        def by_model(model):
            if model is None:
                release.wait(5)
                return GPU
            return CPU
        self.probe.side_effect = by_model
        self.app.show_options(1)
        self.root.update()
        self.app.use_model("changed.onnx", remember=False)
        self.wait()
        release.set()
        self.root.update()
        self.assertIn(CPU["reason"], self.app.device_status.cget("text"))
        self.assertNotIn("5070 Ti", self.app.device_status.cget("text"))

    def test_auto_worker_count_and_device_banner(self):
        with patch("local_app._run") as runner:
            self.app.toggle()
            self.wait()
            self.assertTrue(self.app.running)
            self.assertEqual(self.app.parallel, 1)
            self.assertIn("CUDA", self.app.status.cget("text"))
            self.assertEqual(runner.call_args.args[0]["device"], "cuda")
            for timer in self.root.tk.call("after", "info"):
                self.root.after_cancel(timer)

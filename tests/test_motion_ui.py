"""The motion filter is a screen-only option for the next batch."""
from pathlib import Path
import tkinter as tk
import unittest
from unittest.mock import patch

from local_app import App


class MotionUI(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(self.root.destroy)
        with patch("local_app.last_model", return_value=None):
            self.app = App(self.root)
        self.root.geometry("955x605")
        self.root.update()

    def options(self):
        app = self.app
        app.classify.set(False)
        gate = dict(roi=[], exclude_roi=[], line=[(0, 0), (1, 0)])
        with patch.object(app, "videos", [Path("sample.mp4")]), patch.object(app, "checked", {0}), \
                patch.object(app, "default_gate", gate), patch("orientation.get_orientation"), \
                patch("attributes.active_model", return_value=None):
            return app.settings()

    def test_screen_default_toggle_and_crossing(self):
        app = self.app
        self.assertTrue(app.motion_check.winfo_ismapped())
        self.assertIs(self.options()["moving_only"], True)
        app.motion_check.invoke()
        self.assertIs(self.options()["moving_only"], False)
        app.motion_check.invoke()
        app.count_mode.set("crossing")
        app.change_count_mode()
        self.root.update()
        self.assertFalse(app.motion_check.winfo_ismapped())
        self.assertIs(self.options()["moving_only"], False)
        app.count_mode.set("screen")
        app.change_count_mode()
        self.root.update()
        self.assertTrue(app.motion_check.winfo_ismapped())
        self.assertIs(self.options()["moving_only"], True)

    def test_locked_during_run(self):
        app = self.app
        app.running = True
        app.enable_controls()
        self.assertTrue(app.motion_check.instate(["disabled"]))
        app.motion_check.invoke()
        self.assertTrue(app.moving_only.get())
        app.running = False
        app.enable_controls()
        self.assertFalse(app.motion_check.instate(["disabled"]))

    def test_hint_fits_at_minimum_width(self):
        app = self.app
        app.motion_check.event_generate("<Enter>")
        self.root.update()
        hint, = [w for w in app.status.winfo_children() if w.winfo_ismapped()]
        self.assertGreaterEqual(hint.winfo_width(), hint.winfo_reqwidth())
        for phrase in ("固定", "3 帧", "横向", "纵向", "停下", "未判定"):
            self.assertIn(phrase, hint.cget("text"))

    def test_old_results_are_preserved_and_labelled_at_minimum_width(self):
        app = self.app
        app.run_mode = "screen"
        results = app.results = [{"total_people": 2}]
        for old, label in [(True, "仅移动行人"), (False, "含静止行人")]:
            app.run_moving_only = old
            app.moving_only.set(old)
            app.motion_check.invoke()
            self.root.update()
            self.assertIs(app.results, results)
            self.assertIn(label, app.rule.cget("text"))
            self.assertIn("重新统计", app.rule.cget("text"))
            self.assertEqual(app.review.cget("text"), "复核上次结果")
            for widget in [app.motion_check, app.rule, app.parallel_label]:
                self.assertTrue(widget.winfo_ismapped())
                self.assertGreaterEqual(widget.winfo_width(), widget.winfo_reqwidth())
            app.motion_check.invoke()
            self.assertNotIn("重新统计", app.rule.cget("text"))
            self.assertEqual(app.review.cget("text"), "复核与修正")

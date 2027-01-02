"""Clip stitching is opt-in for undated clips and never crosses a skipped row."""
from pathlib import Path
import tkinter as tk
import unittest
from unittest.mock import patch

from PIL import Image

from local_app import App
from presence import empty_motion


class ClipSettingsTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(self.root.destroy)
        self.enterContext(patch("local_app.read_first", return_value=Image.new("RGB", (320, 180))))
        self.enterContext(patch("orientation.get_orientation"))
        self.enterContext(patch("attributes.active_model", return_value=None))
        with patch("local_app.last_model", return_value=None):
            self.app = App(self.root)
        self.root.geometry("955x605")
        self.app.classify.set(False)
        self.app.load_videos([Path(f"{i}.mp4") for i in range(8)])
        self.root.update()

    def select_mode(self, label):
        self.app.stitch_box.set(label)
        self.app.stitch_box.event_generate("<<ComboboxSelected>>")
        self.root.update()

    def test_smallest_settings_window_and_disabled_modes(self):
        app = self.app
        app.show_options(0)
        app.options_window.geometry("370x490")
        self.root.update()
        self.assertEqual(app.stitch_box.get(), "自动判断")
        for label, value in (("自动判断", "auto"), ("已确认连续", "continuous"), ("逐段统计", "off")):
            self.select_mode(label)
            self.assertEqual(app.settings()["stitch_mode"], value)
            for widget in (app.screen_options, app.stitch_box, app.stitch_hint):
                self.assertTrue(widget.winfo_ismapped())
                self.assertGreaterEqual(widget.winfo_width(), widget.winfo_reqwidth())
                self.assertGreaterEqual(widget.winfo_height(), widget.winfo_reqheight())
        self.select_mode("已确认连续")
        app.running = True
        app.enable_controls()
        self.assertTrue(app.stitch_box.instate(["disabled"]))
        app.running = False
        app.enable_controls()
        self.assertTrue(app.stitch_box.instate(["!disabled", "readonly"]))
        app.motion_check.invoke()
        self.root.update()
        self.assertFalse(app.stitch_box.winfo_ismapped())
        self.assertEqual(app.settings()["stitch_mode"], "off")
        app.motion_check.invoke()
        self.assertEqual(app.settings()["stitch_mode"], "continuous")
        app.count_mode.set("crossing")
        app.change_count_mode()
        self.root.update()
        self.assertFalse(app.stitch_box.winfo_ismapped())
        self.assertEqual(app.settings()["stitch_mode"], "off")
        self.assertGreaterEqual(app.cross_options.winfo_height(), app.cross_options.winfo_reqheight())

    def test_axis_label_and_unmodified_previous_totals(self):
        app = self.app
        app.run_mode = "screen"
        app.run_axis = "down"
        app.run_moving_only = True
        app.results = [{"total_people": 7}]
        for idx, label in enumerate(("向下为正，向上为反", "向上为正，向下为反",
                                     "向右为正，向左为反", "向左为正，向右为反")):
            app.axis.current(idx)
            app.axis.event_generate("<<ComboboxSelected>>")
            self.root.update()
            self.assertIn(label, app.rule.cget("text"))
            self.assertEqual(idx != 0, "重新统计" in app.rule.cget("text"))
            self.assertEqual(app.results[0]["total_people"], 7)
            for w in (app.rule, app.parallel_label):
                self.assertGreaterEqual(w.winfo_width(), w.winfo_reqwidth())

    def test_selected_offsets_and_fresh_batch(self):
        app = self.app
        self.assertEqual(app.settings()["stitch_breaks"], [])
        app.checked = {1, 2, 4, 7}
        for mode in ("自动判断", "已确认连续"):
            self.select_mode(mode)
            options = app.settings()
            self.assertEqual(options["videos"], [app.videos[i] for i in [1, 2, 4, 7]])
            self.assertEqual(options["stitch_breaks"], [2, 3])
        app.load_videos([Path("new.mp4")])
        self.assertEqual(app.settings()["stitch_mode"], "auto")
        self.assertEqual(app.settings()["stitch_breaks"], [])

    def test_corrected_done_replaces_clip_counts_without_extra_completion(self):
        app = self.app
        app.checked = {2, 3}
        with patch("local_app.threading.Thread"), patch.object(self.root, "after"):
            app.launch(app.settings())

        def result(index, count):
            motion = empty_motion()
            motion["forward"]["unknown"] = count
            return dict(index=index, video=app.run_videos[index].name, state="done",
                        completed=index + 1, frame=15, frames=15, motion=motion,
                        total_people=count, male=0, female=0, unknown=count, back=0, error="")

        first, duplicate = result(0, 1), result(1, 2)
        app.on_progress(first)
        app.on_progress(duplicate)
        self.assertEqual(app.counts["总人数"].cget("text"), "3")
        # An extended track may also change the first clip's direction.
        directions = empty_motion()
        directions["reverse"]["unknown"] = 1
        first = dict(first, completed=2, motion=directions)
        app.on_progress(first)
        corrected = dict(result(1, 1), stitched_count=1)
        app.on_progress(corrected)
        with patch.object(app, "save_report"):
            app.finish("done", [first, corrected])
        self.assertEqual(app.counts["总人数"].cget("text"), "2")
        self.assertEqual(app.directions["forward"]["unknown"], 1)
        self.assertEqual(app.directions["reverse"]["unknown"], 1)
        self.assertEqual(app.table.set("3", "all"), "1")
        self.assertEqual(app.bar["value"], 100)
        self.assertIn("完成 2", app.queue_counter.cget("text"))
        self.assertIn("跨段去重 1 条", app.status.cget("text"))
        self.select_mode("逐段统计")
        self.assertIn("重新统计", app.rule.cget("text"))
        self.assertEqual(app.review.cget("text"), "复核上次结果")

"""Exercise actual Tk controls at the oldest supported dialog sizes when available."""
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app_help
import app_menu
import app_update
import attributes
import attributes_ui
import local_app
import storage
from quick_ui import QuickTraining
from training_ui import Training, choose_history, run_task


def inventory(male=0, female=0, conflicts=0):
    return dict(male=male, female=female, video_male=0, video_female=0, photo_male=male,
                photo_female=female, pending=2, small=0, duplicates=1, conflicts=conflicts,
                invalid=0, unknown=3)


class TrainingControlsTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(storage, "DATA_ROOT", root / "Flow26Data"))
        self.enterContext(patch.object(attributes, "ACTIVE", storage.settings_dir() / "attributes.json"))
        self.project = storage.ensure_project(storage.training_project())

    def test_manual_worker_uses_the_deployed_detector_for_comparison(self):
        messages = Queue()
        with patch("quick_training._train_detector") as compare:
            run_task("train", self.project, dict(weights="active.onnx", include_unreviewed=True), Event(), messages)
            self.assertEqual(compare.call_args.args[:2], (self.project, "active.onnx"))
            self.assertTrue(compare.call_args.kwargs["include_unreviewed"])
            self.assertFalse(dict(messages.queue)["model"]["activate"])

    def test_crop_counts_and_exclusions_explain_disabled_training(self):
        self.assertIn("男 2 张", attributes_ui.needed(inventory(2, 6)))
        self.assertNotIn("女", attributes_ui.needed(inventory(2, 6)))
        self.assertIn("标签冲突", attributes_ui.needed(inventory(4, 4, 1)))
        self.assertIn("可训练", attributes_ui.needed(inventory(4, 4)))

    def test_choose_history_recognizes_old_installations_and_photo_folders(self):
        install = self.project.parents[2] / "old-install"
        project = install / "Flow26Data" / "Training" / "Default"
        photos = project / "attribute_photos"
        photos.mkdir(parents=True)
        for folder in (install, install / "Flow26Data", project.parent):
            with patch("training_ui.filedialog.askdirectory", side_effect=[str(folder), str(project)]) as picker:
                self.assertEqual(Path(choose_history(None)), project)
                self.assertEqual(picker.call_args.kwargs["initialdir"], str(project.parent))
        with patch("training_ui.filedialog.askdirectory", return_value=str(photos)):
            self.assertEqual(choose_history(None), project)

    def test_imbalance_and_per_class_validation(self):
        self.assertEqual(attributes_ui.balance_advice(inventory(4, 8)), "")
        self.assertIn("男样本", attributes_ui.balance_advice(inventory(4, 9)))
        self.assertIn("女样本", attributes_ui.balance_advice(inventory(7, 0)))
        scores = dict(male=dict(recall=.5), female=dict(recall=1.0))
        detail = attributes_ui.version_detail(dict(before=scores, after=scores, reason="保留原模型"))
        for text in ("男召回率 50.0%", "女召回率 100.0%", "保留原模型"):
            self.assertIn(text, detail)
        self.assertTrue(attributes_ui.version_detail({}))

    def test_selection_only_delete_and_undo_preserve_labels(self):
        editor = object.__new__(Training)
        editor.task, editor.history, editor.selected = None, [], 0
        editor.boxes = [[0, 0, 12, 22], [20, 21, 55, 62]]
        editor.tags, editor.hints = ["male", "female"], ["unknown", "unknown"]
        editor.select_box = Mock()
        editor.delete_box(0)
        self.assertEqual((editor.tags, editor.boxes), (["female"], [[20, 21, 55, 62]]))
        editor.undo()
        self.assertEqual(editor.tags, ["male", "female"])
        editor.task = "train"
        editor.delete_box(0)
        self.assertEqual(len(editor.boxes), 2)

    def gui(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(self.root.destroy)
        local_app.theme(self.root)
        self.errors = []
        self.root.report_callback_exception = lambda kind, exc, tb: self.errors.append(str(exc))
        self.root.update()

    def wait_for(self, predicate):
        deadline = time.monotonic() + 6
        while predicate() and not self.errors and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.01)
        self.root.update()
        self.assertEqual(self.errors, [])
        self.assertFalse(predicate(), "worker did not finish")

    def visible(self, *buttons):
        self.root.update()
        for b in buttons:
            self.assertTrue(b.winfo_viewable(), str(b))
            self.assertGreaterEqual(b.winfo_height(), b.winfo_reqheight()-1, str(b))
            self.assertGreaterEqual(b.winfo_width(), b.winfo_reqwidth()-1, str(b))

    def test_settings_help_and_update_commands(self):
        self.gui()
        app = SimpleNamespace(root=self.root, running=False, show_options=Mock())
        button = app_menu.SettingsMenu(self.root, app)
        button.pack()
        self.visible(button)
        for tab, title in enumerate(("统计设置", "模型与机位")):
            button.menu.invoke(title)
            app.show_options.assert_called_with(tab)
        with patch.object(app_help, "open_help") as guide:
            for topic in app_help.TOPICS:
                button.guides.invoke(topic)
                guide.assert_called_with(self.root, topic)
            self.root.focus_force()
            self.root.event_generate("<F1>")
            self.root.update()
            guide.assert_called_with(self.root)
        with patch.object(app_menu.messagebox, "showinfo") as about:
            button.menu.invoke("版本与署名")
            self.assertIn(local_app.CREDIT, about.call_args.args[1])
            self.assertIn(app_update.CURRENT, about.call_args.args[1])
        button.refresh_update()
        self.assertTrue(button.auto.get())
        button.updates.invoke("启动时自动检查更新")
        self.assertFalse(app_update.auto_enabled())
        with patch.object(app_update, "check_now") as check:
            button.updates.invoke("立即检查更新")
            check.assert_called_once_with(self.root)
        with patch.object(app_update, "set_auto_enabled", side_effect=OSError("只读")), \
                patch.object(app_menu.messagebox, "showerror") as error:
            button.updates.invoke("启动时自动检查更新")
            self.assertFalse(button.auto.get())
            error.assert_called_once()
        app.running = True
        button.refresh()
        button.refresh_update()
        self.assertEqual(button.menu.entrycget("统计设置", "state"), "disabled")
        self.assertEqual(button.menu.entrycget("模型与机位", "state"), "disabled")
        self.assertEqual(button.updates.entrycget(0, "state"), "disabled")
        self.assertEqual(self.errors, [])

    def test_sample_preflight_refresh_import_and_version_controls(self):
        self.gui()
        self.enterContext(patch.object(attributes, "BALANCED", self.project / "balanced.onnx"))
        attributes.BALANCED.touch()
        scan = self.enterContext(patch.object(attributes, "sample_inventory", return_value=inventory(1, 2)))
        window = attributes_ui.AttributeWindow(self.root, self.project, Mock(), None)
        window.win.geometry("690x520")
        self.wait_for(lambda: window.job)
        self.assertTrue(window.train.instate(["disabled"]))
        self.assertIn("男 3 张", window.summary.cget("text"))
        self.visible(window.train, window.cancel, window.help,
                     *(b for b in window.buttons if b.cget("text") in
                       {"选照片", "选文件夹", "合入往期项目", "标注录像", "重新检查"}))
        scan.return_value = inventory(4, 4)
        with patch("attributes_ui.filedialog.askopenfilenames", return_value=("1.jpg", "2.jpg")), \
                patch("attributes_ui.messagebox.askokcancel", return_value=True), \
                patch.object(attributes, "import_photos", return_value=(2, 0, 0)) as photos:
            window.photos("male", False)
            self.wait_for(lambda: window.job)
            self.assertEqual(photos.call_args.args[1:], (["1.jpg", "2.jpg"], "male"))
        self.assertFalse(window.train.instate(["disabled"]))
        window.tabs.select(1)
        self.visible(window.extra, window.apply, window.reset, window.balanced, window.empty)
        self.assertTrue(window.apply.instate(["disabled"]))
        self.assertTrue(window.reset.instate(["disabled"]))
        with patch.object(attributes, "_set_active") as activate:
            window.extra.invoke()
            self.wait_for(lambda: window.job)
            activate.assert_called_once_with(attributes.EXTRA)
            with patch.object(attributes, "active_model", return_value=attributes.BALANCED):
                window.balanced.invoke()
                self.wait_for(lambda: window.job)
                activate.assert_called_with(attributes.BALANCED)
                self.assertIn("轮廓辅助", window.active.cget("text"))
                self.assertTrue(window.balanced.instate(["disabled"]))
        scan.return_value = inventory(4, 4, 2)
        window.start("scan")
        self.wait_for(lambda: window.job)
        self.assertTrue(window.train.instate(["disabled"]))
        window.close()

    def test_train_button_follows_the_visible_tab_and_skips_rejected_model(self):
        self.gui()
        trainer = Training(tk.Toplevel(self.root), Mock(), None)
        trainer.win.geometry("900x580")
        self.wait_for(lambda: trainer.task)
        self.visible(trainer.action, trainer.help, trainer.credit, *trainer.buttons)
        self.assertTrue(trainer.action.instate(["disabled"]))
        trainer.tags, trainer.hints = ["unknown"] * 4, ["female"] * 4
        trainer.refresh()
        self.assertIn("逐人核对", trainer.annotation_tip.cget("text"))
        trainer.show_hints.set(False)
        trainer.toggle_hints()
        self.assertTrue(trainer.accept.instate(["disabled"]))
        trainer.accept.invoke()
        self.assertEqual(trainer.tags, ["unknown"] * 4)
        trainer.samples = [dict(reviewed=True, boxes=[], frame=i, video="clip", attributes=[]) for i in range(4)]
        trainer.reviewed = 4
        trainer.update_tag_stats()
        trainer.refresh()
        self.assertTrue(trainer.action.instate(["disabled"]))
        self.assertIn("缺少行人框", trainer.readiness.get())
        trainer.samples[0]["boxes"] = [[1, 2, 20, 34]]
        trainer.update_tag_stats()
        trainer.refresh()
        self.assertFalse(trainer.action.instate(["disabled"]))
        trainer.tabs.select(2)
        self.root.update()
        self.assertEqual(trainer.action.cget("text"), "训练男女分类")
        with patch.object(trainer, "train_attributes") as train:
            trainer.action.invoke()
            train.assert_called_once()
        trainer.task, trainer.stop = "train", Event()
        trainer.events.put(("model", dict(detector="rejected.onnx", activate=False,
                           validation=dict(activate=False, message="未通过验证"))))
        with patch("training_ui.messagebox.showinfo") as notify:
            trainer.poll()
            notify.assert_called_once()
        trainer.on_ready.assert_not_called()
        trainer.destroy()
        quick = QuickTraining(tk.Toplevel(self.root), Mock(), None, [], self.project)
        quick.win.geometry("900x580")
        self.visible(quick.action, quick.help, quick.credit, *quick.buttons)
        quick.present(dict(samples=[], pending=[], male=0, female=0, errors=["验证出错"],
                           status="error", detector="not-ready.onnx", validation={}, activate=False))
        self.assertEqual(quick.phase.get(), "请检查训练数据")
        quick.on_ready.assert_not_called()
        quick.destroy()

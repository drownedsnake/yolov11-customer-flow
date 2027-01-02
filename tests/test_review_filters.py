"""Filtered review always edits the original event and exports the full ledger."""
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from openpyxl import load_workbook

from report_ui import _Review, _next_unknown, _unknown_ids
from reporting import _events, write_flow_report


def clip(name, labels, mode="screen"):
    direction = "screen" if mode == "screen" else "reverse"
    return dict(video=name, count_mode=mode, video_seconds=10, decoded_frames=250,
                events=[(name, direction, i+1, 25*(i+1), i+1, None, 50, 100, label, None,
                         "back" if label == "back" else "front", "unknown" if label == "back" else label,
                         "forward" if label == "unknown" else "unknown")
                        for i, label in enumerate(labels)])


class ReviewFilters(unittest.TestCase):
    def test_unknown_appearance_is_distinct_from_unknown_movement(self):
        row = clip("A", ["male", "unknown", "female", "unknown", "back"])
        row["edits"] = {1: ("screen", "unknown", False), 2: ("screen", "unknown", True)}
        self.assertEqual(_unknown_ids(_events(row)), [2, 3, 4])

    def test_global_next_wraps_around_and_skips_empty_clips(self):
        groups = [[], [1, 3], [], [0]]
        self.assertEqual(_next_unknown(groups, 1, 1), (1, 3))
        self.assertEqual(_next_unknown(groups, 1, 3), (3, 0))
        self.assertEqual(_next_unknown(groups, 3, 0), (1, 1))
        self.assertEqual(_next_unknown(groups, 2, -1), (3, 0))
        self.assertEqual(_next_unknown([[2, 4]], 0, 4), (0, 2))
        self.assertIsNone(_next_unknown([[1], []], 0, 1))
        self.assertIsNone(_next_unknown([[], []], 1, -1))


class ReviewWindowTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(self.root.destroy)
        self.root.withdraw()
        self.enterContext(patch.object(_Review, "_start_render"))
        self.export = Mock()

    def open(self, *rows):
        window = tk.Toplevel(self.root)
        review = _Review(window, rows, None, self.export)
        window.geometry("1000x600")
        review.only_unknown.set(True)
        review.filter_changed()
        self.root.update()
        return review

    def test_filter_pick_edit_cross_clip_undo_and_export(self):
        first = clip("A", ["male", "unknown", "female", "unknown"])
        other = clip("B", ["unknown"])
        ui = self.open(first, {"video": "bad", "error": "failure"}, other)
        self.assertEqual(ui.table.get_children(), ("1", "3"))
        self.assertIn("未判定计入总人数", ui.tally.get())
        self.assertEqual(ui.table.set("1", "direction"), "正向")
        ui.label.set("女")
        ui.only_unknown.set(False)
        ui.filter_changed()
        self.assertTrue(ui.only_unknown.get())
        self.assertEqual(ui.label.get(), "女")
        ui.table.selection_set("3")
        self.root.update()
        self.assertEqual(ui.selected, 1)
        ui.video.current(1)
        ui.select_clip()
        self.assertEqual(ui.video.current(), 0)
        self.assertEqual(ui.label.get(), "女")
        ui.apply()
        self.root.update()
        self.assertEqual(ui.table.get_children(), ("3",))
        self.assertEqual(ui.selected, 3)
        self.assertEqual(ui.row["edits"], {1: ("screen", "female", True)})
        ui.remove()
        self.assertEqual(ui.table.get_children(), ())
        self.assertIsNone(ui.selected)
        ui.next_unknown()
        self.assertEqual((ui.clip, ui.selected), (1, 0))
        ui.undo()
        self.assertEqual((ui.clip, ui.selected), (0, 3))
        ui.save()
        rows = self.export.call_args.args[1]
        ui.undo()
        self.assertEqual(rows[0]["edits"], {1: ("screen", "female", True)})
        self.assertEqual(ui.row["edits"], {})
        self.assertNotIn("edits", first)
        self.assertEqual(len(rows), 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.xlsx"
            write_flow_report(rows, path)
            workbook = load_workbook(path, read_only=True)
            try:
                total = list(workbook["汇总"].values)[-1]
                self.assertEqual(total[5:9], (5, 0, 2, 1))
                self.assertEqual(total[12], 2)
            finally:
                workbook.close()

    def test_unknown_filter_includes_only_unclassified_rear_or_turning_people(self):
        row = clip("A", ["back", "unknown", "back"])
        row["events"][0] = row["events"][0][:10]  # Old back bucket, no appearance.
        row["events"][1] = (*row["events"][1][:10], "unknown", "female", "reverse")
        row["events"][2] = (*row["events"][2][:10], "back", "male", "forward")
        ui = self.open(row)
        self.assertEqual(ui.table.get_children(), ("0",))
        self.assertEqual((ui.table.set("0", "facing"), ui.label.get()), ("背面", "未判定"))
        self.assertIn("其中背面 2", ui.status.get())
        self.assertIn("女 1", ui.status.get())
        ui.label.set("女")
        ui.apply()
        self.assertEqual(ui.table.get_children(), ())
        self.assertIn("其中背面 2", ui.status.get())
        self.assertIn("女 2", ui.status.get())
        ui.only_unknown.set(False)
        ui.filter_changed()
        self.assertEqual(ui.table.set("0", "facing"), "背面")
        self.assertEqual(ui.table.set("1", "label"), "女")
        self.assertEqual(ui.table.set("2", "label"), "男")
        ui.undo()
        self.assertEqual(ui.label.get(), "未判定")
        self.assertNotIn("edits", row)

    def test_crossing_direction_add_remove_and_undo(self):
        ui = self.open(clip("A", ["male", "unknown"], "crossing"))
        ui.direction.set("正向")
        ui.apply()
        ui.frame.set("150")
        ui.add()
        ui.frame.set("170")
        ui.add()
        ui.table.selection_set("2")
        self.root.update()
        self.assertEqual(ui.selected, 2)
        ui.remove()
        self.assertEqual([e[3] for e in ui.row["additions"]], [170])
        ui.undo()
        self.assertEqual([e[3] for e in ui.row["additions"]], [150, 170])
        self.assertEqual(ui.row["edits"], {1: ("forward", "unknown", True)})
        ui.label.set("男")
        ui.apply()
        ui.undo()
        self.assertEqual(ui.row["additions"][0][8], "unknown")
        ui.undo()
        ui.undo()
        self.assertEqual(ui.row["additions"], [])
        ui.undo()
        self.assertEqual(ui.row["edits"], {})

    def test_empty_filter_and_invalid_actions_have_feedback(self):
        ui = self.open(clip("A", ["female", "male"]))
        self.assertTrue(ui.apply_button.instate(["disabled"]))
        ui.apply()
        self.assertIn("请先选中", ui.notice.get())
        ui.next_unknown()
        self.assertIn("没有未判定", ui.notice.get())
        ui.only_unknown.set(False)
        ui.filter_changed()
        ui.frame.set("200")
        ui.remove()
        self.assertIn("帧号已变更", ui.notice.get())
        self.assertEqual(ui.row["edits"], {})
        with patch("report_ui.messagebox.showwarning") as warn:
            ui.frame.set("0")
            ui.apply()
            warn.assert_called_once()
        self.assertEqual(ui.row["edits"], {})

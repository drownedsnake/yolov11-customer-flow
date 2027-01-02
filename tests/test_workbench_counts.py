"""Live, clip and batch appearance metrics use the same non-overlapping buckets."""
import tkinter as tk
import unittest
from unittest.mock import patch

from local_app import App, preview_text, screen_counts


def snapshot(total, male, female, unknown, back, splits):
    motion = {direction: dict(zip(("male", "female", "unknown"), values))
              for direction, values in zip(("forward", "reverse", "unknown"), splits)}
    return dict(index=0, frame=120, frames=160, state="running", video="clip.mp4", completed=0,
                total_people=total, male=male, female=female, unknown=unknown, back=back, motion=motion)


class WorkbenchCounts(unittest.TestCase):
    def test_rear_never_counted_twice_or_distributed_by_ratio(self):
        self.assertIn("2 人", preview_text(dict(male=0, female=1, unknown=1, back=2)))
        self.assertEqual(screen_counts(dict(total_people=12, male=0, female=10, back=2, unknown=0)),
                         dict(male=0, female=10, unknown=2))
        self.assertEqual(screen_counts(dict(total_people=3, male=0, female=3, back=2, unknown=0)),
                         dict(male=0, female=3, unknown=0))

    def test_superseded_screen_counts_are_replaced_in_header_and_queue(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        with patch("local_app.last_model", return_value=None):
            app = App(root)
        app.run_indices, app.run_videos, app.parallel = [0], ["clip.mp4"], 1
        app.table.insert("", "end", iid="0", values=("clip.mp4", "等待中", "—", "—", "—", "—", "—"))
        app.table.selection_set("0")
        first = snapshot(334, 66, 65, 90, 113, [(19, 8, 10), (52, 20, 22), (79, 49, 75)])
        second = snapshot(743, 161, 110, 219, 253, [(47, 20, 31), (100, 49, 47), (182, 94, 173)])
        for record, expected, width in [(first, (334, 150, 77, 107, 113), 955),
                                        (first, (334, 150, 77, 107, 113), 1168),
                                        (second, (743, 329, 163, 251, 253), 1170),
                                        (second, (743, 329, 163, 251, 253), 1280)]:
            root.geometry(f"{width}x605")
            root.update()
            app.on_progress(record)
            app.on_progress(record)
            root.update()
            self.assertEqual(tuple(int(app.counts[key].cget("text"))
                                   for key in ("总人数", "男", "女", "未判定", "背面")), expected)
            self.assertEqual(tuple(int(app.table.set("0", key))
                                   for key in ("all", "male", "female", "unknown", "back")), expected)
            self.assertEqual(app.directions, record["motion"])
            self.assertIn("unknown", app.table["displaycolumns"])
            self.assertEqual("back" in app.table["displaycolumns"], width >= 1170)
            self.assertEqual(app.table.xview(), (0.0, 1.0))

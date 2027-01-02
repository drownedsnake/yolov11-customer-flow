"""Shares are over classified appearances, never including unclassified people."""
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import patch

from openpyxl import load_workbook

from local_app import App, appearance_text
from reporting import merge_legacy, write_flow_report


class AppearanceShares(unittest.TestCase):
    def test_rates_show_coverage_and_absent_denominators(self):
        self.assertEqual(appearance_text(0, 0, 0), "已判定中  男 —    女 —     ·     判定覆盖率 —")
        self.assertIn("男 —    女 —", appearance_text(0, 0, 4))
        self.assertIn("判定覆盖率 0.0%", appearance_text(0, 0, 4))
        self.assertIn("男 0.0%    女 100.0%", appearance_text(0, 7, 7))
        self.assertEqual(appearance_text(37, 26, 79), "已判定中  男 58.7%    女 41.3%     ·     判定覆盖率 79.7%")

    def test_dashboard_both_modes_reset_and_fit(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        self.addCleanup(root.destroy)
        with patch("local_app.last_model", return_value=None):
            app = App(root)
        root.geometry("955x605")
        for mode in ("screen", "crossing"):
            app.count_mode.set(mode)
            app.change_count_mode()
            app.set_counts(2, 3, 1, 3, 1, 4)
            root.update()
            self.assertEqual(app.shares.cget("text"), appearance_text(1, 3, 5))
            self.assertGreaterEqual(app.shares.winfo_width(), app.shares.winfo_reqwidth())
            app.set_counts(0, 0)
            self.assertEqual(app.shares.cget("text"), appearance_text(0, 0, 0))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "report.xlsx"

    def rows(self, path):
        book = load_workbook(path)
        self.addCleanup(book.close)
        ws = book["男女比例"]
        self.assertEqual(ws["G3"].number_format, "0.0%")
        return {row[0]: row[1:] for row in list(ws.values)[2:]}

    def test_screen_aggregate_uses_reviewed_counts_across_videos_once(self):
        def event(pose, label):
            return ("a", "screen", 1, 1, 0, None, 30, 40, label, .9, pose, label, "forward")
        first = dict(video="a", count_mode="screen", events=[event("back", "male"), event("front", "male")])
        second = dict(video="b", count_mode="screen", events=[event("side", "unknown"),
                      event("unknown", "female"), event("back", "male"), event("front", "male")],
                      edits={2: ("screen", "female", True), 3: ("screen", "male", False)},
                      additions=[event("front", "unknown")])
        write_flow_report([first, second], self.path, adjust=True)
        rows = self.rows(self.path)
        self.assertEqual(set(rows), {"总体", "正面", "侧面", "背面", "朝向未定"})
        self.assertEqual(rows["总体"][:5], (6, 2, 2, 2, 4))
        self.assertAlmostEqual(rows["总体"][5], 4/6)
        self.assertEqual(rows["总体"][6:], (.5, .5))
        self.assertEqual(rows["背面"], (2, 1, 1, 0, 2, 1, .5, .5))
        self.assertEqual(rows["侧面"], (1, 0, 0, 1, 0, 0, "—", "—"))
        self.assertEqual(rows["朝向未定"], (1, 0, 1, 0, 1, 1, 0, 1))
        dest = self.path.with_name("merged.xlsx")
        merge_legacy([self.path], dest)
        self.assertEqual(self.rows(dest), rows)

    def test_crossing_and_zero_do_not_create_facing_rows(self):
        write_flow_report([dict(video="q", events=[])], self.path)
        self.assertEqual(self.rows(self.path), {"总体": (0, 0, 0, 0, 0, "—", "—", "—")})

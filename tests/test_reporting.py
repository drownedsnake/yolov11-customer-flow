import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openpyxl import Workbook, load_workbook

from report_ui import _manual, _preview, _snapshot, _source_file
from reporting import DETAIL, SUMMARY, merge_legacy, write_flow_report


def sample(name="clip.mp4", start="2026-12-29 23:59:30", seconds=90):
    return dict(video=name, start_time=start, video_seconds=seconds, decoded_frames=900,
                events=[(name, "forward", 1, 21, 2, None, 50., 24., "female", 0.91),
                        (name, "reverse", 2, 302, 30.1, None, 25., 52., "male", 0.82),
                        (name, "reverse", 3, 392, 39.1, None, 22., 55., "unknown", None)])


def data(ws, row):
    return [cell.value for cell in ws[row]]


class FlowReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "客流 汇总.xlsx"

    def write(self, results, **kwargs):
        self.assertEqual(write_flow_report(results, self.path, **kwargs), self.path)
        return load_workbook(self.path)

    def test_cross_midnight_and_per_camera_back_mapping(self):
        wb = self.write([sample()], place="大融城", back_direction="reverse")
        self.assertEqual(wb.sheetnames[:3], ["汇总", "2026-12-29", "2026-12-30"])
        self.assertEqual(data(wb["汇总"], 2)[:12], SUMMARY[:12])
        self.assertEqual(data(wb["2026-12-29"], 2)[:5], DETAIL)
        self.assertEqual(data(wb["汇总"], 3)[4:9], [.5, 1, 0, 1, 0])
        self.assertEqual(data(wb["汇总"], 4)[4:9], [1, 2, 2, 0, 1])
        self.assertEqual(data(wb["汇总"], 5)[4:15], [1.5, 3, 2, 1, 1, 120, 2, .67, 1, 1, 2])
        self.assertEqual(data(wb["过线明细"], 5)[6], "2026-12-30 00:00:09.100")
        self.assertEqual(data(wb["视频明细"], 3)[7:14], [3, 2, 1, 1, 1, 1, 2])

    def test_no_invented_timestamps_or_back_and_unknown_for_old_events(self):
        source = sample(start=None, seconds=0)
        source["events"] = [e[:8] for e in source["events"]]
        wb = self.write([source])
        self.assertEqual(data(wb["汇总"], 3)[4:13], [None, 3, None, 0, 0, None, None, None, 3])
        self.assertIsNone(wb["过线明细"]["G3"].value)
        self.assertIsNone(wb["过线明细"]["L3"].value)
        self.assertEqual(wb["过线明细"]["F3"].value, 2)

    def test_midnight_long_zero_count_and_failed_clips(self):
        row = sample(start="2026-10-01 23:59:00", seconds=86460)
        row["events"] = []
        wb = self.write([row, {"video": "lost.mp4", "error": "broken"}])
        self.assertEqual(wb["汇总"]["E5"].value, 1441)
        self.assertNotIn("2026-10-03", wb.sheetnames)
        self.assertEqual(wb["视频明细"]["B4"].value, "失败")
        self.assertEqual(wb["异常记录"]["A3"].value, "lost.mp4")
        self.assertEqual(wb["过线明细"].max_row, 2)
        wb = self.write([{"video": "lost.mp4", "error": "broken"}])
        self.assertIn("无有效", wb["汇总"]["A3"].value)

    def test_numeric_details_are_not_formulas_and_injection_safe(self):
        wb = self.write([sample(name="=SUM(1,2)", start=None)], place="=NOTAFORMULA")
        for cell in (wb["过线明细"]["A3"], wb["视频明细"]["A3"], wb["汇总"]["B3"]):
            self.assertEqual(cell.data_type, "s")
        self.assertIsInstance(wb["汇总"]["K3"].value, (int, float))

    def test_adjusted_optional_original_counts_unchanged(self):
        row = sample(start=None, seconds=75)
        row["events"] = [row["events"][0]] * 121
        wb = self.write([row], adjust=True, back_direction="forward")
        self.assertEqual(data(wb["汇总"], 3)[5:9], [121, 121, 121, 0])
        self.assertEqual(data(wb["汇总"], 3)[15:19], [81, 81, 81, 0])
        self.assertEqual(data(wb["汇总"], 4)[19:22], [3888, 64.8, 64.8])
        self.assertNotIn("修正总人数", data(self.write([row])["汇总"], 2))

    def test_review_audit_keeps_original_events(self):
        orig = sample(start=None)
        row = _snapshot([orig])[0]
        row["edits"][0] = ("reverse", "unknown", True)
        row["edits"][1] = ("reverse", "male", False)
        row["additions"].append(_manual(row, 601, "reverse", "female"))
        wb = self.write([row], back_direction="reverse")
        self.assertEqual(data(wb["汇总"], 3)[5:9], [3, 3, 1, 0])
        self.assertEqual(data(wb["汇总"], 3)[12:15], [2, 0, 3])
        self.assertEqual(data(wb["过线明细"], 3)[12:], ["已复核", "正向", "女"])
        self.assertEqual(wb["过线明细"]["B4"].value, "否")
        self.assertEqual(wb["过线明细"]["M6"].value, "补录")
        self.assertEqual(wb["过线明细"]["F6"].value, 60)
        self.assertNotIn("edits", orig)
        with self.assertRaises(ValueError):
            _manual(row, 901, "reverse", "male")

    def test_atomic_and_cancel(self):
        stop = threading.Event()
        self.path.write_bytes(b"prior")
        with patch("reporting.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.write([sample()])
        stop.set()
        with self.assertRaises(InterruptedError):
            self.write([sample()], stop=stop)
        stop = Mock()
        stop.is_set.side_effect = [False] * 6 + [True] * 10
        with self.assertRaises(InterruptedError):
            self.write([sample()], stop=stop)
        self.assertEqual(self.path.read_bytes(), b"prior")
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_legacy_csv_adjacent_intervals_gbk_and_thresholds(self):
        csv = self.folder / "2026年12月26日.csv"
        csv.write_text("人流数据明细\n时间,总人数,背面人数,女性人数,男性人数\n"
                       "09:00,79,23,45,34\n09:02,80,10,10,70\n09:06,120,22,30,90\n"
                       "09:09,121,30,60,61\n合计,400,85,145,255\n", encoding="gbk")
        backup = csv.read_bytes()
        errors = self.folder / "无效.xlsx"
        errors.write_bytes(b"bad data")
        info = merge_legacy([csv, csv, errors], self.path, place="百货", adjust=True)
        self.assertEqual((info["success_count"], info["error_count"]), (1, 1))
        wb = load_workbook(self.path)
        self.assertEqual(data(wb["汇总"], 3)[4:9], [12, 400, 85, 145, 255])
        self.assertEqual(data(wb["汇总"], 3)[15:19], [310, 67, 115, 195])
        self.assertEqual(data(wb["2026-12-26"], 4)[10:14], [60, 8, 8, 52])
        self.assertEqual(csv.read_bytes(), backup)

    def test_legacy_positional_excel_and_repeated_table_safeguards(self):
        xlsx = self.folder / "old.xlsx"
        wb = Workbook()
        wb.active.append(["序号", "时段", "合计人次", "背面", "女", "男"])
        wb.active.append([1, datetime(2026, 12, 11, 10), 12, 2, 5, 4])
        wb.save(xlsx)
        with self.assertRaises(ValueError):
            merge_legacy([xlsx], xlsx)
        merge_legacy([xlsx], self.path)
        self.assertEqual(data(load_workbook(self.path)["汇总"], 3)[4:13], [5, 12, 2, 5, 4, 144, 2.4, 1, 3])
        dest = self.folder / "again.xlsx"
        merge_legacy([self.path], dest)
        self.assertEqual(load_workbook(dest)["汇总"]["F3"].value, 12)
        with self.assertRaises(FileExistsError):
            merge_legacy([xlsx], dest)

    def test_preview_gate_and_valid_file_only(self):
        clip = self.folder / "test.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 5, (100, 100))
        for _ in range(3):
            writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
        writer.release()
        self.assertEqual(_source_file(self.folder, clip.name), clip)
        self.assertIsNone(_source_file(self.folder, "../escape.avi"))
        image = _preview(clip, {"line": "0,50,50,45,99,55"}, 3, (30, 10))
        self.assertEqual(image.size, (100, 100))
        self.assertTrue(np.asarray(image).any())

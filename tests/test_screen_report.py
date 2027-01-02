import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from openpyxl import load_workbook

from report_ui import _manual, _preview, _snapshot
from reporting import merge_legacy, write_flow_report


def appearance(name="行人录像.avi", labels=("back", "male", "female", "unknown"), start=None):
    return dict(video=name, count_mode="screen", start_time=start, video_seconds=60,
                decoded_frames=600, orientation_model="orientation.onnx",
                roi="1,1,95,1,95,95,1,95", exclude_roi="24,24,44,24,44,44,24,44",
                events=[(name, "screen", i+1, i*4+1, i*.4, None, 60., 60., label, .91)
                        for i, label in enumerate(labels)])


class ScreenReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "test.xlsx"

    def write(self, rows, **options):
        write_flow_report(rows, self.path, **options)
        book = load_workbook(self.path, data_only=True)
        self.addCleanup(book.close)
        return book

    def test_back_without_attribute_is_unknown_and_independent_from_legacy_mapping(self):
        row = appearance()
        book = self.write([row], back_direction="reverse")
        self.assertIn("出现明细", book.sheetnames)
        self.assertNotIn("过线明细", book.sheetnames)
        summary = list(book["汇总"].values)[-1]
        self.assertEqual(summary[5:9], (4, 1, 1, 1))
        self.assertEqual(summary[12:15], (2, None, None))
        self.assertTrue(book["汇总"].column_dimensions["N"].hidden)
        self.assertTrue(book["汇总"].column_dimensions["O"].hidden)
        record = list(book["视频明细"].values)[2]
        self.assertEqual(record[7:12], (4, 1, 1, 1, 2))
        self.assertEqual(record[14:17], ("orientation.onnx", row["roi"], row["exclude_roi"]))
        detail = list(book["出现明细"].values)
        self.assertEqual([x[9] for x in detail[2:]], ["未判定", "男", "女", "未判定"])
        self.assertEqual([x[11] for x in detail[2:]], [1, 0, 0, 0])
        self.assertEqual(detail[2][2], "画面出现")

    def test_midnight_zero_and_failed_clips(self):
        rows = [appearance(start="2026-12-30 23:59:59"), appearance("空.avi", (), "2026-12-31 10:00:00"),
                {"video": "坏片.mp4", "error": "文件损坏"}]
        book = self.write(rows)
        self.assertEqual(book["2026-12-30"]["B3"].value, 3)
        self.assertEqual(book["2026-12-31"]["B3"].value, 1)
        self.assertEqual(book["2026-12-31"]["F3"].value, 1)
        self.assertEqual(list(book["视频明细"].values)[3][7:12], (0, 0, 0, 0, 0))
        self.assertEqual(book["异常记录"]["A3"].value, "坏片.mp4")
        self.assertEqual(list(book["汇总"].values)[-1][5], 4)
        empty = self.write([appearance(labels=())])
        self.assertEqual(empty["出现明细"].max_row, 2)
        self.assertEqual(empty["汇总"]["G3"].value, 0)

    def test_review_and_audit(self):
        original = appearance()
        row = _snapshot([original])[0]
        row["edits"][0] = ("screen", "female", True)
        row["edits"][1] = ("screen", "male", False)
        row["additions"].append(_manual(row, 32, "screen", "back"))
        book = self.write([row])
        summary = list(book["汇总"].values)[-1]
        self.assertEqual(summary[5:9], (4, 2, 2, 0))
        self.assertEqual(summary[12], 2)
        detail = list(book["出现明细"].values)
        self.assertEqual(detail[2][9:], ("女", .91, 1, "已复核", "背面"))
        self.assertEqual(detail[3][1], "否")
        self.assertEqual(detail[-1][9:], ("未判定", None, 1, "补录", None))
        self.assertNotIn("edits", original)
        self.assertEqual(original["events"][0][8], "back")

    def test_mixed_modes_and_bad_edits_rejected(self):
        with self.assertRaises(ValueError):
            self.write([appearance(), {"video": "过线.mp4", "events": []}])
        row = appearance()
        row["edits"] = {0: ("forward", "back", True)}
        with self.assertRaises(ValueError):
            self.write([row])
        self.assertFalse(self.path.exists())

    def test_adjusted_detail_and_reimport_do_not_duplicate(self):
        row = appearance(labels=("back", "unknown", "male", "female") * 21)
        with patch("reporting.LIMIT", 80):
            book = self.write([row], adjust=True)
        self.assertIn("出现明细-2", book.sheetnames)
        summary = list(book["汇总"].values)[-1]
        self.assertEqual(summary[5:9], (84, 21, 21, 21))
        self.assertEqual(summary[15:19], (63, 16, 16, 16))
        merged_path = self.dir / "merged.xlsx"
        info = merge_legacy([self.path], merged_path)
        self.assertEqual(info["success_count"], 1)
        self.assertEqual(info["error_count"], 0)
        merged = load_workbook(merged_path, data_only=True)
        self.addCleanup(merged.close)
        self.assertEqual(list(merged["汇总"].values)[-1][5:13], summary[5:13])

    def test_preview_closes_both_areas_and_ignores_line(self):
        clip = self.dir / "clip.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 5, (100, 100))
        writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
        writer.release()
        img = np.asarray(_preview(clip, dict(appearance(), line="5,70,90,70"), 1, None))
        self.assertGreater(int(img[15, 1, 1]), 120)
        self.assertGreater(int(img[33, 24, 0]), 190)
        self.assertLess(int(img[33, 24, 1]), 120)
        self.assertEqual(int(img[70, 35].sum()), 0)


if __name__ == "__main__":
    unittest.main()

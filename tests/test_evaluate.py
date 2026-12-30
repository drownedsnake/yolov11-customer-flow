import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpyxl import Workbook

from evaluate_counts import evaluate, read_counts


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.pred = root / "预测.csv"
        self.truth = root / "人工.csv"
        self.out = root / "reports" / "评测.csv"

    def test_subdirectories_chinese_csv_and_zero_segments(self):
        self.pred.write_text("video,forward,reverse,scene,processed_frames\n"
                             "甲\\001.mp4,1,2,店内,123\n乙/001.mp4,1,0,入口,120\n", encoding="gb18030")
        self.truth.write_text("video,forward,reverse,scene,notes\n"
                              "乙/001.mp4,0,0,空场,无人\n./甲/001.mp4,3,1,室内,\"1,2\"\n", encoding="utf-8-sig")
        count, rate = evaluate(self.pred, self.truth, self.out)
        self.assertEqual((count, rate), (2, 1.0))  # (2 + 1 + 1) / (3 + 1)
        with self.out.open(encoding="utf-8-sig", newline="") as stream:
            a, b = csv.DictReader(stream)
        self.assertEqual((a["video"], a["scene_pred"], a["scene_true"]), ("甲/001.mp4", "店内", "室内"))
        self.assertEqual((a["processed_frames"], a["notes"]), ("123", "1,2"))
        self.assertEqual((a["forward_absolute_error"], a["reverse_absolute_error"]), ("2", "1"))
        self.assertEqual((a["total_true"], a["total_absolute_error"], a["count_error_rate"]), ("4", "3", "0.75"))
        self.assertEqual((b["total_absolute_error"], b["count_error_rate"]), ("1", ""))

    def test_excel_all_truth_zero(self):
        pred = self.pred.with_suffix(".xlsx")
        book = Workbook()
        book.active.append(["video", "forward", "reverse"])
        book.active.append(["a.mp4", 1, 0])
        book.save(pred)
        book.close()
        self.truth.write_text("video,forward,reverse\na.mp4,0.0,0\n", encoding="utf-8")
        self.assertEqual(evaluate(pred, self.truth, self.out), (1, None))

    def test_mismatched_sets_do_not_publish_partial_results(self):
        self.pred.write_text("video,forward,reverse\na,1,2\nb,2,0\n", encoding="utf-8")
        self.truth.write_text("video,forward,reverse\na,1,2\nc,4,0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "视频不匹配.*'b'.*'c'"):
            evaluate(self.pred, self.truth, self.out)
        self.assertFalse(self.out.exists())

    def test_bad_rows_and_duplicate_paths(self):
        for body in ("", " ,1,1", "a,2", "a,-1,2", "a,0,2.2", "a,NaN,0", "a,1,inf",
                     "a,1,2,3", "dir/a,1,2\ndir\\a,1,2"):
            with self.subTest(body=body):
                self.pred.write_text("video,forward,reverse\n" + body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_counts(self.pred)

    def test_missing_and_duplicate_fields(self):
        for header in ("video,forward", "video,forward,reverse,forward"):
            with self.subTest(header=header):
                self.pred.write_text(header + "\na,1,2\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_counts(self.pred)

    def test_xls_optional_dependency(self):
        with patch.dict(sys.modules, {"xlrd": None}), self.assertRaisesRegex(ValueError, "xlrd"):
            read_counts(self.pred.with_suffix(".xls"))


if __name__ == "__main__":
    unittest.main()

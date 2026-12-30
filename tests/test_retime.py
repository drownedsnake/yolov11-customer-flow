"""Synthetic export clock checks; no video decoding, models or GUI required."""

from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook

from batch_flow import retime_results
from reporting import write_flow_report


START = datetime(2026, 12, 31, 23, 59, 59, 500000)
STALE = "2001-01-01 00:00:00.000"


def clip(name, seconds, mode="screen"):
    direction = "screen" if mode == "screen" else "forward"
    changed = "screen" if mode == "screen" else "reverse"
    return dict(video=name, video_seconds=seconds, start_time=STALE, end_time=STALE, count_mode=mode,
                events=[(name, direction, 17, 1, 0, STALE, 10., 22., "female", .91),
                        (name, direction, 20, 3, .25, STALE, 12., 15., "male", .85)],
                edits={0: (changed, "male", True), 1: (direction, "male", False)},
                additions=[(name, direction, None, 8, .875, STALE, None, None, "female", None)])


class ExportClockTests(unittest.TestCase):
    def test_fractional_lengths_across_midnight_in_queue_order(self):
        original = [clip("B", 1.125), clip("A", 12.75), clip("C", 4)]
        before = deepcopy(original)
        rows = retime_results(original, START)
        self.assertEqual(original, before)
        self.assertEqual([r["video"] for r in rows], ["B", "A", "C"])
        self.assertEqual(rows[0]["start_time"], "2026-12-31 23:59:59.500000")
        self.assertEqual(rows[0]["end_time"], "2027-01-01 00:00:00.625000")
        self.assertEqual(rows[1]["start_time"], rows[0]["end_time"])
        self.assertEqual(rows[2]["start_time"], rows[1]["end_time"])
        self.assertEqual(rows[2]["end_time"], "2027-01-01 00:00:17.375000")
        self.assertEqual(rows[0]["events"][0][5], "2026-12-31 23:59:59.500")
        self.assertEqual(rows[0]["additions"][0][5], "2027-01-01 00:00:00.375")
        self.assertEqual(rows[1]["events"][1][5], "2027-01-01 00:00:00.875")
        self.assertEqual(rows[1]["additions"][0][5], "2027-01-01 00:00:01.500")
        for old, new in zip(original, rows, strict=True):
            self.assertEqual(old["edits"], new["edits"])
            for field in ("events", "additions"):
                for prior, current in zip(old[field], new[field], strict=True):
                    self.assertEqual(prior[:5] + prior[6:], current[:5] + current[6:])
        rows[0]["edits"].clear()
        rows[0]["events"].clear()
        rows[0]["additions"].clear()
        self.assertEqual(original, before)

    def test_repeated_retiming_and_clearing_have_no_drift(self):
        rows = [clip("入口", 1.234, "crossing"), clip("转角", 4.567, "crossing")]
        first = retime_results(rows, START)
        second = retime_results(first, datetime(2024, 2, 28, 23, 59, 59))
        self.assertEqual(second[1]["events"][1][5], "2024-02-29 00:00:00.484")
        self.assertEqual(retime_results(second, START), first)
        untimed = retime_results(second, None)
        for r in untimed:
            self.assertIsNone(r["start_time"])
            self.assertIsNone(r["end_time"])
            self.assertTrue(all(e[5] is None for e in r["events"] + r["additions"]))
        self.assertEqual(retime_results(untimed, START), first)

    def test_failure_breaks_clock_for_later_rows(self):
        first = clip("1", 1)
        broken = dict(clip("2", 2), error="无法解码")
        later = clip("3", 4)
        results = retime_results([first, broken, later], START)
        self.assertIsNotNone(results[0]["end_time"])
        self.assertEqual(results[1]["error"], "无法解码")
        for row in results[1:]:
            self.assertIsNone(row["start_time"])
            self.assertIsNone(row["end_time"])
            self.assertTrue(all(e[5] is None for e in row["events"] + row["additions"]))

    def test_unknown_duration_keeps_known_start_and_offsets_only(self):
        for length in (None, 0, -1, "bad", float("nan"), float("inf")):
            with self.subTest(seconds=length):
                item = clip("未知时长", length)
                if length is None:
                    item.pop("video_seconds")
                event = item["events"][1]
                item["events"][1] = (*event[:4], None, *event[5:])
                current, later = retime_results([item, clip("后段", 3)], START)
                self.assertEqual(current["start_time"], START.isoformat(sep=" "))
                self.assertIsNone(current["end_time"])
                self.assertEqual(current["events"][0][5], "2026-12-31 23:59:59.500")
                self.assertIsNone(current["events"][1][5])
                self.assertIsNone(later["start_time"])
                self.assertIsNone(later["additions"][0][5])

    def test_bad_start_times_and_empty_input(self):
        self.assertEqual(retime_results([], START), [])
        for invalid in (date.today(), "2026-12-31 08:45:00", 0):
            with self.assertRaises(ValueError):
                retime_results([], invalid)
        with self.assertRaisesRegex(ValueError, "超出"):
            retime_results([clip("overflow", 1.)], datetime.max)

    def test_reviewed_and_manual_counts_follow_the_new_export_dates(self):
        for mode, detail in (("screen", "出现明细"), ("crossing", "过线明细")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                rows = retime_results([clip("入口", 2.5, mode)], START)
                output = write_flow_report(rows, Path(folder) / "跨日.xlsx")
                book = load_workbook(output, read_only=True, data_only=True)
                try:
                    self.assertIn("2026-12-31", book.sheetnames)
                    self.assertIn("2027-01-01", book.sheetnames)
                    before = list(book["2026-12-31"].values)[2]
                    after = list(book["2027-01-01"].values)[2]
                    self.assertEqual((before[1], before[3], before[4]), (1, 0, 1))
                    self.assertEqual((after[1], after[3], after[4]), (1, 1, 0))
                    events = list(book[detail].values)[2:]
                    self.assertEqual([e[6] for e in events], ["2026-12-31 23:59:59.500",
                                                              "2026-12-31 23:59:59.750",
                                                              "2027-01-01 00:00:00.375"])
                finally:
                    book.close()

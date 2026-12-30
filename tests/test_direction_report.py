"""Read exported workbooks back, including reviewed records and legacy merges."""

from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook

from reporting import merge_legacy, write_flow_report


def event(seconds, direction, label, *details):
    return ("入口.mp4", direction, seconds + 1, seconds * 10 + 1, seconds, None, 32, 48, label, .95, *details)


def clip(*events, axis=None):
    return dict(video="入口.mp4", video_seconds=120, start_time="2026-12-30 23:59:00",
                count_mode="screen" if axis else "crossing", screen_direction=axis,
                events=list(events), breakdown={}, motion={}, forward=1000, male=1000)


def records(book, name):
    rows = book[name].values
    next(rows)
    header = next(rows)
    return [dict(zip(header, row)) for row in rows]


def counts(row, *groups):
    return tuple(row[group + label] for group in groups for label in ("男", "女", "未判定"))


def movement(row):
    return counts(row, "正向", "反向", "方向未定")


def facing(row):
    return counts(row, "正面", "侧面", "背面", "朝向未定")


class DirectionReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "方向.xlsx"

    def read(self, path):
        book = load_workbook(path, data_only=True)
        self.addCleanup(book.close)
        return book

    def write(self, *results, **options):
        write_flow_report(results, self.path, **options)
        return self.read(self.path)

    def test_crossings_follow_review_not_cached_totals_or_adjustment(self):
        row = clip(event(20, "forward", "male"), event(22, "forward", "female"),
                   event(40, "reverse", "female"), event(60, "reverse", "unknown")[:8])
        row["edits"] = {1: ("reverse", "male", True), 2: ("reverse", "female", False)}
        row["additions"] = [event(95, "forward", "female")] * 80
        book = self.write(row, adjust=True, back_direction="reverse")
        before, after, total = records(book, "汇总")
        groups = ("正向", "反向")
        self.assertEqual(counts(before, *groups), (1, 0, 0, 1, 0, 0))
        self.assertEqual(counts(after, *groups), (0, 80, 0, 0, 0, 1))
        self.assertEqual(counts(total, *groups), (1, 80, 0, 1, 0, 1))
        self.assertEqual((total["总人数"], total["背面人数"], total["修正总人数"]), (83, 2, 63))
        for day in (before, after):
            for item in records(book, day["明细表"]):
                self.assertEqual(counts(item, *groups), counts(day, *groups))
        video, = records(book, "视频明细")
        self.assertEqual(counts(video, *groups), counts(total, *groups))
        self.assertEqual((video["正向"], video["反向"], video["原始过线人次"]), (81, 2, 4))
        self.assertNotIn("朝向统计", book.sheetnames)
        self.assertNotIn("正向定义", video)

    def test_screen_motion_and_pose_independent_of_primary_back_bucket(self):
        row = clip(event(2, "screen", "male", "front", "male", "reverse"),
                   event(8, "screen", "female", "side", "female", "forward"),
                   event(60, "screen", "back", "back", "male", "forward"),
                   event(62, "screen", "back", "back", "female", "unknown"),
                   event(64, "screen", "unknown", "unknown", "female", "reverse"),
                   event(70, "screen", "unknown", "front", "unknown", "reverse"), axis="left")
        empty = dict(clip(axis="up"), video="空.mp4", start_time="2026-12-31 01:00:00")
        failed = dict(clip(axis="right"), video="失败.mp4", error="损坏")
        book = self.write(row, empty, failed)
        before, after, total = records(book, "汇总")
        self.assertEqual((total["总人数"], total["男性人数"], total["女性人数"],
                          total["背面人数"], total["未判定人数"]), (6, 1, 1, 2, 2))
        self.assertEqual(movement(before), (0, 1, 0, 1, 0, 0, 0, 0, 0))
        self.assertEqual(movement(after), (1, 0, 0, 0, 1, 1, 0, 1, 0))
        self.assertEqual(movement(total), (1, 1, 0, 1, 1, 1, 0, 1, 0))
        self.assertEqual(before["正向定义"], "向左")
        self.assertIn("多种", total["正向定义"])
        video, zero, error = records(book, "视频明细")
        self.assertEqual(movement(video), movement(total))
        self.assertEqual(zero["正向定义"], "向上")
        self.assertEqual(movement(zero), (0,) * 9)
        self.assertEqual(movement(error), (None,) * 9)
        for day in (before, after):
            self.assertEqual(movement(records(book, day["明细表"])[-1]), movement(day))
        day1, day2, combined, first, second = records(book, "朝向统计")
        self.assertEqual(facing(combined), (1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0))
        self.assertEqual(facing(first), facing(combined))
        self.assertEqual(facing(second), (0,) * 12)
        for direction, pose in ((before, day1), (after, day2), (total, combined)):
            self.assertEqual(sum(movement(direction)), direction["总人数"])
            self.assertEqual(sum(facing(pose)), direction["总人数"])

    def test_screen_edits_manual_and_partial_metadata(self):
        row = clip(event(2, "screen", "back", "back", "male", "forward"),
                   event(3, "screen", "female", "side", "female", "reverse"),
                   event(5, "screen", "male", "front", "male", "reverse"),
                   event(9, "screen", "male", "front", "male", "forward"),
                   event(15, "screen", "back"), event(19, "screen", "female", "side"), axis="right")
        row["edits"] = {0: ("screen", "female", True), 1: ("screen", "male", True),
                        2: ("screen", "back", True), 3: ("screen", "male", False)}
        row["additions"] = [event(21, "screen", "male"), event(22, "screen", "back")]
        book = self.write(row)
        video, = records(book, "视频明细")
        self.assertEqual(movement(video), (0, 1, 0, 2, 0, 0, 1, 1, 2))
        self.assertEqual(facing(records(book, "朝向统计")[-1]), (0, 0, 0, 1, 1, 0, 1, 0, 2, 1, 1, 0))
        details = records(book, "出现明细")
        self.assertEqual((details[0]["细分外观估计"], details[0]["身体朝向"], details[0]["行进方向"]),
                         ("女", "朝向未定", "正向"))
        self.assertEqual(details[2]["身体朝向"], "背面")
        self.assertEqual(details[3]["计入"], "否")
        self.assertEqual(details[-1]["行进方向"], "方向未定")
        self.assertEqual(row["events"][0][8], "back")

    def test_reimport_preserves_new_counts_and_leaves_missing_legacy_totals_blank(self):
        screen = clip(event(1, "screen", "back", "back", "female", "reverse"), axis="down")
        book = self.write(screen)
        dest = self.folder / "合并.xlsx"
        info = merge_legacy([self.path], dest)
        self.assertEqual((info["success_count"], info["error_count"]), (2, 0))
        merged = self.read(dest)
        self.assertEqual(movement(records(merged, "汇总")[-1]), movement(records(book, "汇总")[-1]))
        self.assertEqual(facing(records(merged, "朝向统计")[-1]), facing(records(book, "朝向统计")[-1]))
        legacy = self.folder / "历史.csv"
        legacy.write_text("时间,总人数,背面人数,女性人数,男性人数\n09:00,20,5,10,10\n", encoding="utf-8")
        crossing = self.folder / "过线.xlsx"
        write_flow_report([clip(event(5, "reverse", "male"))], crossing)
        dest = self.folder / "旧表汇总.xlsx"
        merge_legacy([legacy, crossing], dest)
        old, first, second, total = records(self.read(dest), "汇总")
        self.assertEqual((old["反向男"], first["反向男"], second["反向男"], total["反向男"]),
                         (None, 1, 0, None))
        self.assertEqual(total["总人数"], 21)


if __name__ == "__main__":
    unittest.main()

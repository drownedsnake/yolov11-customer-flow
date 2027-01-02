"""Reconcile the appearance totals, independent orientation and review edits."""
from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook

from reporting import MOVEMENT_COLUMNS, _events, _screen_details, merge_legacy, write_flow_report


def event(label, pose, gender):
    return ("clip.mp4", "screen", 1, 50, 2, None, 100, 100, label, .93,
            pose, gender, "reverse")


def source(*events, **options):
    return dict(video="clip.mp4", events=list(events), count_mode="screen", video_seconds=60,
                screen_direction="down", **options)


def records(book, key):
    lines = book[key].values
    next(lines)
    header = next(lines)
    return [dict(zip(header, line)) for line in lines]


def totals(row):
    return tuple(row[key] for key in ("总人数", "男性人数", "女性人数", "未判定人数", "背面人数"))


class AppearanceAccounting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "data.xlsx"

    def read(self):
        book = load_workbook(self.dest)
        self.addCleanup(book.close)
        return book

    def test_back_turning_and_low_confidence_in_all_tables(self):
        row = source(event("back", "back", "female"),
                     event("unknown", "unknown", "female"),
                     event("unknown", "side", "unknown"),
                     event("back", "back", "unknown"))
        write_flow_report([row], self.dest)
        book = self.read()
        for key in ("汇总", "未设起始时间", "视频明细"):
            for item in records(book, key):
                self.assertEqual(totals(item), (4, 0, 2, 2, 2))
                self.assertEqual((item["反向男"], item["反向女"], item["反向未判定"]), (0, 2, 2))
        first = records(book, "出现明细")[0]
        self.assertEqual((first["外观分类"], first["背面标记"], first["原始分类"]), ("女", 1, "背面"))
        self.assertEqual(book["出现明细"].max_column, 17)

    def test_review_unknown_is_explicit_and_pose_independent(self):
        original = event("unknown", "unknown", "male")
        back = event("back", "back", "male")
        row = source(original, back, back, edits={0: ("screen", "unknown", True),
                                                1: ("screen", "female", True, "side"),
                                                2: ("screen", "female", True)})
        before = row["events"].copy()
        entries = list(_events(row))
        self.assertEqual([_screen_details(e, label)[1:] for e, _, label, _, _ in entries],
                         [("unknown", "unknown"), ("side", "female"), ("back", "female")])
        write_flow_report([row], self.dest)
        book = self.read()
        self.assertEqual(totals(records(book, "汇总")[-1]), (3, 0, 2, 1, 1))
        first, second, _ = records(book, "出现明细")
        self.assertEqual((first["外观分类"], first["复核状态"]), ("未判定", "已复核"))
        self.assertEqual((second["身体朝向"], second["背面标记"]), ("侧面", 0))
        self.assertEqual(book["出现明细"].max_column, 17)
        self.assertEqual(row["events"], before)
        row["edits"][1] = ("screen", "female", True, "invalid")
        with self.assertRaises(ValueError):
            list(_events(row))

    def test_merge_240_uses_recorded_splits_without_imputing_missing_attributes(self):
        path = self.dest.with_suffix(".csv")
        head = "时间,总人数,背面人数,女性人数,男性人数,未判定人数,正向定义," + ",".join(MOVEMENT_COLUMNS.values())
        # The first row has complete old-format movement totals. The second has
        # only a rear count, so the unlabelled people must remain undecided.
        path.write_text(head + "\n09:00,743,253,110,161,219,向下,47,20,31,100,49,47,182,94,173\n"
                        "09:05,20,9,7,3,1,向下,,,,,,,,,\n", encoding="utf8")
        merge_legacy([path], self.dest)
        book = self.read()
        group = records(book, "汇总")[0]
        first, second, total = records(book, group["明细表"])
        self.assertEqual(totals(first), (743, 329, 163, 251, 253))
        self.assertEqual(totals(second), (20, 3, 7, 10, 9))
        self.assertEqual(totals(total), (763, 332, 170, 261, 262))
        self.assertIsNone(total["方向未定男"])


if __name__ == "__main__":
    unittest.main()

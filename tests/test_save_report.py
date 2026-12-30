import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from queue import Queue
from threading import Event
from unittest.mock import patch

from local_app import _run
from save_report import ReportDraft, choose_workbook, first_timestamp, preferred_path, validate, workbook_path
from storage import monthly_reports, reports_dir


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video_dir = Path(tmp.name) / "录像"
        self.video_dir.mkdir()
        self.enterContext(patch("storage.DATA_ROOT", Path(tmp.name).resolve() / "安装" / "Flow26Data"))
        self.target = monthly_reports() / "客流统计.xlsx"
        self.draft = ReportDraft("商场", "2026-12-25", "08:30", "反向", True, str(self.target))

    def test_required_fields(self):
        for attr in ("place", "date_label", "path"):
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                validate(replace(self.draft, **{attr: "   "}), True)
        self.assertFalse(self.target.exists())

    def test_directory_or_wrong_file_type_rejected(self):
        for path in (self.target.parent, self.target.with_suffix(".xls"), "relative.xlsx",
                     self.target.parent / "missing" / "a.xlsx", self.target.with_name("CON.xlsx"),
                     self.target.with_name("sample:stream.xlsx")):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(replace(self.draft, path=str(path)), False)

    def test_original_and_review_paths_stay_under_reports(self):
        sibling = reports_dir().with_name("Reports-2")
        sibling.mkdir()
        for path in (self.video_dir / "旧路径.xlsx", sibling / "escape.xlsx",
                     reports_dir() / ".." / "Reports-2" / "escape.xlsx"):
            with self.subTest(path=path):
                for protected in (None, self.target):
                    with self.assertRaises(ValueError):
                        validate(replace(self.draft, path=str(path)), True, protected)
                self.assertEqual(preferred_path(path, self.target), self.target)
                self.assertFalse(path.exists())

    def test_report_picker_starts_in_reports_and_rejects_video_folder(self):
        external = self.video_dir / "表格.xlsx"
        with patch("save_report.filedialog.asksaveasfilename", return_value=str(external)) as ask:
            with self.assertRaises(ValueError):
                choose_workbook(None, self.target, "出表")
            self.assertEqual(ask.call_args.kwargs["initialdir"], str(self.target.parent))
            self.assertEqual(ask.call_args.kwargs["initialfile"], self.target.name)
            ask.return_value = ""
            self.assertIsNone(choose_workbook(None, self.target, "出表"))
            ask.return_value = str(self.target.with_name("复核"))
            self.assertEqual(choose_workbook(None, self.target, "出表"), self.target.with_name("复核.xlsx"))
        self.assertFalse(list(self.video_dir.iterdir()))

    def test_symlinks_cannot_redirect_into_video_directory(self):
        alias = self.target.parent / "外部"
        original = self.video_dir / "原表.xlsx"
        original.write_bytes(b"original")
        try:
            alias.symlink_to(self.video_dir, target_is_directory=True)
            self.target.symlink_to(original)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        for path in (alias / "新表.xlsx", self.target, self.target.with_suffix("")):
            with self.subTest(path=path), self.assertRaises(ValueError):
                workbook_path(path)
        self.assertEqual(original.read_bytes(), b"original")
        self.assertFalse((self.video_dir / "新表.xlsx").exists())

    def test_crossing_direction_screen_and_optional_start(self):
        path, stamp, options = validate(self.draft, True)
        self.assertEqual((path, stamp), (self.target, datetime(2026, 12, 25, 8, 30)))
        self.assertEqual(options, dict(place="商场", date_label="2026-12-25", adjust=True, back_direction=None))
        path, stamp, options = validate(replace(self.draft, start="", path=str(path.with_suffix(""))), False)
        self.assertIsNone(stamp)
        self.assertEqual(path, self.target)
        self.assertEqual(options["back_direction"], "reverse")
        self.assertFalse(path.exists())

    def test_reject_overwriting_original_with_review(self):
        self.target.write_bytes(b"original")
        with self.assertRaisesRegex(ValueError, "复核表"):
            validate(self.draft, True, self.target)
        self.assertEqual(self.target.read_bytes(), b"original")

    def test_batch_settings_kept_but_destination_cleared(self):
        self.assertEqual(self.draft.next_batch(), ReportDraft(place="商场", adjust=True, back="反向"))

    def test_clocks(self):
        for day in ("20261225", "2026年12月25日", "2026-12-25", "2026/12/25"):
            self.assertEqual(first_timestamp(day, "8:30:52"), datetime(2026, 12, 25, 8, 30, 52))
        for value in ("2026-12-25 08:30", "2026-12-25T08:30:00"):
            self.assertEqual(first_timestamp("12月25日—26日", value), datetime(2026, 12, 25, 8, 30))
        for value in ("08:30", "2026-02-30 07:15", "2026-12-25", "2026-12-25 08:30+01:00"):
            with self.assertRaises(ValueError):
                first_timestamp("12月25日—26日", value)

    def test_analysis_only_returns_rows_no_export(self):
        for rows, stopped, result in (([{"video": "x"}, {"error": "broken"}], False, "done"),
                                      ([{"error": "broken"}], False, "error"),
                                      ([{"video": "x"}], True, "cancelled")):
            messages, stop = Queue(), Event()
            if stopped:
                stop.set()
            with patch("local_app.run_batch", return_value=rows), patch("save_report.write_flow_report") as save:
                _run({"stop": stop}, messages)
                save.assert_not_called()
            kind, data = messages.get_nowait()
            self.assertEqual(kind, result)
            if kind == "done":
                self.assertEqual(rows, data)
            self.assertTrue(messages.empty())

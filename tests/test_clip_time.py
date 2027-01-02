"""Filename-only continuity tests. No clips or filesystem timestamps needed."""
from pathlib import Path, PureWindowsPath
import unittest

from clip_time import contiguous


class ClipTimeTests(unittest.TestCase):
    def test_clock_rollovers_and_fractional_lengths(self):
        for a, b in (
            ("133959_010.mp4", "134009_010.mp4"),
            ("145958.mp4", "150008.mp4"),
            ("235955_010.mp4", "000005_010.mp4"),
            ("cam01_20261231235955_CH2.mp4", "cam01_20270101000005_CH2.mp4"),
            ("2024-02-29_23-59-55_channel01.ts", "2024-03-01_00-00-05_channel01.ts"),
            ("2024_02_29_23_59_55.ts", "2024_03_01_00_00_05.ts"),
            ("入口_20261231_235955_010.mp4", "入口_20270101_000005_010.mp4"),
        ):
            with self.subTest(a=a):
                self.assertTrue(contiguous(Path(a), b, 9.8))
                self.assertTrue(contiguous(a, b, 10.36))
                self.assertFalse(contiguous(a, b, 10, "off"))

    def test_path_flavours_and_folders(self):
        self.assertTrue(contiguous(PureWindowsPath(r"D:\CAM\110000.mp4"), "d:/cam/110010.mp4", 10))
        self.assertTrue(contiguous(r"\\dvr\shop\110000.mp4", r"\\dvr\shop\110010.mp4", 10))
        for a, b in (("cam1/110000.mp4", "cam2/110010.mp4"),
                     (r"E:\cam\110000.mp4", r"F:\cam\110010.mp4"),
                     (r"\\dvr\one\110000.mp4", r"\\dvr\two\110010.mp4"),
                     ("one/a.mp4", "two/b.mp4")):
            for mode in ("auto", "continuous"):
                self.assertFalse(contiguous(a, b, 10, mode))

    def test_suffix_needs_two_real_lengths(self):
        a, b = "cam1_120000_010.mp4", "cam1_120010_008.mp4"
        self.assertTrue(contiguous(a, b, 10.1, next_duration=7.84))
        self.assertTrue(contiguous("120000_010_ch3.mp4", "120010_008_ch3.mp4", 10, next_duration=8))
        for mode in ("auto", "continuous"):
            for length in (None, 10, 8.8, float("nan")):
                self.assertFalse(contiguous(a, b, 10, mode, next_duration=length))
            self.assertFalse(contiguous(a, b, 10.75, mode, next_duration=8))
            self.assertFalse(contiguous(a, "cam1_120010.mp4", 10, mode, next_duration=8))
            self.assertFalse(contiguous(a, "cam2_120010_008.mp4", 10, mode, next_duration=8))
            self.assertFalse(contiguous("120000_cam_010.mp4", "120010_cam_008.mp4", 10,
                                        mode, next_duration=8))

    def test_conflicts_are_not_overridden(self):
        for a, b in (
            ("120000", "120009"), ("120000", "120011"), ("120000", "135000"),
            ("120000", "115950"), ("120000", "120000"), ("235955", "000030"),
            ("20261231235955", "20261231000005"), ("20261231235955", "20270102000005"),
            ("2026-02-29_10-00-00", "2026-02-29_10-00-10"), ("126000", "126010"),
            ("120000_120010", "120010_120020"), ("20261231120000", "120010"),
            ("12:00:00", "12:00:30"), ("12_00_00", "12_05_00"), ("12.00.00", "12.00.30"),
            ("cam1_120000", "cam2_120010"), ("120000_channel2", "120010_channel3"),
            ("ch01_part1", "ch02_part2"), ("250000", "part2"),
        ):
            for mode in ("auto", "continuous"):
                with self.subTest(a=a, b=b, mode=mode):
                    self.assertFalse(contiguous(a+".mp4", b+".mp4", 10, mode))

    def test_manual_sequence_only_for_missing_clocks(self):
        for a, b in (("part1", "part2"), ("cam1_001", "cam1_002"), ("120000", "part2")):
            a, b = a+".mp4", b+".mp4"
            self.assertFalse(contiguous(a, b, 10))
            self.assertTrue(contiguous(a, b, 10, "continuous"))
            self.assertFalse(contiguous(a, b, 10, "off"))
        self.assertFalse(contiguous("same.mp4", "same.mp4", 10, "continuous"))

    def test_bad_durations_or_unknown_mode(self):
        for d in (0, -10, None, True, "10", float("nan"), float("inf")):
            self.assertFalse(contiguous("120000.mp4", "120010.mp4", d))
            self.assertFalse(contiguous("a.mp4", "b.mp4", d, "continuous"))
        self.assertFalse(contiguous("120000.mp4", "120010.mp4", 10, "wrong"))

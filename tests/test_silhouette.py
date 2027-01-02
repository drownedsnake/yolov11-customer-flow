import unittest

import cv2
import numpy as np

from silhouette import NAMES, features


def person(half_waist=19, offset=0):
    # Geometric test fixture with known widths on a 200 x 80 detector crop.
    crop = np.zeros((200, 80, 3), np.uint8)
    x = 40 + offset
    colour = (200, 140, 90)
    cv2.circle(crop, (x, 20), 12, colour, -1)
    for y1, y2, radius in ((30, 40, 6), (40, 65, 25), (65, 91, half_waist),
                           (91, 130, 24), (130, 194, 19)):
        cv2.rectangle(crop, (x - radius, y1), (x + radius, y2), colour, -1)
    return crop


class TestSilhouette(unittest.TestCase):
    def test_widths_and_ratios_are_measured(self):
        out = features(person())
        self.assertEqual(out.shape, (len(NAMES),))
        self.assertEqual(out.dtype, np.float32)
        row = dict(zip(NAMES, out))
        self.assertGreater(row["quality"], .75)
        self.assertLessEqual(row["quality"], 1.)
        self.assertAlmostEqual(row["box_aspect"], .4)
        for name, width in zip(("head", "neck", "shoulder", "waist", "hip"),
                               (24, 13, 51, 39, 49)):
            self.assertAlmostEqual(row[name], width / 80, delta=.05)
        self.assertAlmostEqual(row["head_shoulder"], row["head"] / row["shoulder"], places=6)
        self.assertAlmostEqual(row["waist_hip"], row["waist"] / row["hip"], places=6)
        narrow = dict(zip(NAMES, features(person(half_waist=12))))
        self.assertGreater(narrow["quality"], .75)
        self.assertLess(narrow["waist_hip"], row["waist_hip"] - .15)

    def test_flip_and_colour_polarity(self):
        crop = person(offset=5)
        original = crop.copy()
        base = features(crop)
        self.assertGreater(base[0], 0.)
        np.testing.assert_allclose(features(crop[:, ::-1]), base)
        np.testing.assert_allclose(features(255 - crop), base)
        np.testing.assert_array_equal(crop, original)

    def test_unusable_or_invalid_input_is_missing(self):
        rng = np.random.default_rng(150)
        for crop in (None, [], person()[:, :, 0], person().astype(np.float64),
                     person()[:40], person()[:, :15], person().astype(np.float32) * np.nan,
                     np.zeros_like(person()), np.full_like(person(), 255),
                     rng.integers(256, size=(100, 45, 3), dtype=np.uint8)):
            np.testing.assert_array_equal(features(crop), np.zeros(len(NAMES)))

    def test_uniform_pillar_and_missing_head(self):
        crop = np.zeros_like(person())
        crop[:, 20:60, :] = 255
        np.testing.assert_array_equal(features(crop), np.zeros(len(NAMES)))
        crop = person()
        crop[:40] = 0
        np.testing.assert_array_equal(features(crop), np.zeros(len(NAMES)))


if __name__ == "__main__":
    unittest.main()

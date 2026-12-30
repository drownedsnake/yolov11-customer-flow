import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import orientation
import prepare_orientation as builder


class OrientationTests(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((108, 40, 3), (0, 127, 255), dtype=np.uint8)
        self.model = object.__new__(orientation.Orientation)
        self.model.session = Mock()

    def test_bgr_to_rgb_normalized_nchw(self):
        x = orientation.preprocess([self.crop])
        self.assertEqual(x.shape, (1, 3, 256, 192))
        self.assertTrue(x.flags.c_contiguous)
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[0, :, 0, 0],
                                   [(.515 / .229), ((127 / 255 - .456) / .224), (-.406 / .225)], atol=1.e-6)

    def test_bad_crops_preserve_indices(self):
        invalid = [None, self.crop[:10], self.crop[:, :9], self.crop[:, :, 0],
                   np.zeros((40, 100, 3), dtype=np.uint8), np.full_like(self.crop, np.nan, dtype=np.float32)]
        self.assertEqual(self.model.predict_with_gender(invalid), [orientation.UNKNOWN] * len(invalid))
        self.model.session.run.assert_not_called()
        self.model.session.run.return_value = [np.array([[.1, .2, .85, .62]])]
        self.assertEqual(self.model.predict([None, self.crop, None]),
                         [(0., 0., 0.), (.1, .2, .85), (0., 0., 0.)])
        self.assertEqual(self.model.predict_with_gender([self.crop]), [(.1, .2, .85, .62)])

    def test_unusable_scores_are_not_back_or_gender_votes(self):
        self.model.session.run.return_value = [np.array([
            [np.nan, .1, .9, .5], [.1, .2, 2., .3], [.5, .5, .5, -.2]])]
        self.assertEqual(self.model.predict_with_gender([self.crop] * 3), [orientation.UNKNOWN] * 3)

    def test_order_and_batch_limit(self):
        sizes = []

        def predict(outputs, feed):
            self.assertEqual(outputs, ["scores"])
            n = len(feed["rgb"])
            sizes.append(n)
            return [np.tile([[.9, .1, .1, .7]], (n, 1))]

        self.model.session.run.side_effect = predict
        output = self.model.predict_with_gender([self.crop] * 27)
        self.assertEqual(output, [(.9, .1, .1, .7)] * 27)
        self.assertEqual(sizes, [12, 12, 3])

    def test_archive_checksum_before_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "bad.zip"
            archive.write_bytes(b"not the expected archive")
            with patch.object(builder, "ZipFile") as unpack, self.assertRaisesRegex(ValueError, "SHA-256"):
                builder.read_archive(archive)
            unpack.assert_not_called()

    def test_uses_backup_after_timeout_or_hash_failure(self):
        from io import BytesIO
        from zipfile import ZipFile

        archive = BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr(builder.NAME + "/inference.pdiparams", b"test")
        payload = archive.getvalue()
        with patch.object(builder, "SHA256", builder.sha256(payload).hexdigest()):
            for first in (TimeoutError("timeout"), BytesIO(b"invalid payload")):
                with patch.object(builder, "urlopen", side_effect=[first, BytesIO(payload)]) as opened:
                    self.assertEqual(builder.read_archive(), b"test")
                    self.assertEqual(opened.call_count, 2)

    def test_missing_model_is_explicit(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(FileNotFoundError, "orientation"):
            orientation.get_orientation(Path(d) / "missing.onnx")

    @unittest.skipUnless(builder.BASE.is_file(), "Requires the local packaged PP-Human model")
    def test_real_model_matches_reference_without_network(self):
        builder.verify(builder.BASE.read_bytes())
        scores = orientation.get_orientation().predict_with_gender([self.crop, None])
        self.assertEqual(scores[1], orientation.UNKNOWN)
        self.assertEqual(len(scores[0]), 4)
        self.assertTrue(all(0 <= v <= 1 for v in scores[0]))
        self.assertGreater(max(scores[0][:3]), 0.)


if __name__ == "__main__":
    unittest.main()

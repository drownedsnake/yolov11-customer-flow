import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import attributes
import balanced_attributes as balance
import local_app


class BalancedTest(unittest.TestCase):
    def test_batches_cover_majority_without_using_holdout(self):
        y = np.array([1]*43 + [0]*5 + [1, 0])
        batches = list(balance.balanced_batches(y, np.arange(48), np.random.default_rng(1), half=7))
        self.assertEqual(set(np.concatenate(batches)), set(range(48)))
        for ids in batches:
            self.assertEqual(int(y[ids].sum())*2, len(ids))
        self.assertEqual(86, sum(map(len, batches)))

    def test_validation_keeps_unknowns_and_both_class_denominators(self):
        before = balance.evaluate([1]*5+[0]*3, [.8, .8, .85, .5, .1, .2, .1, .1])
        self.assertEqual(before['male']['unknown'], 1)
        self.assertEqual(before['male']['wrong'], 1)
        self.assertEqual(before['female']['total'], 3)
        after = balance.evaluate([1]*5+[0]*3, [.8]*5+[.2, .1, .9])
        self.assertGreater(after['balanced_recall'], before['balanced_recall'])
        self.assertFalse(balance.approval(before, after, True, True)[0])
        good = balance.evaluate([1]*5+[0]*3, [.8]*5+[.2, .1, .1])
        self.assertTrue(balance.approval(before, good, True, True)[0])
        self.assertFalse(balance.approval(before, good, False, True)[0])
        self.assertFalse(balance.approval(before, good, True, False)[0])
        self.assertFalse(balance.approval(good, good, True, True)[0])

    def test_photo_list_single_and_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            project, photos = root/"project", root/"photos"
            photos.mkdir()
            for i in range(3):
                (photos/f"{i}.png").write_bytes(cv2.imencode(".png", np.full((112, 45, 3), 20*i, np.uint8))[1].tobytes())
            self.assertEqual(attributes.import_photos(project, photos/"0.png", "male"), (1,0,0))
            self.assertEqual(attributes.import_photos(project, (photos/"1.png",), "female"), (1,0,0))
            self.assertEqual(attributes.import_photos(project, photos, "male"), (1,2,0))
            counts = attributes.sample_inventory(project)
            self.assertEqual((counts["male"],counts["female"]), (2,1))

    def test_builtin_choice_moves_with_the_installation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old = root/"v2.4.0"
            old.mkdir()
            model = old/"attributes-balanced.onnx"
            model.touch()
            with patch.object(attributes, "ACTIVE", old/"active.json"), patch.object(attributes, "BALANCED", model), \
                    patch.object(attributes, "get_classifier"):
                attributes._set_active(model)
            new = old.rename(root/"moved")
            with patch.object(attributes, "ACTIVE", new/"active.json"), patch.object(attributes, "BALANCED", new/model.name):
                self.assertEqual(attributes.active_model(), new/model.name)

    def test_only_restore_intact_previous_detector(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(local_app, "ACTIVE_MODEL", root/"detector.json"):
                first, second = root/"a.onnx", root/"b.onnx"
                first.write_bytes(b'a')
                second.write_bytes(b'b')
                local_app.remember_model(first)
                self.assertEqual(local_app.previous_model(), (True,None))
                local_app.remember_model(second)
                self.assertEqual(local_app.previous_model(), (True,str(first)))
                first.write_bytes(b'changed')
                self.assertEqual(local_app.previous_model(), (False,None))

    @unittest.skipUnless(attributes.BALANCED.exists(), "Run prepare_alternates.py to test the real model")
    def test_balanced_model_matches_preset_and_survives_roundtrip(self):
        head = attributes._heads(attributes.BALANCED)
        preset = json.loads((Path(attributes.__file__).parent/'presets'/'appearance-balanced.json').read_text(encoding='utf8'))
        np.testing.assert_array_equal(head['male_weight'].ravel(), np.float32(preset['weight']))
        self.assertEqual(float(head['male_bias'][0]), preset['bias'])
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(attributes, 'ACTIVE', root/'active.json'):
                p = attributes.import_model(root, attributes.BALANCED)
                self.assertTrue(attributes.get_classifier(p).pp)
                self.assertEqual(attributes.active_model(), p)
                self.assertEqual(attributes._digest(p), attributes._digest(attributes.BALANCED))
                attributes._set_active(None)
                self.assertIsNone(attributes.active_model())

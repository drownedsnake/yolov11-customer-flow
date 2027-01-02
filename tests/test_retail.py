"""Multi-view measurements must not impose a ratio or create extra people."""
from unittest import TestCase, mock, skipUnless
import numpy as np

from appearance_cues import VideoEvidence
from presence import ScreenCounter
import retail_head
import silhouette


class Outlines(TestCase):
    def test_widths_and_missing_rows(self):
        mask = np.zeros((192, 80), np.uint8)
        mask[:, 10:70] = 1
        mask[:28] = 0
        np.testing.assert_array_equal(silhouette.widths(mask), [0., .75, .75, .75, .75])
        for crop in [None, mask, np.zeros((60, 5, 3), np.uint8), np.zeros((60, 30, 3))]:
            self.assertIsNone(silhouette.person_mask(crop))

    def test_turns_get_separate_evidence_without_extra_counts(self):
        model = mock.Mock(use_cues=True)
        orient = mock.Mock()
        views = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
        frame = np.random.default_rng(6).integers(0, 256, (250, 200, 3), dtype=np.uint8)
        with mock.patch('silhouette.outline_vector', return_value=np.ones(8)), \
             mock.patch('silhouette.shape_score', return_value=1.) as shape, \
             mock.patch('appearance_cues.video_readings', side_effect=lambda m,ims: [[-2.]*4]*len(ims)):
            c = ScreenCounter(orient, model, .7, 3, 20, 2, (), ())
            for i, pose in enumerate(views, 1):
                orient.predict_with_gender.side_effect = lambda ims: [(*pose, .5)]*len(ims)
                for j in range(4):
                    n = (i-1)*4+j+1
                    c.observe(frame, [(7, 20, 10, 120, 225)], n, n)
            self.assertEqual([call.args[1] for call in shape.call_args_list], list(silhouette.VIEWS))
            self.assertEqual(c.counts['female'], 1)
            self.assertEqual(c.counts['male'], 0)
            self.assertEqual(len(c.finish()), 1)

    def test_no_substitute_for_missing_or_uncertain_view(self):
        im = np.zeros((140, 70, 3), np.uint8)
        views = silhouette.ViewEvidence()
        with mock.patch('silhouette.outline_vector', return_value=None) as compute:
            views.observe(im, (.43, .45, .12), 1.)
            views.observe(im, (.95, .05, .01), .1)
            compute.assert_not_called()
            views.observe(im, (.96, .15, 0.), 1.)
            compute.assert_called_once()
            self.assertEqual(views.support(), 0.)
        self.assertEqual(len(silhouette.view_parameters()), 3)

    def test_only_one_reading_per_view_and_no_silhouette_only_decision(self):
        ev = VideoEvidence()
        ev.views.values['front'] = (1., 500.)
        self.assertAlmostEqual(ev.views.support(), .25)
        self.assertEqual(ev.estimate(1,.5)[0], 'unknown')
        ev.add(1., 60, 1., [-.05]*4)
        self.assertEqual(ev.estimate(1,.5)[0], 'unknown')
        ev.views.values['back'] = (1., -500.)
        self.assertEqual(ev.views.support(), 0.)

    def test_strong_model_disagreement_and_no_quota(self):
        for scores, answer in [([4.,4.,4.,-4.], 'unknown'), ([0.]*4, 'unknown'),
                               ([-2.]*4, 'female'), ([2.]*4, 'male')]:
            for _ in range(9):
                ev = VideoEvidence()
                for i in range(4):
                    ev.add(.9, 60, 1., scores, i)
                self.assertEqual(ev.estimate(2,.7)[0], answer)

    @skipUnless(retail_head.VISION.exists() and silhouette.OUTLINE.exists(), 'Packaged models required')
    def test_installed_visual_models(self):
        image = np.full((132, 56, 3), 110, np.uint8)
        x = retail_head.logits([image])[0]
        z = retail_head.logits([255-image, image])
        self.assertTrue(np.isfinite(z).all())
        self.assertAlmostEqual(z[1], x, places=5)
        self.assertIsNone(silhouette.person_mask(image))
        self.assertEqual(silhouette.segmenter().get_inputs()[0].shape, [1, 3, 384, 256])

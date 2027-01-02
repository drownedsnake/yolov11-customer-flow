"""Verify boundaries, absence of quotas, and compatibility with user training."""
from unittest import TestCase, mock, skipUnless

import numpy as np

import appearance_cues as cues
import attributes
from presence import ScreenCounter, _Track, visibility
from video_dataset import attribute_suggestions


class Cues(TestCase):
    def test_length_cannot_choose_a_label(self):
        p = dict(cues.parameters(), intercept=0.)
        for hair in (cues.MISSING, (1., .25, .5), (1., .05, 0.)):
            self.assertEqual(cues.combine(.5, .5, np.zeros(9), 0., hair, p), .5)
        missing = cues.combine(.68, .68, np.zeros(9), -2., cues.MISSING, p)
        long_visible = cues.combine(.68, .68, np.zeros(9), -2., (1., .25, .5), p)
        self.assertGreater(missing, long_visible)
        self.assertAlmostEqual(1-long_visible, cues.combine(.32, .32, np.zeros(9), 2., (1., .25, .5), p))

    def test_rejects_multiple_heads_but_measures_a_single_region(self):
        data = np.zeros((64,64,6),np.float32)
        data[30:,10:54,4] = 8.
        data[5:35,23:37,1] = 12.
        quality, extent, below = cues.measure(data, .4)
        self.assertGreater(quality, .90)
        self.assertGreater(extent, .15)
        self.assertGreater(below, 0.)
        data[4:34,40:54,1] = 12.
        self.assertEqual(cues.measure(data,.4), cues.MISSING)
        self.assertEqual(cues.measure(np.zeros_like(data),.4), cues.MISSING)

    def test_no_cap_on_either_class_and_batch_order_does_not_matter(self):
        model = mock.Mock()
        model.run.side_effect = lambda imgs, *args: (np.zeros((len(imgs),1280),np.float32)
            if args else np.array([im[0,0,0]/100 for im in imgs]))
        with mock.patch.object(cues, 'hair_features', return_value=cues.MISSING):
            for p in (.1,.9):
                crop = np.full((120,50,3), p*100, np.uint8)
                alone = cues.refine(model,[crop],np.array([p]))
                many = cues.refine(model,[crop]*17,np.full(17,p))
                self.assertTrue(np.allclose(many,alone[0]))
                self.assertTrue(np.all(many>.7) if p>.5 else np.all(many<.3))

    def test_clipped_occupants_count_but_are_not_training_suggestions(self):
        clf = mock.Mock()
        clf.predict.side_effect = lambda imgs: [('male', .99)]*len(imgs)
        im = np.full((220, 260, 3),50,np.uint8)
        boxes = [(15,1.5,80,170), (130,30,194,200)]
        self.assertEqual(attribute_suggestions(im,boxes,clf), ['unknown','male'])
        self.assertEqual(visibility((20,10,80,210),im.shape[:2],[(20,10,80,60)])[1],0.)
        self.assertLess(visibility((20,10,80,210),im.shape[:2],[(20,110,80,210)])[1],.40)
        pose = mock.Mock()
        pose.predict_with_gender.side_effect = lambda imgs: [(.1,.05,.95,.5)]*len(imgs)
        counter=ScreenCounter(pose,clf,.7,6,3,2,(),())
        for i in range(1,5):
            obs=counter.observe(im,[(n,*b) for n,b in enumerate(boxes)],i,i)
        expected = dict(male=1,female=0,unknown=1,back=2)
        self.assertEqual(counter.counts,expected)
        self.assertEqual(counter.visible(obs),expected)
        self.assertEqual(len(counter.finish()),2)

    def test_strong_view_disagreement_abstains(self):
        track = _Track(1)
        for i in range(7):
            f,s,b,p = (.92,.02,.06,.96) if i<4 else (.04,.03,.96,.03)
            track.add(f,s,b,p,1.,(i,10,80))
        track.estimate(2,.7)
        self.assertEqual(track.gender,'unknown')
        self.assertEqual(track.pose,'front')

    @skipUnless(attributes.BALANCED.is_file() and cues.PARTS.is_file(), 'Model files required')
    def test_integrated_models_and_custom_override(self):
        base = attributes.get_classifier(attributes.BALANCED)
        self.assertTrue(base.use_cues)
        self.assertFalse(attributes.get_classifier(attributes.BASE).use_cues)
        img = np.full((160,70,3), 90, np.uint8)
        self.assertEqual(cues.parts_model().get_inputs()[0].shape,[1,256,256,3])
        self.assertEqual(len(cues.hair_features(img)),3)
        self.assertTrue(np.isfinite(cues.refine(base,[img],np.array([.67]))).all())
        self.assertEqual(base.predict([None]),[('unknown',0.)])


class VideoVoting(TestCase):
    def test_weak_repeats_cannot_outvote_clear_samples(self):
        evidence = cues.VideoEvidence()
        self.assertEqual(evidence.estimate(2, .7), ('unknown',0.,None))
        for i in range(40):
            quality, value = (1., -2.5) if i in (1,8,14) else (.1, +3.)
            if evidence.accepts(quality,60):
                evidence.add(quality,60,1.,[value]*3,i)
        self.assertEqual(len(evidence.best),3)
        self.assertEqual(evidence.estimate(2,.7)[0],'female')
        self.assertFalse(evidence.accepts(1.,18))

    def test_strong_model_conflict_and_exact_ties_remain_unknown(self):
        for sample in ([4.,-4.,4.],[0.,0.,0.]):
            ev=cues.VideoEvidence()
            for _ in range(2):
                ev.add(1.,70,1.,sample)
            self.assertEqual(ev.estimate(2,.5)[0],'unknown')

    def test_automatic_video_classification_survives_unknown_pose(self):
        frame=np.full((160,200,3),55,np.uint8)
        cls=mock.Mock(use_cues=True)
        pose=mock.Mock()
        pose.predict_with_gender.side_effect=lambda imgs:[(.33,.33,.34,.1)]*len(imgs)
        with mock.patch.object(cues, 'video_readings', side_effect=lambda m,ims: [[-3.]*3]*len(ims)):
            counter=ScreenCounter(pose,cls,.7,12,3,2,(),())
            for i in range(1,7):
                counter.observe(frame,[(1,10,10,80,145)],i,i)
        self.assertEqual(counter.finish()[0][6:8],('unknown','female'))
        self.assertEqual(counter.counts,dict(male=0,female=1,unknown=0,back=0))

    def test_user_model_has_priority_over_builtin_pose_estimate(self):
        frame=np.full((160,200,3),55,np.uint8)
        cls=mock.Mock(use_cues=False, pp=False, personal=True)
        cls.predict.side_effect=lambda imgs:[('female',.93)]*len(imgs)
        pose=mock.Mock()
        pose.predict_with_gender.side_effect=lambda imgs:[(.95,.01,.04,.01)]*len(imgs)
        counter=ScreenCounter(pose,cls,.7,12,3,2,(),())
        with mock.patch.object(cues,'video_readings',side_effect=AssertionError):
            for i in range(1,5):
                counter.observe(frame,[(1,10,10,80,145)],i,i)
        self.assertEqual(counter.finish()[0][7],'female')

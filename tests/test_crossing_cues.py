"""Crossing classification must observe actual poses, including later turns."""
from unittest import TestCase, mock
import numpy as np

from flow import TrackViews
import silhouette


class CrossingOutlines(TestCase):
    def test_lower_ranked_turn_is_used_once_and_does_not_replace_original_crops(self):
        view = TrackViews(mock.Mock(use_cues=True), .70, 6)
        # Four pictures. Only the fourth has a clear side-on view.
        imgs = [np.full((170, 60, 3), i, np.uint8) for i in range(4)]
        view.views[1] = [(i, 145-i*8, crop, 1.) for i, crop in enumerate(imgs)]
        pose = mock.Mock()
        poses = [(1.,0.,0.),(0.,0.,1.),(1.,0.,0.),(0.,1.,0.)]
        pose.predict.return_value = poses
        with mock.patch('orientation.get_orientation', return_value=pose), \
             mock.patch('silhouette.outline_vector', return_value=np.ones(8)), \
             mock.patch('silhouette.shape_score', return_value=-.4) as shape, \
             mock.patch('appearance_cues.video_readings', return_value=np.full((3,4), -2.)) as read:
            value = view.classify(1, 4)
        self.assertEqual(value[0], 'female')
        self.assertEqual([c.args[1] for c in shape.call_args_list], ['front','back','side'])
        self.assertEqual([im[0,0,0] for im in read.call_args.args[1]], [0,1,2])
        self.assertEqual(len(view.views[1]),4)

    def test_small_crops_or_custom_classifier_do_not_trigger_builtin_outline(self):
        model = mock.Mock(use_cues=False)
        model.predict.return_value = [('male',.9)]*2
        track = TrackViews(model, .7, 6)
        img = np.ones((150, 50, 3),dtype=np.uint8)
        track.views[1] = [(1,100,img,1.),(2,110,img,1.)]
        with mock.patch('orientation.get_orientation', side_effect=AssertionError):
            self.assertEqual(track.classify(1,2)[0], 'male')
            model.use_cues = True
            track.views[1] = [(1,100,img[:,:18],1.),(2,110,img[:,:18],1.)]
            self.assertEqual(track.classify(1,2), ('unknown',0.))

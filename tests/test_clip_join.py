"""Only continuous, camera-consistent seams may reduce screen totals."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openpyxl import load_workbook

from batch_flow import retime_results, run_batch
from reporting import write_flow_report


class ClipJoin(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        r = np.random.default_rng(112)
        self.background = r.integers(5, 100, (160, 320, 3), dtype=np.uint8)
        self.shirt = r.integers(10, 80, (80, 40, 3), dtype=np.uint8)
        self.shirt[:, :, 2] += 140
        self.frames = {}
        self.pose = Mock()
        self.pose.predict_with_gender.side_effect = lambda crops: [(.94,.04,.02,.5)]*len(crops)

    def video(self, name, start, dx=3, background=None, shirt=None):
        path = self.root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320,160))
        self.assertTrue(writer.isOpened())
        self.frames[path] = []
        for i in range(10):
            x = start+dx*i
            im = (self.background if background is None else background).copy()
            im[35:115,x:x+40] = self.shirt if shirt is None else shirt
            self.frames[path].append(np.array([[x,35,x+40,115,.95]], np.float32))
            writer.write(im)
        writer.release()
        return path

    def run_videos(self, videos, **options):
        model = Mock()
        model.detect.side_effect = [d for video in videos for d in self.frames[video]]
        with patch('flow.get_detector',return_value=model), patch('orientation.get_orientation',return_value=self.pose):
            rows = run_batch(videos, count_mode="screen", moving_only=True, workers=1,
                             screen_direction='right', classify=False, **options)
        for row in rows:
            self.assertFalse(row.get('error'),row.get('error'))
            self.assertNotIn('_edges',row)
            self.assertEqual(row['total_people'],len(row['events']))
            self.assertEqual(row['total_people'],row['unknown'])
            for matrix in ('motion','breakdown'):
                self.assertEqual(sum(sum(v.values()) for v in row[matrix].values()),row['total_people'])
        return rows

    def test_continuity_in_three_clips_and_export(self):
        clips = [self.video('12590%d_001.avi'%i,30+i*30) for i in range(3)]
        updates = {}
        rows = self.run_videos(clips,progress=lambda p:updates.update({p['index']:p}))
        self.assertEqual([r['total_people'] for r in rows], [1,0,0])
        self.assertEqual([r['stitched_count'] for r in rows], [0,1,1])
        self.assertEqual([updates[i]['total_people'] for i in range(3)], [1,0,0])
        self.assertEqual(updates[2]['completed'],3)
        self.assertEqual(rows[0]['motion']['forward']['unknown'],1)
        retimed = retime_results(rows, datetime(2026,1,1,10))
        path = self.root/'joined.xlsx'
        write_flow_report(retimed, path)
        book = load_workbook(path, read_only=True)
        try:
            self.assertEqual(list(book['汇总'].values)[-1][5],1)
            self.assertEqual(len(list(book['出现明细'].values)),3)
            video = list(book['视频明细'].values)
            column = video[1].index("跨段去重数")
            self.assertEqual([row[column] for row in video[2:]], [0,1,1])
        finally:
            book.close()

    def test_turn_across_seam_uses_both_endpoints(self):
        clips = [self.video('010000.avi',30),self.video('010001.avi',60,-3)]
        rows = self.run_videos(clips)
        self.assertEqual([r['total_people'] for r in rows],[1,0])
        self.assertEqual(rows[0]['motion']['unknown']['unknown'],1)
        self.assertEqual(rows[0]['events'][0][12],'unknown')

    def test_gap_skip_wrong_camera_people_and_explicit_off(self):
        first = self.video('010000.avi',30)
        second = self.video('010001.avi',60)
        for path,opts in [
                (second,dict(stitch_mode='off')),
                (second,dict(stitch_breaks=[1])),
                (self.video('010005.avi',60),dict(stitch_mode='continuous')),
                (self.video('other/010001.avi',60),{}),
                (second,dict(overrides={str(second):dict(roi=[(1,1),(318,1),(318,158),(1,158)])}))]:
            with self.subTest(path=path,opts=opts):
                self.assertEqual(sum(r['total_people'] for r in self.run_videos([first,path],**opts)),2)
        for kwargs in (dict(start=206),dict(start=60,background=255-self.background),dict(start=60,shirt=self.shirt[:,:,::-1])):
            other = self.video('010001.avi',**kwargs)
            with self.subTest(keys=kwargs.keys()):
                self.assertEqual(sum(r['total_people'] for r in self.run_videos([first,other])),2)

    def test_occluded_at_cut_requires_both_sides_and_compatible_motion(self):
        first = self.video("113000.avi", 30)
        second = self.video("113001.avi", 60)
        blank = np.empty((0, 5), np.float32)
        self.frames[first][-3:] = [blank] * 3
        # A track which is already visible on the other side of a long
        # gap cannot provide evidence of a two-sided occlusion.
        self.assertEqual(sum(r["total_people"] for r in self.run_videos([first,second])), 2)
        self.frames[second][:3] = [blank] * 3
        rows = self.run_videos([first,second])
        self.assertEqual([r["total_people"] for r in rows], [1,0])
        alien = self.video("113001.avi", 60, shirt=self.shirt[:,:,::-1])
        self.frames[alien][:3] = [blank] * 3
        self.assertEqual(sum(r["total_people"] for r in self.run_videos([first,alien])), 2)

    def test_unknown_time_needs_explicit_continuity(self):
        clips = [self.video('partA.avi',30),self.video('partB.avi',60)]
        self.assertEqual([r['total_people'] for r in self.run_videos(clips)], [1,1])
        rows = self.run_videos(clips,stitch_mode='continuous')
        self.assertEqual([r['total_people'] for r in rows],[1,0])

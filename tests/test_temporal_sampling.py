"""Equal-quality observations should include turns, without resampling every frame."""
from unittest import TestCase
from appearance_cues import VideoEvidence

class DistributionTests(TestCase):
    def sample(self, sequence):
        ev = VideoEvidence()
        for frame,priority in sequence:
            point = (frame,52,91)
            if ev.accepts(priority, 54, point):
                ev.add(priority,54,1.,[1.,1.,1.,1.],point)
        return ev

    def test_first_frames_do_not_lock_a_long_track(self):
        e = self.sample([(i,1.) for i in [1,2,3,10,20,30]])
        seen = sorted(item[-1][0] for item in e.best)
        self.assertEqual(len(seen),3)
        self.assertEqual(seen[0],1)
        self.assertGreaterEqual(seen[1],10)
        self.assertGreaterEqual(seen[2],20)

    def test_still_clearer_frames_remain_preferred(self):
        ev = self.sample([(1,.8),(2,.9),(3,1.),(100,.7),(200,.6)])
        self.assertEqual([a[-1][0] for a in ev.best],[3,2,1])
        self.assertFalse(ev.accepts(1, 13, (1000,0,0)))

    def test_ties_have_bounded_sampling_cost(self):
        ev = VideoEvidence()
        n=0
        for frame in range(1,3001):
            p=(frame,0,0)
            if ev.accepts(1.,50,p):
                ev.add(1.,50,1.,[1.]*4,p)
                n += 1
        self.assertLessEqual(n,12)
        self.assertEqual(len(ev.best),3)

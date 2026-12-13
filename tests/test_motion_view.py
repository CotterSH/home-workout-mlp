import unittest
import numpy as np

class MotionViewTests(unittest.TestCase):
    def test_projection_bounds_and_timing(self):
        from utils.motion_view import project
        from utils.clips import clips,raw_path
        from scripts.p1_2_post_processing import process
        for r in clips():
            if r['split']!='test':continue
            with np.load(raw_path(r)) as z:
                x=process(z['xyz'])
            points=project(x,310,406)
            self.assertEqual(points.shape,(len(x),33,2))
            self.assertTrue(((points>=0)&(points<[310,406])).all())

    def test_projection_no_pose(self):
        from utils.motion_view import project
        self.assertEqual(project(np.empty((0,33,3)),310,406).shape,(0,33,2))

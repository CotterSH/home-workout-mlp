import unittest
import numpy as np
from scripts.recorded import recordings
from utils.clips import CLASSES, clips
from utils.model import design
from scripts.p1_2_post_processing import process


class RecordedTest(unittest.TestCase):
    def test_separate_test(self):
        items = recordings()
        self.assertEqual(len(items), 6)
        self.assertEqual({a for _, a, _ in items}, set(CLASSES))
        self.assertTrue({n for n, _, _ in items}.isdisjoint(r['name'] for r in clips()))

    def test_full_recordings(self):
        total = 0
        for name, _, path in recordings():
            with np.load(path, allow_pickle=False) as data:
                xyz = data['xyz']
            total += len(xyz)
            x = design(process(xyz), 'joint4')
            self.assertEqual(x.shape, ((len(xyz)-30)//15+1, 4), name)
            self.assertTrue(np.isfinite(x).all(), name)
        self.assertEqual(total, 4088)

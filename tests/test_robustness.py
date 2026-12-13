import csv
import unittest
import numpy as np
from scripts.crop_dev import path_for
from scripts.robustness import train_data
from utils.clips import RESULTS, clips, folds
from utils.window_scores import nearest


class RobustnessTests(unittest.TestCase):
    def test_crops_remain_in_original_fold(self):
        for row in clips():
            if row['split'] != 'dev':
                with self.assertRaises(ValueError):
                    path_for(row)
        for train, val in folds(clips()):
            for keep in (.65, .8):
                a = {path_for(r, keep) for r in train}
                b = {path_for(r, keep) for r in val}
                self.assertEqual((len(a),len(b)),(24,6))
                self.assertFalse(a & b)
                self.assertTrue(all(p.is_file() for p in a|b))

    def test_equal_size_control(self):
        a,b = np.ones((3,4)), np.zeros((3,4))
        data = train_data(a,b)
        self.assertEqual(data['repeat'].shape,data['augment'].shape)
        np.testing.assert_array_equal(data['repeat'][3:],a)
        np.testing.assert_array_equal(data['augment'][3:],b)
        np.testing.assert_array_equal(train_data(a,b[:0])['augment'],data['repeat'])

    def test_paired_changes(self):
        with (RESULTS/'robustness.csv').open() as f:
            stats = list(csv.DictReader(f))
        self.assertEqual(len(stats),9)
        ref = {r['view']:int(r['hits']) for r in stats if r['training']=='original'}
        for row in stats:
            self.assertEqual(int(row['n']),90)
            self.assertEqual(int(row['hits']),ref[row['view']]+int(row['fixed'])-int(row['lost']))

    def test_window_display(self):
        self.assertIsNone(nearest(0,0))
        for count in (1,2,41,48):
            for i in range(15*(count-1)+30):
                k = nearest(i,count)
                self.assertTrue(15*k <= i < 15*k+30)
                self.assertLessEqual(abs(i-15*k-14.5), min(abs(i-j*15-14.5) for j in range(count)))
            self.assertIsNone(nearest(15*(count-1)+30,count))

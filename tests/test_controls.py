import unittest
import numpy as np

class Controls(unittest.TestCase):
    def test_time_grid(self):
        from scripts.controls import resample
        x=np.arange(50,dtype=np.float32)[:,None,None]*np.ones((1,33,3),np.float32)
        np.testing.assert_array_equal(resample(x,25,25),x)
        z=resample(x,25,30)
        self.assertEqual(z.shape,(59,33,3))
        self.assertAlmostEqual(z[30,0,0],25.)
        self.assertLessEqual(z[-1,0,0],49.)

    def test_ablation(self):
        from scripts.controls import drop
        a=np.ones((7,4),np.float32)
        b=drop(a,1)
        np.testing.assert_array_equal(b[:,1],0.)
        np.testing.assert_array_equal(b[:,[0,2,3]],1.)
        np.testing.assert_array_equal(a,1.)

    def test_paired_development_only(self):
        import csv
        from utils.clips import clips, RESULTS, CLASSES
        dev={r['name']:int(r['fold']) for r in clips() if r['split']=='dev'}
        with (RESULTS/'control_predictions.csv').open() as f:
            details=list(csv.DictReader(f))
        with (RESULTS/'controls.csv').open() as f:
            summary=list(csv.DictReader(f))
        self.assertEqual(len(summary),7)
        self.assertEqual(len(details),630)
        for c in summary:
            group=[r for r in details if r['condition']==c['condition']]
            self.assertEqual(len(group),90)
            self.assertEqual({(r['video'],int(r['seed'])) for r in group},
                             {(video,s) for video in dev for s in (7,42,2026)})
            for r in group:
                self.assertEqual(dev[r['video']],int(r['fold']))
                self.assertEqual(r['predicted'],max(CLASSES,key=lambda k:float(r[k])))
            self.assertEqual(int(c['hits']),sum(r['actual']==r['predicted'] for r in group))
            self.assertEqual(int(c['hits']),sum(int(c[a]) for a in CLASSES))
            self.assertEqual(int(c['flips']),sum(r['predicted']!=r['original'] for r in group))

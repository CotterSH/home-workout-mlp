import unittest
import numpy as np
from pathlib import Path

class Checks(unittest.TestCase):
    def test_no_leakage(self):
        from utils.clips import clips, folds
        data = clips()
        dev = {r['name'] for r in data if r['split']=='dev'}
        seen=[]
        for tr, va in folds(data):
            self.assertEqual(len(tr),24)
            self.assertEqual(len(va),6)
            self.assertEqual({r['name'] for r in tr+va},dev)
            seen.extend(r['name'] for r in va)
        self.assertEqual(len(seen),30)
        self.assertEqual(set(seen),dev)

    def test_feature_geometry(self):
        self.assertTrue(Path('utils/model.py').exists())
        from utils.model import angle, signals
        e=np.eye(3)
        self.assertAlmostEqual(angle(e[0], e[0]*0, e[1]), 90.,places=3)
        x=np.random.default_rng(42).normal(size=(60,33,3))
        v=signals(x)
        self.assertEqual(v.shape,(60,5))
        np.testing.assert_allclose(v,signals(x*3+8),atol=1e-5)
        np.testing.assert_allclose(v,signals(x*[-1,1,1]),atol=1e-5)

    def test_missing_and_short(self):
        from scripts.p1_2_post_processing import process
        from scripts.p2_create_dataset import windows
        a=np.ones((60,33,3),dtype=np.float32)
        a[10:13]=np.nan
        clean=process(a)
        self.assertTrue(np.isfinite(clean).all())
        self.assertEqual(len(windows(clean)),3)
        self.assertEqual(len(windows(clean[:29])),0)
        self.assertEqual(len(process(a[10:13])),0)

    def test_tensor_shapes(self):
        self.assertTrue(Path('utils/model.py').exists())
        from utils.model import design
        x=np.random.default_rng(9).normal(size=(60,33,3))
        for variant,dim in [('xyz',2970),('joint4',4),('arm5',5),('full5',5)]:
            self.assertEqual(design(x,variant).shape,(1 if variant=='full5' else 3,dim))

    def test_demo_from_keypoints(self):
        from scripts.demo import classify
        from utils.clips import CLASSES,raw_path,clips
        self.assertIn(classify(raw_path(clips()[0]))['predicted'],CLASSES)

    def test_unknown_pose(self):
        from scripts.p4_predict import score
        empty=np.full((60,33,3),np.nan)
        self.assertEqual(score(empty,None,'joint4')['predicted'],'Unclassified')

    def test_separate_crop_records(self):
        from utils.clips import DATA,clips
        test={r['name'] for r in clips() if r['split']=='test' and r['action']=='JumpingJack'}
        self.assertEqual({p.stem for p in (DATA/'crop').glob('*.npz')},test)

    def test_reported_results(self):
        import csv
        from utils.clips import RESULTS
        with (RESULTS/'test/predictions.csv').open() as f:
            data=list(csv.DictReader(f))
        for v,hits in [('xyz',14),('joint4',13)]:
            rows=[r for r in data if r['model']==v]
            self.assertEqual(len({r['video'] for r in rows}),15)
            self.assertEqual(sum(r['actual']==r['predicted'] for r in rows),hits)

    def test_loss_breakdown(self):
        import csv
        from utils.clips import RESULTS
        with (RESULTS/'cv_loss_breakdown.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),8)
        with (RESULTS/'cv_summary.csv').open() as f:
            for item in csv.DictReader(f):
                group=[r for r in rows if r['model']==item['variant']]
                self.assertEqual(sum(int(r['n']) for r in group),90)
                self.assertAlmostEqual(sum(int(r['n'])*float(r['mean_loss']) for r in group)/90,
                                       float(item['nll']),places=5)

    def test_before_interpolation(self):
        import csv
        from utils.clips import RESULTS
        with (RESULTS/'g13_tilt.csv').open() as f:
            rows=list(csv.DictReader(f))
        angles=[float(r['raw_tilt_deg']) for r in rows if r['raw_tilt_deg']]
        self.assertEqual((len(rows),len(angles)),(101,40))
        self.assertAlmostEqual(np.median(angles),55.83,places=2)

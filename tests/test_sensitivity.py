import unittest
import numpy as np

class Sensitivity(unittest.TestCase):
    def test_yaw_only(self):
        from scripts.sensitivity import yaw
        from utils.model import design
        x=np.random.default_rng(14).normal(size=(60,33,3)).astype('float32')
        y=yaw(x,45)
        np.testing.assert_allclose(x[:,:,1],y[:,:,1])
        np.testing.assert_allclose(yaw(y,-45),x,atol=2e-6)
        np.testing.assert_allclose(design(x,'joint4'),design(y,'joint4'),atol=2e-6)

    def test_condition_pairs(self):
        from scripts.sensitivity import variants
        x=np.random.default_rng(1).normal(size=(90,33,3)).astype('float32')
        cases=variants(x,'joint4')
        self.assertEqual(cases['whole'].shape,(5,4))
        np.testing.assert_array_equal(cases['whole'][:1],cases['first'])
        np.testing.assert_array_equal(cases['whole'][-1:],cases['last'])

    def test_out_of_fold_pairs(self):
        import csv
        from utils.clips import RESULTS,clips
        dev={r['name']:int(r['fold']) for r in clips() if r['split']=='dev'}
        with (RESULTS/'sensitivity_paired.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),900)
        keys=set()
        for r in rows:
            self.assertEqual(dev[r['video']],int(r['fold']))
            keys.add((r['model'],r['seed'],r['video'],r['condition']))
        self.assertEqual(len(keys),900)
        for group in ('xyz','joint4'):
            with (RESULTS/'sensitivity.csv').open() as f:
                results={x['condition']:x for x in csv.DictReader(f) if x['model']==group}
            for r in results.values():
                self.assertEqual(int(r['hits']),int(results['whole']['hits'])-int(r['lost'])+int(r['gained']))
            if group=='joint4':
                for cond in ('yaw45','yaw_minus45'):
                    self.assertEqual(int(results[cond]['flips']),0)

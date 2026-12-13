import csv
import unittest
import numpy as np
from scripts.reserve import choose
from scripts.reserve_poses import manifest
from scripts.wrist import crossings, extra, relative_height, OUT, inputs
from utils.clips import clips


def read(file):
    with (OUT/file).open() as f:
        return list(csv.DictReader(f))


class WristTests(unittest.TestCase):
    def test_crossings_ignore_neutral_band(self):
        self.assertEqual(crossings(np.array([-.6,-.03,.08,-.04,.7,.0,-.5])),2)
        self.assertEqual(crossings(np.array([.1,-.1,.1,-.1])),0)
        self.assertEqual(crossings(np.array([1.,1.,1.])),0)

    def test_relative_units(self):
        xyz=np.zeros((45,33,3),np.float32)
        xyz[:,11:13,1]=1.
        xyz[:,15:17,1]=np.linspace(0,2,45)[:,None]
        h=relative_height(xyz)
        np.testing.assert_allclose(h,relative_height(xyz*3+10),atol=1e-6)
        self.assertEqual(extra(h).shape,(2,2))
        self.assertEqual(extra(h[:29]).shape,(0,2))

    def test_dev_only(self):
        for r in clips():
            if r['split']!='dev':
                with self.assertRaises(ValueError):
                    inputs(r,'full')
        self.assertEqual(len(manifest()),24)

    def test_decision_needs_no_label(self):
        self.assertEqual(choose(0,'A','B'),'A')
        self.assertEqual(choose(1,'A','B'),'B')
        for r in read('switch_dev.csv'):
            self.assertEqual(r['predicted'],r[r['used']])

    def test_control_and_pairs(self):
        pred=read('predictions.csv')
        self.assertEqual(len({(r['training'],r['feature'],r['view'],r['video'],r['seed']) for r in pred}),1620)
        for s in read('summary.csv'):
            group=[r for r in pred if all(r[k]==s[k] for k in ('training','view','feature'))]
            self.assertEqual(len(group),90)
            self.assertEqual(int(s['errors']),sum(r['control']!=r['actual'] for r in group)-int(s['fixed'])+int(s['lost']))

    def test_reserve_pairs(self):
        rows=read('reserve_predictions.csv')
        self.assertEqual(len(rows),240)
        for view in ['full','crop']:
            for r in manifest():
                p={x['model']:x for x in rows if x['view']==view and x['video']==r['name']}
                self.assertEqual(set(p),{'original','control','span','cross','switch'})
                chosen=choose(int(p['switch']['active']),p['control'],p['cross'])
                self.assertEqual(chosen['predicted'],p['switch']['predicted'])

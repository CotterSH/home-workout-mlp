"""Regression tests use synthetic points and the checked-in clip manifest."""
from pathlib import Path
import unittest
from collections import Counter

import numpy as np

from scripts.p1_2_post_processing import process
from scripts.p2_create_dataset import windows
from utils.clips import CLASSES, clips


class MotionTests(unittest.TestCase):
    def test_window_endpoints(self):
        points = np.zeros((60, 33, 3))
        points[:, 0, 0] = np.arange(60)
        self.assertEqual(len(windows(points[:29])), 0)
        self.assertEqual(len(windows(points[:30])), 1)
        np.testing.assert_array_equal(windows(points)[:, -1, 0], [29, 44, 59])

    def test_missing_and_floor(self):
        points = np.ones((5, 33, 3), dtype=np.float32)
        points[:, 31, 1] = -2
        points[[0, 2, 4]] = np.nan
        clean = process(points)
        self.assertTrue(np.isfinite(clean).all())
        np.testing.assert_allclose(clean[:, 31, 1], 0)
        np.testing.assert_allclose(clean[:, 11, 1], 3)
        self.assertEqual(len(process(points[:1])), 0)

    def test_crop_origin_and_rescaling(self):
        from scripts.focus import full_x
        self.assertAlmostEqual(full_x(0.5, 80, 320), 0.625)
        self.assertAlmostEqual(full_x(0.2, 0, 320), 0.2)

    def test_development_folds_never_use_test(self):
        from scripts.compare import folds
        seen = []
        for train, val in folds(clips()):
            self.assertEqual(len(train), 12)
            self.assertEqual(Counter(r['action'] for r in val), Counter(CLASSES))
            self.assertEqual({r['split'] for r in train + val}, {'train'})
            self.assertEqual(len({(r['action'], r['source_group']) for r in train + val}), 15)
            seen.extend(r['file_path'] for r in val)
        self.assertEqual(Counter(seen), Counter(r['file_path'] for r in clips() if r['split']=='train'))

    def test_feature_invariance(self):
        from scripts.compare import features, angle
        a, b, c = np.eye(3)[0:1], np.zeros((1, 3)), np.eye(3)[1:2]
        self.assertAlmostEqual(float(angle(a, b, c)[0]), 90.)
        x = np.random.default_rng(3).normal(size=(40, 33, 3))
        np.testing.assert_allclose(features(x), features(3 * x + 2), atol=1e-5)
        x[:, :, 0] *= -1
        np.testing.assert_allclose(features(x), features(x * [-1, 1, 1]), atol=1e-5)




class AnalysisTests(unittest.TestCase):
    def test_centroid_distance_does_not_depend_on_other_queries(self):
        from scripts.compare import distances
        train = np.array([[1., 3.], [3., 3.], [4., 3.], [6., 3.], [9., 3.], [11., 3.]])
        labels = np.array([0, 0, 1, 1, 2, 2])
        q = np.array([[5., 3.], [1000., 40.]])
        scored = distances(train, labels, q)
        np.testing.assert_allclose(scored[0], distances(train, labels, q[:1])[0])
        self.assertTrue(np.isfinite(scored).all())
        self.assertEqual(scored[0].argmin(), 1)
        self.assertEqual(scored[0, 1], 0.)

    def test_audit_is_separate_from_test_set(self):
        from scripts.focus import AUDIT, CASE
        from utils.clips import raw_path
        rows = [r for r in clips() if r["split"] == "test"]
        self.assertEqual(len(rows), 6)
        self.assertNotIn(AUDIT / f"{CASE}.npz", [raw_path(r) for r in rows])

    def test_animation_preserves_frames_and_both_views(self):
        from PIL import Image
        from utils.clips import ROOT
        gif = ROOT / "results" / "tracking.gif"
        self.assertTrue(gif.is_file())
        with Image.open(gif) as image:
            self.assertEqual(image.n_frames, 36)
            image.seek(image.n_frames - 1)
            self.assertGreater(image.width, image.height)
            self.assertGreater(len(image.getcolors()), 10)

    def test_matched_comparison_keeps_the_crop_out_of_test_counts(self):
        import csv
        from utils.clips import ROOT
        path = ROOT / "results" / "matched_comparison.csv"
        self.assertTrue(path.is_file())
        with path.open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 6)
        self.assertEqual({r["video"] for r in records},
                         {Path(r["file_path"]).stem for r in clips() if r["split"] == "test"})
        for column in ("mlp_12", "centroid_12", "centroid_15"):
            self.assertTrue(all(r[column] in CLASSES for r in records))

    def test_demo_handles_incomplete_motion(self):
        from scripts.demo import classify
        with self.assertRaisesRegex(ValueError, "30"):
            classify(np.zeros((29, 33, 3)))
        with self.assertRaisesRegex(ValueError, "30"):
            classify(np.full((70, 33, 3), np.nan))

    def test_demo_matches_saved_predictions_without_filename(self):
        from scripts.demo import classify
        from utils.clips import raw_path
        row = next(r for r in clips() if r["split"] == "test" and r["action"] == "JumpingJack"
                   and r["source_group"] == "g06")
        with np.load(raw_path(row)) as data:
            result = classify(data["xyz"])
        self.assertEqual(result["MLP"], "BodyWeightSquats")
        self.assertEqual(result["centroid"], "JumpingJack")
        self.assertEqual(result["windows"], 3)


if __name__ == "__main__":
    unittest.main()

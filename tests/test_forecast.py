import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cue import forecast as f
from cue import language, scoring
from cue.runner import dump


class ForecastTests(unittest.TestCase):
    def test_block_boundaries(self):
        blocks = f.universe()[:100000].reshape(20, 5000, 9)
        self.assertTrue((blocks[:, :, 0] < blocks[:, :, -1]).all())
        for seed in [100, 119]:
            parts = f.split("chain", seed, None)
            self.assertEqual([len(p[1]) for p in parts], [5000, 1000, 2000, 2000])
            x = np.vstack([p[0] for p in parts])
            self.assertEqual(len(np.unique(x, axis=0)), 10000)
            for x, y, g in parts:
                n = len(y) // 2
                np.testing.assert_array_equal(x[:n], -x[n:])
                np.testing.assert_array_equal(y[:n], 1 - y[n:])
                np.testing.assert_array_equal(g[:n], g[n:])
        with self.assertRaises(ValueError):
            f.split("chain", 120, None)

    def test_blind_prediction(self):
        parts = f.split("chain", 100, None)
        record = []
        original = f.present

        def observe(state, x, t):
            if x is parts[-1][0]:
                record.append("test")
            return original(state, x, t)

        def predict(x, y, test):
            record.append("predict")
            return np.zeros(len(test))

        with (
            patch.object(f, "present", observe),
            patch.object(f, "predict", predict),
            warnings.catch_warnings(),
            threadpool_limits(1),
        ):
            warnings.simplefilter("ignore")
            d, _ = f.evaluate(parts, 100, 0.9, False)
        self.assertEqual(record, ["test"] + ["predict"] * 5 + ["test"])
        np.testing.assert_array_equal(
            d.tag, np.random.default_rng(5100).choice([-1, 1], 2000)
        )
        self.assertAlmostEqual(scoring.losses(d)["baseline"], d.flip.mean())

    def test_redo_one_block(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = ("chain", 101, 0.9, False, None, root, "key")
            f.worker(args)
            f.worker(args)
            path = next(root.glob("*.gz"))
            saved = next(Path("forecast").glob("chain-*/101-0.9-0.csv.gz"))
            np.testing.assert_allclose(pd.read_csv(path), pd.read_csv(saved), atol=1e-7)
            path.write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                f.worker(args)
            with self.assertRaises(ValueError):
                f.worker(("chain", 120, 0.9, False, None, root, "key"))
            self.assertEqual(len(list(root.glob("*.failure"))), 1)

    def test_vision_roles(self):
        rows = np.arange(10000)
        with patch.object(f, "images", return_value=(rows[:, None], rows % 2)):
            parts = f.split("fashion", 104, None)
        self.assertEqual(len(np.unique(np.concatenate([p[0] for p in parts]))), 9600)
        self.assertTrue(all(p[1].mean() == 0.5 for p in parts))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "mnist-t10k-images-idx3-ubyte.gz").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                f.images("mnist", root)
            with self.assertRaises(ValueError):
                scoring.score(root)
            with self.assertRaises(ValueError):
                f.run("mnist", root, root, 0)

    def test_zero_variance_and_serialization(self):
        np.testing.assert_array_equal(
            f.predict(None, np.zeros(5), np.ones(3)), np.zeros(3)
        )
        h = [np.array([[-1.0], [-1.0], [1.0], [1.0]])]
        dump(language.metrics(np.arange(4, dtype=np.float32), np.array([0, 1]), h, h))
        bad = pd.DataFrame(dict(flip=[0], correct=[1], decoded=[1], baseline=[1.1]))
        with self.assertRaises(ValueError):
            scoring.losses(bad)

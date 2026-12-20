import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from audit_calibration import audit
from cue.calibration_data import select
from cue.calibration_fit import forecast, offset, schemes
from cue.calibration_results import independently_calibrate, tables
from cue.frequency_checks import unpenalized
from cue.match_fit import training


class CalibrationTests(unittest.TestCase):
    def test_article_split(self):
        pool = [
            dict(
                claim=f"claim {i}",
                evidence=[
                    ["same_title" if i < 2 else "Other", "0", f"evidence number {i}"]
                ],
                label="REFUTES",
                original_id=i,
            )
            for i in range(3)
        ]
        with self.assertRaises(ValueError):
            select(pool, "test", 3, set(), set(), set())
        with self.assertRaises(ValueError):
            select(pool, "valid", 2, {"claim2"}, set(), set())

    def test_shift(self):
        z = np.linspace(-7, 4, 128)
        for y in (np.ones(128), np.zeros(128), np.arange(128) % 3 == 0):
            b = offset(z, y)
            self.assertAlmostEqual((expit(z + b) - y).sum() + b / 4, 0, 9)
            grid = np.tile(z[None, :, None], (3, 1, 2))
            np.testing.assert_allclose(independently_calibrate(grid, y), b, atol=1e-11)
            self.assertTrue((np.diff(expit(z + b)) > 0).all())
        with self.assertRaises(ValueError):
            offset(z, y[:100])
        with self.assertRaises(ValueError):
            unpenalized(z, np.zeros(128))
        self.assertAlmostEqual(unpenalized(z + 2, y) + 2, unpenalized(z, y), 10)

    def test_exposure(self):
        y = np.arange(1024) < 3
        count = 0
        for arm, t, j, ix, w in schemes(y, 42, 60):
            if arm != "natural":
                self.assertAlmostEqual(w @ y[ix] / w.sum(), t / 100, 12)
            if arm == "counts":
                self.assertEqual(y[ix].sum(), 10 * t)
                self.assertEqual(len(ix), 1000)
                self.assertLessEqual(len(set(ix[y[ix]])), 3)
            count += 1
        self.assertEqual(count, 25)

    def test_no_test_labels(self):
        fit = training(Path("replication"), 40, 60)["bert"]
        d = pd.read_csv(
            "calibrated/jobs/bert-40-60.csv.gz", float_precision="round_trip"
        )
        z, p, meta = forecast(
            fit, d[["logit", "tag", "score"]], d.flip.to_numpy()[:128], 40, 60
        )
        with np.load("calibrated/jobs/bert-40-60.npz", allow_pickle=False) as f:
            np.testing.assert_allclose(f["prob"], p, atol=1e-7)
        _, changed, _ = forecast(fit, d, 1 - d.flip.to_numpy()[:128], 40, 60)
        np.testing.assert_array_equal(changed[:, :, :2], p[:, :, :2])
        self.assertFalse(np.allclose(changed[:, :, 2:], p[:, :, 2:]))

    def test_primary(self):
        standalone = audit(Path("calibrated"))
        d = tables()
        primary = (
            d["frequency_effects"]
            .query("arm=='weighted' and stage=='calibrated'")
            .iloc[0]
        )
        self.assertAlmostEqual(primary.gain, standalone["effect"], 12)
        self.assertEqual(primary.p, standalone["p"])
        self.assertEqual(len(d["frequency_runs"]), 3600)

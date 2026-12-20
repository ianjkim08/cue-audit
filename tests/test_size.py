import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cue.analysis import interval
from cue.size_checks import refit
from cue.size_fit import fit_curve
from cue.size_results import summarize, tables, validate


class SizeTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.read_csv(
            Path("curve/40-60-rows.csv.gz"), float_precision="round_trip"
        )
        self.p = pd.read_csv(
            Path("curve/40-60-forecasts.csv.gz"), float_precision="round_trip"
        )

    def test_blind_rebuild(self):
        fit, held = self.d.iloc[:1024], self.d.iloc[1024:].copy()
        held[["flip", "gold", "opposite", "other_original"]] = np.nan
        output = fit_curve(fit, held, 40)
        np.testing.assert_allclose(
            output[["baseline", "augmented"]],
            self.p[["baseline", "augmented"]],
            atol=1e-7,
        )
        for n in (128, 256, 512, 1024):
            pr = refit(fit.iloc[:n], held[["tag", "logit", "score"]], 1.0)
            np.testing.assert_allclose(
                pr, self.p.loc[self.p.n == n, ["baseline", "augmented"]], atol=1e-7
            )

    def test_corrupt(self):
        validate(self.d, self.p, 40)
        for key in ("flip", "tag", "gold"):
            wrong = self.d.copy()
            wrong.loc[1030, key] = 9
            with self.assertRaises(ValueError):
                validate(wrong, self.p, 40)
        for key in ("baseline", "n"):
            wrong = self.p.copy()
            wrong.loc[7, key] = -1
            with self.assertRaises(ValueError):
                validate(self.d, wrong, 40)

    def test_block_estimate(self):
        data = tables()
        raw = data["size_runs"]
        self.assertEqual(len(raw), 144)
        x = raw[raw.n == 1024].groupby("seed").gain.mean()
        last = data["size_summary"].iloc[-1]
        np.testing.assert_allclose(interval(x), [last.gain, last.low, last.high])
        with self.assertRaises(ValueError):
            summarize(raw[raw.seed != 44])
        with self.assertRaises(ValueError):
            summarize(raw.iloc[1:])

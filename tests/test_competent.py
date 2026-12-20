import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cue import competence as c
from cue import strong as s
from cue import strong_results as r


class CompetenceTests(unittest.TestCase):
    def test_gate_checks_both_classes(self):
        y = np.r_[np.ones(95), np.zeros(5)]
        logits = np.tile([0.0, 1.0, 2.0], (100, 1))
        self.assertFalse(c.gate(y, logits)["passed"])
        logits[95:, 0] = 1.5
        g = c.gate(y, logits)
        self.assertTrue(g["passed"])
        self.assertEqual(g["native"], 0)
        self.assertTrue(0 < c.wilson(50, 100)[0] < 0.5 < c.wilson(50, 100)[1] < 1)
        with self.assertRaises(ValueError):
            c.wilson(5, 4)
        with self.assertRaises(ValueError):
            c.gate(y[:95], logits[:95])

    def test_budget_and_nested_assignments(self):
        y = np.arange(160) % 2
        low, high = [s.assignments(y, v, 42) == y for v in (60, 80)]
        self.assertTrue(np.all(low <= high))
        paired = s.assignments(y, "paired", 42)
        self.assertEqual(paired.shape, low.shape)
        np.testing.assert_array_equal(paired.sum(0), np.full(160, 6))
        with self.assertRaises(ValueError):
            s.assignments(y, 42, 42)

    def test_fresh_forecast_replay(self):
        path = next(Path("competent").glob("heads-*/40-90.csv.gz"))
        d = pd.read_csv(path)
        r.validate(d, 40)
        held = d[d.role != "fit"]
        fit = d[d.role == "fit"]
        with threadpool_limits(1):
            recomputed = s.predictions(
                fit,
                held[["tag", "logit", "score", "random", "shuffle", "original"]],
                40,
            )
        for k in r.PROBS:
            np.testing.assert_allclose(recomputed[k], held[k], atol=1e-6)
        for col in ["gold", "opposite", "tag", "flip", "original"]:
            bad = d.copy()
            bad.loc[0, col] = np.nan
            with self.assertRaises(ValueError):
                r.validate(bad, 40)

    def test_one_state_per_row(self):
        n = sum(c.SIZES)
        x = np.broadcast_to(np.arange(2)[:, None, None], (2, n, 64))
        data = (x, x[:, :, 0], np.zeros(n))

        class Reader:
            def decision_function(self, h):
                return h[:, 0]

        def apply(h, z):
            return h, z

        d = s.present(data, apply, (Reader(), Reader(), np.zeros(64)), 40, "snli")
        self.assertEqual(len(d), 128)
        np.testing.assert_array_equal(d.logit, (d.tag + 1) // 2)
        self.assertFalse({"gold", "opposite", "flip"}.intersection(d))
        s.reveal(data, apply, d, s.BORDERS[3])
        np.testing.assert_array_equal(d.opposite, 1 - d.logit)

    def test_sign_and_missing_blocks(self):
        self.assertEqual(r.reference(np.ones(12)), 2 / 4096)
        self.assertEqual(r.reference(np.zeros(12)), 1)
        with self.assertRaises(ValueError):
            r.reference(np.ones(11))
        data = pd.read_csv(
            next(Path("runs").glob("run-*/derived/strong_runs.csv")),
            dtype={"rate": str},
        )
        self.assertEqual(len(data), 252)
        data = data[(data.corpus == "mnli") & data.rate.isin(["60", "70", "80"])]
        primary = data.groupby("seed").gain.mean()
        self.assertEqual(len(primary), 12)
        recorded = pd.read_csv(
            next(Path("runs").glob("run-*/derived/strong_summary.csv"))
        )
        self.assertAlmostEqual(
            recorded.query("corpus=='mnli' and setting=='60–80'").gain.item(),
            primary.mean(),
            places=12,
        )
        with self.assertRaises(ValueError):
            r.summarize(data.iloc[1:])

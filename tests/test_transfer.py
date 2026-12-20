"""Offline checks on transfer inputs, information boundaries and estimands."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cue import language_results as lr
from cue import transfer as t


class TransferTests(unittest.TestCase):
    def test_disjoint_roles(self):
        s = {f"p{i}": {"text": i % 2} for i in range(12000)}
        m = {f"m{i}": {"more": i % 2} for i in range(2000)}
        m["p10"] = {"duplicate": 0}
        blocks, audit = t.select(s, m)
        self.assertEqual(audit["shared"], 1)
        used = set()
        for groups in blocks.values():
            self.assertEqual(tuple(map(len, groups)), t.SIZES)
            for rows in groups:
                for p, _, _ in rows:
                    self.assertNotIn(p, used)
                    used.add(p)
        self.assertNotIn("p10", used)
        self.assertEqual(len(used), 9600)
        self.assertEqual(t.normalize(" A  teSt "), "a test")
        with self.assertRaises(ValueError):
            t.select(s, {})

    def test_counterfactual_and_gold_blinding(self):
        folder = next(Path("transfer").glob("mini-*"))
        d = pd.read_csv(folder / "24-60.csv.gz")
        lr.validate(d, 24)
        fit = d[d.role == "fit"]
        held = d[d.role != "fit"].copy()
        x, w = t.design(fit.logit.values, fit.tag.values, fit.score.values)
        with (
            patch.object(t, "chain_fit", return_value=(x, w, fit.flip.values)),
            threadpool_limits(1),
        ):
            first = t.forecast(fit, held, 24)
            hidden = held[["tag", "logit", "score", "random", "shuffled"]]
            second = t.forecast(fit, hidden, 24)
            for k in first:
                np.testing.assert_array_equal(first[k], second[k])
            for k in ("baseline", "augmented", "shuffled_pred", "random_pred"):
                np.testing.assert_allclose(first[k], held[k], atol=2e-6)
            tree = lr.tree_forecast(fit, hidden, 24)
            self.assertEqual(tree.shape, (640, 2))
            self.assertTrue(np.isfinite(tree).all())
        for col in ("tag", "gold", "flip", "logit", "role"):
            changed = d.copy()
            changed.loc[0, col] = "bad" if col == "role" else np.nan
            with self.assertRaises(ValueError):
                lr.validate(changed, 24)

    def test_symmetry_and_constants(self):
        self.assertEqual(lr.sign_reference(np.ones(6)), 2 / 64)
        self.assertEqual(lr.sign_reference(np.zeros(6)), 1)
        with self.assertRaises(ValueError):
            lr.sign_reference([1] * 5)
        d = pd.DataFrame(
            {
                "flip": [1, 1],
                "tag": [-1, 1],
                "gold": [1, 1],
                "logit": [-1, 1],
                "opposite": [1, -1],
                "score": [1, 1],
            }
        )
        np.testing.assert_array_equal(lr.tree_forecast(d, d, 20), np.ones((2, 2)))
        for k in (
            "baseline",
            "augmented",
            "tree_base",
            "tree_probe",
            "chain_base",
            "chain_probe",
            "shuffled_pred",
            "random_pred",
        ):
            d[k] = 1.0
        r = lr.measures(d, 1)
        self.assertEqual(
            (r["gain"], r["balanced"], r["aligned"], r["decode"]), (0, 0.5, 1, 1)
        )
        self.assertTrue(np.isnan(r["baseline_auc"]))
        d.loc[0, "baseline"] = 2
        with self.assertRaises(ValueError):
            lr.measures(d, 1)

    def test_registered_contrast(self):
        derived = next(Path("runs").glob("run-*/derived"))
        data = pd.read_csv(derived / "language_sweep.csv")
        self.assertEqual(len(data), 132)
        primary = data.query(
            "encoder=='mini' and corpus=='snli' and rate in [60,70,80]"
        )
        self.assertEqual(len(primary), 18)
        by_seed = primary.groupby("seed").gain.mean()
        summary = pd.read_csv(derived / "language_summary.csv")
        mean = summary.query(
            "encoder=='mini' and corpus=='snli' and setting=='60–80'"
        ).gain.item()
        self.assertAlmostEqual(mean, by_seed.mean(), places=12)
        self.assertEqual(len(by_seed), 6)

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from audit_matching import audit
from cue.match_data import sample
from cue.match_report import weighted
from cue.match_results import check_rows, tables
from cue.match_weight import weights
from cue.matching import restore, selections


class MatchTest(unittest.TestCase):
    def test_exact_shared_events(self):
        for n in [3, 20, 100]:
            a, b = np.zeros((2, 1024), int)
            a[:170] = 1
            b[160 : 160 + n] = 1
            for rep in range(10):
                arms = {(m, arm): ix for m, arm, ix in selections(a, b, 41, 60, rep)}
                ix = arms["bert", "matched"]
                self.assertEqual(len(set(ix)), 768)
                np.testing.assert_array_equal(ix, arms["roberta", "matched"])
                self.assertEqual(a[ix].sum(), b[ix].sum())
                self.assertEqual(a[ix].sum(), round(0.75 * n))
        with self.assertRaises(ValueError):
            list(selections(a, b[:-1], 40, 60, 0))
        with self.assertRaises(ValueError):
            list(selections(a, b * 0, 40, 60, 0))

    def test_restoration(self):
        p = np.linspace(0, 1, 101)
        adjusted = restore(p, 0.08, 0.03)
        self.assertTrue(np.all(np.diff(adjusted) > 0))
        np.testing.assert_allclose(restore(adjusted, 0.03, 0.08), p)
        self.assertAlmostEqual(restore(0.03, 0.08, 0.03), 0.08)
        y = np.arange(200) < 15
        w = weights(y, 0.05)
        self.assertAlmostEqual(np.average(y, weights=w), 0.05)
        with self.assertRaises(ValueError):
            restore(p, 0, 0.2)

    def test_freshness(self):
        records = [
            dict(premise="Old!", hypothesis="a", label=0),
            dict(premise="b", hypothesis="C", label=0),
            dict(premise="c!", hypothesis="d", label=2),
        ]
        with self.assertRaises(ValueError):
            sample(records, {"old"}, 2)
        rows, _ = sample(records, {"old"}, 1)
        self.assertNotEqual(rows[0][0], "Old!")

    def test_standalone(self):
        d = tables()
        primary = d["match_contrasts"].iloc[0]
        other = audit(Path("."))
        self.assertEqual(other["matches"], 360)
        self.assertAlmostEqual(other["gap"], primary.gain, 12)
        self.assertAlmostEqual(other["p"], primary.p, 12)
        self.assertEqual(len(weighted(Path("matched"))), 3)
        df = pd.read_csv("matched/jobs/40-60-test.csv.gz")
        with self.assertRaises(ValueError):
            check_rows(df.assign(flip=1 - df.flip), 40, df.gold.values[:128])

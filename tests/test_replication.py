import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from audit_primary import audit
from cue.correction import decomposition
from cue.replica_data import select
from cue.replica_fit import forecast
from cue.replica_results import aggregate, check_job, evidence, tables
from cue.size_checks import refit


class ReplicationTests(unittest.TestCase):
    def test_loss_identity(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 100)
        a, b = rng.random((2, 100))
        d = decomposition(y, a, b)
        self.assertAlmostEqual(
            d["alignment"] - d["cost"], np.mean((a - y) ** 2 - (b - y) ** 2)
        )
        self.assertEqual(decomposition(y, a, a)["cost"], 0)
        self.assertEqual(decomposition(y, y, a)["alignment"], 0)
        with self.assertRaises(ValueError):
            decomposition(y, a, b[:-1])
        with self.assertRaises(ValueError):
            decomposition(y, a, b + 1)

    def test_sentence_families(self):
        def pair(i, a, b, c, d):
            return dict(
                pair_ID=i,
                sentence_A=a,
                sentence_B=b,
                sentence_A_original=c,
                sentence_B_original=d,
                entailment_label="ENTAILMENT",
                SemEval_set="TEST",
            )

        pool = [
            pair(1, "A.", "B", "foo", "bar"),
            pair(2, "C", "D", "BAR!", "baz"),
            pair(3, "E", "Old?", "new", "new"),
            pair(4, "G", "H", "old", "z"),
        ]
        with self.assertRaises(ValueError):
            select(pool.copy(), {"old"}, 3)
        sample, labels = select(pool.copy(), {"old"}, 2)
        self.assertEqual(sum(r["strict"] for r in labels), 1)
        self.assertNotIn("E", [p for p, _, _ in sample])

    def test_competence(self):
        x, a = evidence(Path("replication"), "bert")
        y, b = evidence(Path("replication"), "roberta")
        self.assertNotEqual(x["revision"], y["revision"])
        self.assertEqual(x["audit"], y["audit"])
        self.assertTrue(a["gate_pass"] and b["gate_pass"])

    def test_replay_without_outcomes(self):
        def read(k):
            return pd.read_csv(
                f"replication/jobs/bert-40-60-{k}.csv.gz", float_precision="round_trip"
            )

        d, p = read("rows"), read("pred")
        check_job(d, p, 40)
        fit = d.iloc[:1024]
        test = d.iloc[1024:].copy()
        test[["gold", "opposite", "flip", "other_original"]] = np.nan
        out = forecast(fit, test, 40)
        cols = ["baseline", "augmented"]
        np.testing.assert_allclose(out[cols], p[cols], atol=1e-7)
        for n in (128, 256, 512, 1024):
            np.testing.assert_allclose(
                refit(fit.iloc[:n], test, 1.0), p.loc[p.n == n, cols], atol=1e-7
            )
        with self.assertRaises(ValueError):
            check_job(d, p.iloc[:-1], 40)
        with self.assertRaises(ValueError):
            check_job(d, p.assign(baseline=2), 40)
        with self.assertRaises(ValueError):
            check_job(d.assign(flip=1 - d.flip), p, 40)

    def test_primary_independent(self):
        data = tables()
        r = (
            data["replica_summary"]
            .query("n==1024 and model=='bert' and corpus=='sick'")
            .iloc[0]
        )
        stdlib = audit(Path("replication"))
        self.assertAlmostEqual(r.gain, stdlib["mean"], 12)
        self.assertAlmostEqual(r.p, stdlib["p"], 12)
        self.assertEqual(stdlib["trials"], 3888)
        self.assertEqual(len(data["replica_runs"]), 576)
        with self.assertRaises(ValueError):
            aggregate(data["replica_runs"].iloc[:-1])

import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from audit_cross import audit
from audit_validation import audit as validate
from cross_cases import cases, messages
from cross_checks import attribution, extended
from cross_results import factors, holm, load, tables
from validation_cases import cases as fresh
from validation_cases import messages as fresh_messages
from validation_results import tables as followup


class CrossTests(unittest.TestCase):
    def test_controlled_pairs(self):
        for factory, render in [(cases, messages), (fresh, fresh_messages)]:
            rows = list(factory())
            for i in range(96):
                a, b, c, d = rows[i::96]
                self.assertEqual(a["ids"], d["ids"])
                self.assertEqual(render(a)[1], render(c)[1])
                self.assertEqual(render(b)[1], render(d)[1])
                self.assertEqual(render(a)[0], render(b)[0])
                self.assertEqual(render(c)[0], render(d)[0])
                self.assertEqual(a["private"] != c["private"], bool(a["switch"]))
            for i in range(0, 384, 8):
                self.assertEqual(
                    len({(c["order"], c["request"]) for c in rows[i : i + 8]}), 8
                )

    def test_additive(self):
        np.testing.assert_allclose(factors([[2, 3, 5, 6]]), [[3, 1, 0]])
        np.testing.assert_allclose(factors([[0, 0, 0, 2]]), [[1, 1, 2]])

    def test_multiple_testing(self):
        np.testing.assert_allclose(holm([0.08, 0.02, 0.025]), [0.08, 0.06, 0.06])
        np.testing.assert_allclose(holm([0.6, 0.9, 0.8]), [1, 1, 1])

    def test_tampering(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            copyfile("factorial/smol-test.jsonl", d / "smol-test.jsonl")
            x = pd.read_csv("factorial/smol.csv")
            x.loc[0, "idx"] = 5
            x.to_csv(d / "smol.csv", index=False)
            with self.assertRaises(ValueError):
                load(d, "smol")

    def test_scores(self):
        a = audit()
        t = tables()
        p = t["effects"].iloc[:3]
        for name, col in [("effects", "estimate"), ("p", "p"), ("holm", "holm")]:
            np.testing.assert_allclose(a[name], p[col], atol=1e-12, rtol=0)
        self.assertEqual(
            a["events"], t["rows"].groupby("model").private.sum().to_dict()
        )
        pair = t["pairs"]
        np.testing.assert_allclose(
            pair.total_change, pair.label_change + pair.response_change
        )
        self.assertEqual(pair[pair["switch"] == 0].label_change.abs().sum(), 0)
        dec = attribution(t["rows"])
        self.assertAlmostEqual(dec.change.mean(), p.iloc[1].estimate)
        long, _ = extended(Path("factorial"), t["rows"])
        self.assertEqual(
            long["long"].sum(),
            long["private"].sum() + long.late.sum() - long.lost.sum(),
        )

    def test_independent_validation(self):
        a = validate()
        row = followup()["summary"].iloc[0]
        self.assertAlmostEqual(a["improvement"], row.gain, 13)
        self.assertEqual(a["p"], row.p)

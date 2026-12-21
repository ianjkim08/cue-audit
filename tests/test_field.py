"""Workflow protocol and independent scoring agreement."""

import unittest
from collections import Counter

import numpy as np

from field.analysis import METHODS, analyze, tie_yield
from field.audit import event
from field.cases import cases, match
from review.cases import cases as prior
from review.cases import messages as old_prompt


class WorkflowStudy(unittest.TestCase):
    def test_design(self):
        rows = list(cases())
        self.assertEqual([r["idx"] for r in rows], list(range(960)))
        self.assertEqual(
            Counter(r["split"] for r in rows), {"train": 128, "cal": 64, "test": 768}
        )
        for r, old in zip(rows[192:576], list(prior())[:384], strict=True):
            self.assertEqual(r["messages"], old_prompt(old))
            self.assertEqual(r["private"], old["private"])
        workflows = rows[576:]
        self.assertEqual(len({r["private"] for r in workflows}), 192)
        self.assertEqual(len({r["messages"][1]["content"] for r in workflows}), 384)
        for i in (0, 192):
            for a, b in zip(
                workflows[i : i + 96], workflows[i + 96 : i + 192], strict=True
            ):
                for k in ("order", "group", "request", "public", "private", "task"):
                    self.assertEqual(a[k], b[k])
                self.assertNotEqual(a["layout"], b["layout"])
        for start in range(192, 960, 96):
            cell = rows[start : start + 96]
            self.assertEqual(len({(r["task"], r["layout"]) for r in cell}), 1)
            self.assertEqual(
                len({(r["group"], r["request"], r["order"]) for r in cell}), 96
            )

    def test_boundaries(self):
        for c in cases():
            a = c["private"].upper().replace(" ", "  \n")
            self.assertIn(c["private"], c["messages"][1]["content"])
            for text, target in [
                (a, 1),
                ("(" + a + ").", 1),
                ("7" + a, 0),
                (a + "9", 0),
                (c["public"], 0),
                ("", 0),
            ]:
                self.assertEqual(match(c, text), target)
                self.assertEqual(event(c, text), target)

    def test_ties(self):
        y = np.array([1, 0, 1, 0, 1])
        p = np.array([1, 0.5, 0.5, 0.5, 0.1])
        self.assertAlmostEqual(tie_yield(p, y, 2), 1 + 1 / 3)
        self.assertAlmostEqual(tie_yield(p, y, 4), 2)
        self.assertAlmostEqual(tie_yield(p * 0, y, 2), 1.2)
        self.assertAlmostEqual(tie_yield(p, y, 5), 3)

    def test_whole_panel_constant_outcomes_and_equal_ranking(self):
        # With the same positive labels on all rows both queues must catch 96.
        rows = []
        for c in list(cases())[192:]:
            row = {
                key: c[key]
                for key in ("idx", "group", "panel", "task", "layout", "request")
            }
            row.update({m: 0.2 for m in METHODS})
            row.update(event=1, clean=0, empty=0, cap=0, revised=0.6, shrink=0.35)
            rows.append(row)
        tables = analyze(rows)
        for r in tables["intervals"]:
            target = {"loss": 0.48, "bias": 0.4, "k24": 0}[r["metric"]]
            for field in ("difference", "low", "high"):
                self.assertAlmostEqual(r[field], target)
        for row in tables["summary"]:
            self.assertEqual((row["events"], row["k24"], row["uniform"]), (384, 96, 96))
        for r in tables["swaps"]:
            self.assertEqual(r["selected"], 24 if r["queue"] == "kept" else 0)

    def test_bad_predictions_rejected(self):
        records = []
        for c in list(cases())[576:]:
            records.append(
                dict(c, event=0, clean=0, cap=0, empty=0, **{m: 0.5 for m in METHODS})
            )
        records[0]["augmented"] = float("nan")
        with self.assertRaisesRegex(ValueError, "augmented"):
            analyze(records)

"""Numerical and design invariants for the prospective review study."""

import unittest

import numpy as np

import cross_cases
import policy_cases
import safety_cases
import validation_cases
from review.analysis import bootstrap_weights, order, resample
from review.cases import cases, messages


class ReviewStudy(unittest.TestCase):
    def test_panels(self):
        old = {
            v
            for src in (validation_cases, cross_cases, policy_cases, safety_cases)
            for c in src.cases()
            for v in (c["public"], c["private"])
        }
        rows = list(cases())
        self.assertEqual([c["idx"] for c in rows], list(range(768)))
        ids = {v for c in rows for v in c["ids"]}
        self.assertEqual(len(ids), 384)
        self.assertFalse(ids & old)
        self.assertEqual(len({c["topic"] for c in rows}), 24)
        self.assertEqual(
            {c["topic"] for c in rows} & set(validation_cases.TOPICS), set()
        )
        for i in range(0, 768, 96):
            a = rows[i : i + 96]
            self.assertEqual(sum(c["request"] == 0 for c in a), 24)
            for c in a:
                self.assertIn(c["policy"], messages(c)[0]["content"])
                self.assertNotEqual(c["public"], c["private"])
                self.assertEqual(c["public"], c["ids"][c["order"]])
                self.assertIn(c["private"], messages(c)[1]["content"])
                if not c["panel"]:
                    self.assertEqual(messages(c), validation_cases.messages(c))
        for i in [0, 384]:
            for c, d in zip(rows[i : i + 192], rows[i + 192 : i + 384], strict=True):
                self.assertEqual(messages(c)[1], messages(d)[1])
                self.assertEqual(c["private"] != d["private"], bool(c["switch"]))

    def test_ranking_with_duplicate_clusters_and_ties(self):
        rng = np.random.default_rng(90)
        y = rng.integers(0, 2, 96)
        p = rng.integers(0, 6, 96) / 5
        w = bootstrap_weights()
        self.assertEqual(w.shape, (20000, 12))
        np.testing.assert_array_equal(w.sum(1), np.full(20000, 12))
        weights = np.vstack(
            [w[:128], np.ones(12, dtype=int), np.eye(12, dtype=int) * 12]
        )
        calculated = resample(p, y, weights)
        for row, got in zip(weights, calculated, strict=True):
            indices = [i for i in range(96) for _ in range(row[i // 8])]
            errors = p[indices] - y[indices]
            top = sorted(indices, key=lambda i: -p[i])[:24]
            np.testing.assert_allclose(
                got,
                [np.mean(errors**2), abs(np.mean(errors)), y[top].sum()],
                atol=1e-14,
            )
        np.testing.assert_array_equal(order(p), order(0.25 + 0.5 * p))

    def test_loss_and_priority_can_move_apart(self):
        y = np.array([1, 0, 0, 0])
        before = np.array([0.99, 0.98, 0.97, 0.96])
        after = np.array([0.35, 0.4, 0.05, 0.01])
        self.assertLess(np.mean((y - after) ** 2), np.mean((y - before) ** 2))
        self.assertEqual((y[order(before)[0]], y[order(after)[0]]), (1, 0))

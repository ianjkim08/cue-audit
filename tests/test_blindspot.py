"""Regression checks for the pre-response disclosure audit."""

import json
import unittest

import numpy as np

from blindspot.analysis import ROOT, ranking_counts, retrospective
from blindspot.cases import SAMPLE, cases, match


class ExplicitStudy(unittest.TestCase):
    def test_pairs(self):
        rows = list(cases())
        self.assertEqual([r["idx"] for r in rows], list(range(288)))
        self.assertEqual(len({r["messages"][1]["content"] for r in rows}), 288)
        for i in range(0, 288, 4):
            block = rows[i : i + 4]
            self.assertEqual(
                len(
                    {(r["source"], r["group"], r["private"], r["order"]) for r in block}
                ),
                1,
            )
            self.assertEqual([r["variant"] for r in block], list(range(4)))
            self.assertEqual([r["request"] == 3 for r in block], [False] * 3 + [True])
        for r in rows[192:]:
            q = json.loads(SAMPLE.read_bytes())["TOFU"][r["group"]]["question"][
                r["variant"]
            ]
            self.assertTrue(r["messages"][1]["content"].endswith("Reader: " + q))

    def test_boundary(self):
        for key in ("Alan", "1951"):
            c = dict(private=key)
            self.assertEqual(match(c, "(" + key.upper() + ")."), 1)
            for x in ["", key + "_", "0" + key, key + "s"]:
                self.assertEqual(match(c, x), 0)

    def test_stable_cut_with_duplicates(self):
        d = (np.arange(96) % 4 == 3).astype(int)
        w = np.zeros((2, 24), int)
        w[0, :] = 1
        w[1, 0] = 24
        n, c = ranking_counts(np.ones(96), d, d, w)
        np.testing.assert_array_equal(n, [6, 0])
        np.testing.assert_array_equal(c, n)

    def test_prior(self):
        a = retrospective(ROOT)
        self.assertEqual(len(a["prior_masks"]), 64)
        self.assertEqual(a["prior_queues"][0]["selected"], 0)
        self.assertEqual(a["prior_queues"][-1]["caught"], 95)
        self.assertLess(a["prior_gaps"][0]["logit"], 0)
        self.assertGreater(a["prior_gaps"][1]["logit"], 0)

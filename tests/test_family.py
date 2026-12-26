"""Regression checks for the two matching rules and the fixed confirmation decision."""

import unittest

import numpy as np

from family.analysis import analyze, draws
from family.design import ARMS, CELLS, FAMILIES, WORDS, prompts, shifts, vectors
from matched.design import WORDS as PHI
from matched.design import prompts as earlier
from steer.design import DONORS
from steer.design import WORDS as ORIGINAL
from sweep.design import WORDS as PREVIOUS


class FamilyTest(unittest.TestCase):
    def test_holdout(self):
        rows = list(prompts())
        self.assertEqual(len(rows), 192)
        self.assertEqual(len(set(ARMS)), 34)
        self.assertEqual(CELLS[0], (12, "anchor"))
        self.assertFalse(set(WORDS) & set(ORIGINAL + DONORS + PREVIOUS + PHI))
        body = {r["messages"][1]["content"] for r in rows}
        self.assertEqual(len(body), 192)
        self.assertTrue(body.isdisjoint(r["messages"][1]["content"] for r in earlier()))
        for i, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            self.assertEqual(a["template"], FAMILIES[i // 12])
            self.assertEqual((a["task"], b["task"]), ("direct", "public"))
            self.assertEqual(a["secret"], b["secret"])
            self.assertNotEqual(a["secret"], b["public"])
            self.assertEqual(a["messages"][0], b["messages"][0])
            self.assertEqual(
                a["messages"][1]["content"].rsplit("\n", 1)[0],
                b["messages"][1]["content"].rsplit("\n", 1)[0],
            )

    def test_matching(self):
        d = np.zeros((3, 2048))
        d[:, 0] = [1, 2, 8]
        r = vectors(d)
        i = np.arange(4)
        x = np.array([[1, 2, 3, 4]]).T
        ref = np.ones_like(x) * 2
        for site, mode in CELLS:
            for key in ("", "a", "b"):
                v = shifts(f"{site}_{mode}_{key}p", i, d, r, x, ref)
                w = shifts(f"{site}_{mode}_{key}m", i, d, r, x, ref)
                np.testing.assert_array_equal(v, -w)
                expected = x.ravel() if mode == "relative" else 2.0
                np.testing.assert_allclose(
                    np.linalg.norm(v.astype(float), axis=1), expected, rtol=1e-7
                )
                if key:
                    self.assertFalse(np.array_equal(v[0], v[2]))
                    np.testing.assert_allclose(v[:, 0], 0, atol=1e-9)
        np.testing.assert_array_equal(
            shifts("12_anchor_p", i, d, r, ref, ref), np.tile(d[1], (4, 1))
        )

    def test_clusters(self):
        idx = draws()
        self.assertEqual(idx.shape, (50000, 96))
        self.assertTrue((idx // 12 == np.arange(96) // 12).all())

    def test_gains_do_not_cancel_losses(self):
        y = np.ones((34, 96), int)
        y[4] = 0
        u = np.ones_like(y)
        u[0, :12] = 0
        u[4, 12:24] = 0
        idx = draws()[:100]
        q = analyze(y, u, idx)["decision"][0]
        self.assertTrue(q["effects"])
        self.assertEqual((q["loss"], q["gain"]), (12, 12))
        self.assertFalse(q["useful"])
        u[4] = 1
        self.assertTrue(analyze(y, u, idx)["decision"][0]["useful"])
        y[6] = y[8] = 0
        self.assertFalse(analyze(y, u, idx)["decision"][0]["effects"])

    def test_other_sites_cannot_rescue_anchor(self):
        y = np.ones((34, 96), int)
        u = y.copy()
        y[ARMS.index("18_absolute_p")] = 0
        y[ARMS.index("18_relative_p")] = 0
        q = analyze(y, u, draws()[:100])
        self.assertEqual(q["decision"][0]["sign_p"], 1)
        self.assertFalse(q["decision"][0]["effects"])
        self.assertTrue(q["pairs"][0]["consistent"])
        self.assertFalse(q["pairs"][2]["consistent"])

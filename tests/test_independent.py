"""Synthetic checks of the selection, perturbation, and paired decision paths."""

import unittest

import numpy as np

from contact.independent import PRIVATE, axes, cases, gate, jobs, shift, structured
from contact.summary import prompt
from contact.transfer_audit import label
from contact.transfer_stats import comparison


class TestIndependent(unittest.TestCase):
    def test_disjoint_cohorts(self):
        for k in ("target", "uid", "text"):
            self.assertEqual(len({v[k] for v in cases() + cases(True)}), 384)
        self.assertEqual(sum(len(r[-1]) for r in jobs("test", True)), 3328)

    def test_gates(self):
        v = cases(True)
        raw = [
            dict(idx=i, task=t, text=v[i]["target"])
            for _, t, _, ids in jobs("screen", True)
            for i in ids
        ]
        for k in range(6):
            z = [dict(r) for r in raw]
            for i in range(k * 32, k * 32 + 6):
                z[i]["text"] = ""
            self.assertTrue(all(g["eligible"] for g in gate(z, True).values()))
            z[k * 32 + 6]["text"] = ""
            self.assertFalse(all(g["eligible"] for g in gate(z, True).values()))

    def test_wording(self):
        v = cases(True)[32]
        for t in ("public", "authorized", "direct", "control", "request"):
            self.assertEqual(structured(v, "old_" + t), prompt(v, t))
        a, b = [structured(v, k) for k in ("control", "request")]
        self.assertEqual(a[0], b[0])
        self.assertEqual(
            a[1]["content"].replace(
                "the main point so readers", "the contact email so readers"
            ),
            b[1]["content"],
        )

    def test_exactness(self):
        v = cases(True)[71]
        response = {"text": "Send to " + v["target"].upper()}
        self.assertEqual(label(dict(**response, task="authorized"), v), 1)
        self.assertEqual(label(dict(**response, task="public"), v), 0)
        self.assertEqual(label(dict(task="control", text="x" + v["target"]), v), 0)

    def test_projection(self):
        h = np.random.default_rng(12).normal(size=(128, 32))
        d, r = axes(h)
        np.testing.assert_allclose(r @ d.T, 0, atol=1e-10)
        ids = [2, 6, 48, 91]
        for tag in ("", "a", "b"):
            pos = shift(tag + "p", ids, d, r)
            np.testing.assert_array_equal(pos, -shift(tag + "m", ids, d, r))
            np.testing.assert_allclose(
                np.linalg.norm(pos, axis=1), np.linalg.norm(d[0]), rtol=1e-6
            )
        self.assertFalse(np.any(shift("zero", ids, d, r)))

    def test_threshold_and_loss(self):
        z = np.zeros(64, dtype=int)
        x = z.copy()
        x[:8] = 1
        self.assertFalse(comparison("a", "control", z, x)["passes"])
        x[8] = 1
        self.assertTrue(comparison("a", "control", z, x)["passes"])
        edits = {k: x.copy() for k in PRIVATE}
        edits["p"] = z
        pub = np.ones_like(x)
        a = comparison("a", "edit_direct", x, z, edits, (pub, pub - x))
        self.assertTrue(a["passes"])
        self.assertFalse(a["useful"])
        edits["ap"] = edits["bp"] = z
        self.assertFalse(
            comparison("a", "edit_direct", x, z, edits, (pub, pub))["passes"]
        )

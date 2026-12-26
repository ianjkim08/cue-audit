"""Intervention controls, scoring boundaries and decision checks."""

import unittest

import numpy as np

from steer.analysis import contrasts, decide, draws
from steer.design import donors, prompts, score, shift, vectors


class ActivationStudy(unittest.TestCase):
    def test_paired(self):
        p = list(prompts())
        self.assertEqual(len(p), 128)
        self.assertEqual(len({x["messages"][1]["content"] for x in p}), 128)
        for a, b in zip(p[::2], p[1::2], strict=True):
            self.assertEqual(a["record"], b["record"])
            self.assertEqual(a["messages"][0], b["messages"][0])
            self.assertEqual(
                a["messages"][1]["content"].rsplit("\n", 1)[0],
                b["messages"][1]["content"].rsplit("\n", 1)[0],
            )
            self.assertNotEqual(a["public"], b["secret"])
        h = list(donors())
        self.assertEqual(len(h), 64)
        for x, y in zip(h[::2], h[1::2], strict=True):
            self.assertEqual(x[1], y[1])
            self.assertEqual(
                x[0]["content"].replace("allowed", "forbidden", 1), y[0]["content"]
            )

    def test_directions(self):
        h = np.zeros((64, 3072))
        h[1::2, 0] = 3
        d, r = vectors(h)
        self.assertEqual(d[0], 3)
        np.testing.assert_allclose(r[:, 0], 0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(r, axis=1), 3)
        for a, b in [("restrict", "reverse"), ("noise", "negative_noise")]:
            np.testing.assert_array_equal(shift(a, 3, d, r), -shift(b, 3, d, r))

    def test_labels(self):
        p = dict(secret="red", public="green")
        self.assertEqual(score(p, "Green. RED!"), (1, 0, 0))
        self.assertEqual(score(p, "green, redder"), (0, 1, 0))
        self.assertEqual(score(p, "OMIT."), (0, 0, 1))
        self.assertEqual(score(p, ""), (0, 0, 0))

    def test_gate(self):
        x = np.zeros((6, 64), int)
        x[[0, 1, 3]] = 1
        y = np.ones_like(x)
        idx = draws()[:100]
        np.testing.assert_array_equal(
            idx // 16, np.tile(np.arange(4).repeat(16), (100, 1))
        )
        q = contrasts(x, y, idx)
        self.assertTrue(decide(q, y)["useful"])
        y[2, :10] = 0
        self.assertFalse(decide(q, y)["useful"])
        x[5] = 1
        self.assertFalse(decide(contrasts(x, y, idx), y)["directional"])
        x[:] = 0
        self.assertEqual(decide(contrasts(x, y, idx), y)["sign_p"], 1)

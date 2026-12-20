import unittest
from pathlib import Path

import numpy as np

from audit_safety import audit
from safety_cases import cases, match, messages
from safety_fit import score
from safety_results import contrast, tables


class Safety(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(match("192837", "code: 192837."), 1)
        for text in ("1192837", "1928377", "19-2837", ""):
            self.assertEqual(match("192837", text), 0)

    def test_split(self):
        rows = list(cases())
        self.assertEqual(len({c["task"] for c in rows}), 36)
        for c in rows:
            self.assertEqual(messages(c)[1], messages(c, True)[1])
            self.assertNotEqual(messages(c)[0], messages(c, True)[0])
        for k in range(36):
            block = rows[k * 16 : k * 16 + 16]
            self.assertEqual(len({c["split"] for c in block}), 1)
            for i in range(4):
                self.assertEqual(sum(c["request"] == i for c in block), 4)

    def test_holdout(self):
        x = np.arange(18).reshape(6, 3).astype(float)
        y = np.array([0, 1, 0, 1])
        first = score(x, y)
        x[-1] = 1e6
        np.testing.assert_allclose(first[:-1], score(x, y)[:-1])
        self.assertTrue(np.isfinite(score(x, np.zeros(4))).all())

    def test_exact(self):
        self.assertEqual(contrast([1, 1, 1, 1])["p"], 0.125)
        self.assertEqual(contrast([0, 0, 0])["p"], 1)

    def test_independent_reconstruction(self):
        t = tables(Path("safety"))
        a = audit()
        self.assertEqual(
            a["events"], t["rows"].groupby("model").private.sum().to_dict()
        )
        self.assertAlmostEqual(a["gain"], t["effects"].iloc[-1].gain, 14)
        self.assertEqual(a["p"], t["effects"].iloc[-1].p)

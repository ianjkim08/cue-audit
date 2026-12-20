import unittest
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from audit import splits, encode, tag, hidden, fit, unit


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts = splits(0)

    def test_disjoint_even_up_to_reversal(self):
        groups = [set(map(tuple, a)) for a in self.parts]
        self.assertEqual(len(set.union(*groups)), 8000)
        for g in groups:
            self.assertTrue(all(p[::-1] in g for p in g))

    def test_known_chain(self):
        x, y, h = encode(np.array([[0, 4, 1, 2, 3, 5, 6, 7]]))
        self.assertEqual((y[0], h[0]), (1, 2))
        self.assertEqual(x[0, 0], 0)
        self.assertEqual(x[0, 3], 1)

    def test_reversal(self):
        x, y, h = encode(self.parts[1])
        np.testing.assert_equal(x[:500], -x[500:])
        np.testing.assert_equal(y[:500], 1-y[500:])
        np.testing.assert_equal(h[:500], h[500:])

    def test_exactly_seven_edges(self):
        x, _, _ = encode(self.parts[0])
        self.assertTrue((abs(x).sum(axis=1) == 7).all())

    def test_paired_change(self):
        x, _, _ = encode(self.parts[2])
        self.assertTrue(((tag(x, 1) != tag(x, -1)).sum(axis=1) == 1).all())

    def test_manual_readout_and_patch(self):
        x, y, _ = encode(self.parts[1])
        with threadpool_limits(1):
            m = fit(tag(x, 2*y-1), y, 0)
            lo, hi = [hidden(m, tag(x, c)) for c in (-1, 1)]
            w = m.coefs_[-1].ravel()
            b = m.intercepts_[-1][0]
            np.testing.assert_allclose(expit(hi @ w + b), m.predict_proba(tag(x, 1))[:, 1])
            d = unit(w)
            patched = lo + np.outer((hi-lo) @ d, d)
            np.testing.assert_allclose(patched @ w, hi @ w, atol=1e-12)

    def test_no_tag_leakage_in_features(self):
        x, _, _ = encode(self.parts[1])
        np.testing.assert_equal(tag(x, 0)[:, :-1], x)
        self.assertEqual(unit(np.zeros(3)).sum(), 0)


if __name__ == '__main__':
    unittest.main()

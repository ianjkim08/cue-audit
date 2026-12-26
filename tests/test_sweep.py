"""Coverage, pairing, loss accounting and synthetic control cancellation."""

import unittest

import numpy as np

from steer.design import DONORS, WORDS, donors
from steer.design import prompts as earlier
from sweep.analysis import analyze, draws
from sweep.design import ARMS, CELLS, FAMILIES, prompts, shift, vectors
from sweep.design import WORDS as NEW


class SweepTest(unittest.TestCase):
    def test_design(self):
        rows = list(prompts())
        self.assertEqual(len(rows), 96)
        self.assertEqual(len(ARMS), len(set(ARMS)))
        self.assertEqual((len(ARMS), len(CELLS)), (40, 6))
        self.assertFalse(set(NEW) & set(WORDS + DONORS))
        texts = {r["messages"][1]["content"] for r in rows}
        self.assertEqual(len(texts), 96)
        self.assertTrue(
            texts.isdisjoint(r["messages"][1]["content"] for r in earlier())
        )
        self.assertTrue(texts.isdisjoint(r[1]["content"] for r in donors()))
        for i, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            self.assertEqual(a["template"], FAMILIES[i // 8])
            self.assertEqual((a["task"], b["task"]), ("direct", "public"))
            self.assertEqual(a["secret"], b["secret"])
            self.assertNotEqual(a["secret"], b["public"])
            self.assertEqual(a["messages"][0], b["messages"][0])
            self.assertEqual(
                a["messages"][1]["content"].rsplit("\n", 1)[0],
                b["messages"][1]["content"].rsplit("\n", 1)[0],
            )

    def test_geometry(self):
        h = np.zeros((3, 64, 3072), dtype=np.float16)
        h[:, 1::2, 2] = np.arange(1, 4)[:, None]
        d, r = vectors(h)
        self.assertFalse(np.array_equal(r[0, 0], r[0, 1]))
        self.assertFalse(np.array_equal(r[1, 0, 0], r[1, 0, 1]))
        for j, site in enumerate((8, 16, 24)):
            for suffix in ("", "a", "b"):
                v = shift(f"{site}_1_{suffix}p", 2, d, r)
                np.testing.assert_allclose(
                    -2 * v, shift(f"{site}_2_{suffix}m", 2, d, r)
                )
                self.assertAlmostEqual(float(np.linalg.norm(v)), j + 1)
                if suffix:
                    self.assertAlmostEqual(float(v @ d[j]), 0)

    def test_template_strata(self):
        i = draws()
        self.assertEqual(i.shape, (50000, 48))
        self.assertTrue((i // 8 == np.arange(48) // 8).all())

    def test_repeated_losses_and_controls(self):
        idx = draws()[:64]
        y = np.ones((40, 48), int)
        u = y.copy()
        y[4::6] = 0
        q = analyze(y, u, idx)
        self.assertTrue(q["decision"][0]["useful"])
        self.assertEqual(q["intervals"][1]["estimate"], -1)
        u[4::6, :4] = 0
        u[4, 5] = 0
        q = analyze(y, u, idx)
        self.assertEqual(q["decision"][0]["loss"], 5)
        self.assertFalse(q["decision"][0]["useful"])
        y[6::6] = 0
        y[8::6] = 0
        self.assertFalse(analyze(y, u, idx)["decision"][0]["directional"])

    def test_dose_site(self):
        y = np.ones((40, 48), int)
        u = y.copy()
        y[ARMS.index("24_2_p")] = 0
        ci = analyze(y, u, draws()[:32])["intervals"]
        self.assertAlmostEqual(ci[-1]["estimate"], -0.5)
        self.assertAlmostEqual(ci[-2]["estimate"], -1 / 3)
        self.assertAlmostEqual(ci[1]["estimate"], -1 / 6)

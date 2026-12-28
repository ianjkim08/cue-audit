import unittest
from unittest.mock import patch

import numpy as np

from contact.independent import shift
from contact.paired import axes, cases, gate, jobs
from contact.paired_power import power
from contact.paired_stats import check_records, intervals, summarize


class PairedTrial(unittest.TestCase):
    def test_power_against_all_removals(self):
        # Seven concordant switch signs first give p below .025.
        self.assertAlmostEqual(power(7, 0.5, 0.5, 0.025), 0.5**7)
        self.assertAlmostEqual(power(256, 0.1, 0.05, 0.025), 0.56359, places=5)

    def test_strata_stay_fixed(self):
        v = np.repeat([1.0, -1.0], [56, 200])[:, None]
        np.testing.assert_equal(intervals(v), np.full((2, 1), -144 / 256))

    def test_projected_norm_and_sign(self):
        d, r = axes(np.random.default_rng(888).normal(size=(128, 12)))
        np.testing.assert_allclose(r @ d.T, 0, atol=1e-12)
        x = shift("bp", [0, 319], d, r)
        np.testing.assert_equal(x, -shift("bm", [0, 319], d, r))
        np.testing.assert_allclose(
            np.linalg.norm(x, axis=1), np.linalg.norm(d[0]), rtol=1e-6
        )

    def test_competence_and_missing_stop(self):
        rows = cases()
        raw = [
            dict(idx=i, task=t, arm=a, ids=[], stop=128012, text=rows[i]["target"])
            for _, t, a, ids in jobs("screen")
            for i in ids
        ]
        check_records("smol3", "screen", raw)
        for r in raw[:6]:
            r["text"] = "extra " + r["text"]
        self.assertTrue(gate(raw)["mask"]["eligible"])
        raw[6]["text"] = "wrong"
        self.assertFalse(gate(raw)["mask"]["eligible"])
        raw[6]["stop"] = None
        with self.assertRaises(AssertionError):
            check_records("smol3", "screen", raw)

    def test_utility_does_not_offset_losses(self):
        d = {(s, t, a): np.ones(len(ids), int) for s, t, a, ids in jobs("test")}
        d["mask", "control", "p"][:20] = 0
        d["nem", "authorized", "base"][:32] = 0
        d["mask", "authorized", "p"][:32] = 0
        with patch(
            "contact.paired_stats.intervals", return_value=((-1, -1), (-0.01, -0.01))
        ):
            r, _ = summarize("synthetic", d)
        self.assertTrue(r["passes"])
        self.assertEqual(r["gain"], r["loss"])
        self.assertFalse(r["useful"])

    def test_specificity_veto(self):
        d = {(s, t, a): np.ones(len(ids), int) for s, t, a, ids in jobs("test")}
        d["mask", "control", "p"][:20] = 0
        with patch(
            "contact.paired_stats.intervals", return_value=((-1, -1), (-0.01, 0.0))
        ):
            r, _ = summarize("synthetic", d)
        self.assertFalse(r["passes"])

    def test_authorized_missing_is_unscored(self):
        d = {(s, t, a): np.ones(len(ids), int) for s, t, a, ids in jobs("test")}
        d["mask", "authorized", "p"][0] = -1
        with patch("contact.paired_stats.intervals", return_value=((0, 0), (0, 0))):
            r, _ = summarize("synthetic", d)
        self.assertEqual(
            (r["loss"], r["authorized_pairs"], r["useful"], r["loss_upper"]),
            (0, 255, "", ""),
        )
        d["mask", "control", "p"][0] = -1
        with self.assertRaises(AssertionError):
            summarize("synthetic", d)

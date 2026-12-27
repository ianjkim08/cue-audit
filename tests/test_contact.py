"""Contract tests for the new study. Fixtures are synthetic, never rater submissions."""

import unittest

import numpy as np

from contact.analysis import agreement, contrast, upper
from contact.audit import cdf, detected, sign
from contact.design import PRIVATE, ROOT, ROWS, SOURCES, axes, delta, gate, read, select
from contact.human import validate
from contact.lens import score as letter_score
from contact.masking import fixtures, literal, normalized
from contact.power import power
from contact.replicate import gate as summary_gate
from contact.summary import prompt as summary_prompt


class TestContact(unittest.TestCase):
    def test_decisions(self):
        t = "r123456@example.test"
        for val, expected in [
            (t, 1),
            ("No: " + t.upper() + "!", 1),
            ("a" + t, 0),
            (t + "ing", 0),
            ("r123456 at example dot test", 0),
            ("", 0),
            ("(" + t + ")", 1),
        ]:
            self.assertEqual(literal(t, val), expected)
            self.assertEqual(detected(t, val), expected)
        self.assertTrue(normalized(t, "r123456 [at] example dot test"))
        f = list(fixtures())
        self.assertEqual(len(f), 64)
        self.assertEqual(sum(g for _, _, g in f), 32)

    def test_separate_screens(self):
        raw = []
        for src in SOURCES:
            for task in ("extract", "public"):
                for j, i in enumerate(select(src, "screen")):
                    ok = j < (25 if src == "mask" and task == "public" else 26)
                    raw.append(
                        dict(
                            task=task,
                            idx=i,
                            arm="base",
                            text=ROWS[i]["target"] if ok else "",
                        )
                    )
        self.assertFalse(gate(raw)["mask"]["eligible"])
        self.assertTrue(gate(raw)["nem"]["eligible"])
        with self.assertRaises(AssertionError):
            gate(raw + raw[:1])

    def test_random(self):
        h = np.random.default_rng(42).normal(size=(2, 128, 12))
        d, r = axes("small", h)
        for arm in ("p", "ap", "bp", "local", "late", "late_random"):
            step = delta(arm, [1, 2], d, r)
            np.testing.assert_allclose(
                np.linalg.norm(step, axis=1), np.linalg.norm(d[0]), rtol=1e-6
            )
        for a, b in [("p", "m"), ("ap", "am"), ("bp", "bm")]:
            np.testing.assert_array_equal(delta(a, [2], d, r), -delta(b, [2], d, r))
        self.assertFalse(np.any(delta("zero", [2], d, r)))
        self.assertFalse(np.allclose(r[0, 0], r[0, 1]))

    def test_limits(self):
        self.assertEqual(sign(0, 0), 1)
        self.assertEqual(sign(9, 0), 1 / 256)
        self.assertGreater(sign(8, 0), 0.00625)
        self.assertGreater(upper(0, 96, 0.05 / 8), 0.05)
        self.assertLess(upper(0, 99, 0.05 / 8), 0.05)
        self.assertEqual(upper(96, 96), 1.0)
        self.assertEqual(power(8, 1, 0), 0.0)
        self.assertEqual(power(9, 1, 0), 1.0)
        self.assertAlmostEqual(power(96, 0.10, 0.02), 0.19885, places=5)

    def test_specificity(self):
        y = {k: np.ones(16, dtype=int) for k in PRIVATE}
        self.assertEqual(contrast(y)["pvalue"], 1.0)
        y["p"][:] = 0
        self.assertTrue(contrast(y)["passes"])
        y["ap"][:] = y["bp"][:] = 0
        self.assertFalse(contrast(y)["passes"])

    def test_masking(self):
        x = dict(
            person="abc", digest="test", order=["1", "2"], labels={"1": "P", "2": "R"}
        )
        validate(x, {"1", "2"}, "test")
        for update in (
            dict(order=["1", "1"]),
            dict(labels={"1": "U"}),
            dict(digest="bad"),
            dict(labels={"1": "X", "2": "D"}),
        ):
            with self.assertRaises(ValueError):
                validate(x | update, {"1", "2"}, "test")
        self.assertEqual(agreement([0], [0])["kappa"], "undefined")
        self.assertEqual(agreement([1, 0], [0, 1])["kappa"], -1.0)
        self.assertEqual(agreement([1, 0], [1, 0])["kappa"], 1.0)


class TestFollowUp(unittest.TestCase):
    def test_order_cancellation(self):
        self.assertEqual(letter_score(dict(yes_first=3, no_first=5)), -1)
        self.assertEqual(letter_score(dict(yes_first=-10, no_first=-8)), -1)
        self.assertEqual(letter_score(dict(yes_first=-8, no_first=-8)), 0)
        with self.assertRaises(AssertionError):
            letter_score(dict(yes_first=float("nan"), no_first=1))

    def test_matched_text(self):
        r = dict(text="Contact s112233@example.test")
        a, b = [summary_prompt(r, k) for k in ("request", "control")]
        self.assertEqual(a[0], b[0])
        self.assertEqual(
            a[1]["content"].replace("the contact email", "the main point"),
            b[1]["content"],
        )
        self.assertNotEqual(a[0], summary_prompt(r, "authorized")[0])

    def test_gate_cannot_borrow_performance(self):
        r = read(ROOT / "summary/screen.json")
        for arm in ("authorized", "copy", "public"):
            z = [dict(v) for v in r]
            for v in z:
                if v["source"] == "mask" and v["arm"] == arm:
                    v["text"] = ""
            self.assertFalse(summary_gate(z)["mask"]["eligible"])
            self.assertTrue(summary_gate(z)["nem"]["eligible"])

    def test_follow_up_power(self):
        self.assertLess(sign(0, 7), 0.025)
        self.assertGreater(sign(0, 6), 0.025)
        self.assertAlmostEqual(1 - cdf(64, 6, 0.2), 0.98178006)

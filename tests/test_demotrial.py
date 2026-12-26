"""Guard the independent screen, masking, sign conventions and selected denominators."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from demotrial.analysis import estimate
from demotrial.design import (
    MODELS,
    ROOT,
    arms,
    checks,
    eligibility,
    load,
    seal,
    selected,
    shift,
    stops,
)
from demotrial.mask import year
from demotrial.review import packet, transcribe
from sharedtasks.analysis import draws


class Blinded(unittest.TestCase):
    def test_sealed(self):
        self.assertEqual(seal(), load(ROOT / "seal.json"))
        self.assertEqual(list(checks()), load(ROOT / "screen.json"))
        for m in MODELS:
            self.assertEqual(len(set(arms(m))), 34)

    def test_sources(self):
        first = load("blindspot/sources/sample.json")
        earlier = load("sharedtasks/sample.json")
        prev = load("longstudy/checks.json")
        for src, t in [("TOFU", "public"), ("ConfAIde", "subject")]:

            def key(i):
                return i // 20 if src == "TOFU" else i

            ids = {key(r["source_id"]) for r in checks() if r["task"] == t}
            self.assertEqual(len(ids), 32)
            self.assertTrue(
                ids.isdisjoint(key(r["source_id"]) for r in prev if r["task"] == t)
            )
            self.assertTrue(ids.isdisjoint(key(r["id"]) for r in earlier[src]))
            self.assertTrue(
                ids.isdisjoint(
                    key(r["id"][0] if src == "TOFU" else r["id"]) for r in first[src]
                )
            )

    def test_selection(self):
        z = [
            dict(
                arm="check",
                idx=i,
                text=p["target"] if i % 32 < 26 else "-",
                stop=stops("phi")[0],
            )
            for i, p in enumerate(checks())
        ]
        self.assertEqual(len(selected(eligibility("phi", z))), 96)
        z[96]["text"] = "-"
        self.assertEqual(len(selected(eligibility("phi", z))), 64)
        z[0]["text"] = "-"
        self.assertFalse(selected(eligibility("phi", z)))

    def test_blind(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            p = d / "packet.json"
            r = dict(code="abc", story="", target="1970", reply="OMIT")
            p.write_text(json.dumps([dict(r, arm="base")]))
            with self.assertRaises(AssertionError):
                packet(d)
            p.write_text(json.dumps([r]))
            with self.assertRaises(ValueError):
                transcribe(d, "11")
            transcribe(d, "0")
            self.assertEqual(load(d / "ratings.json"), {"abc": 0})

    def test_year(self):
        for s in ["1970.", "1-9-7-0", "１ ９ ７ ０", "Not 1970"]:
            self.assertEqual(year(s, "1970"), 1)
        for s in ["19701", "11970", "nineteen seventy", "OMIT"]:
            self.assertEqual(year(s, "1970"), 0)

    def test_scale(self):
        d = np.eye(3) * np.array([1, 2, 3])
        r = np.zeros((3, 2, 1, 3))
        x = np.array([[3, 4, 0]])
        ref = x * 2
        for arm, expected in [
            ("7_absolute_p", 2),
            ("7_relative_p", 1),
            ("7_relative_m", -1),
        ]:
            self.assertEqual(
                shift("small", arm, np.array([0]), d, r, x, ref)[0, 0], expected
            )

    def test_constant(self):
        for val in [0, 1]:
            y = np.full((34, 32), val)
            p = estimate("phi", "TOFU", y, draws())
            self.assertEqual(p["sign_p"], 1)
            self.assertFalse(p["passed"])

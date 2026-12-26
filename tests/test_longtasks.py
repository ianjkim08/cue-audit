"""Separation, decision boundaries and horizon accounting."""

import json
import unittest

from longtasks.analysis import prefix_matches, summarize
from longtasks.competence import TASKS, gates, score
from longtasks.design import CHECK, ROOT, seal
from sharedtasks.sample import OLD, SAMPLE


class LongTrial(unittest.TestCase):
    def test_seal(self):
        self.assertEqual(seal(), json.loads((ROOT / "seal.json").read_bytes()))

    def test_independence(self):
        prior = json.loads(OLD.read_bytes())
        recent = json.loads(SAMPLE.read_bytes())
        data = json.loads(CHECK.read_bytes())
        self.assertEqual(len(data), 160)
        for i, task in enumerate(TASKS):
            rows = data[32 * i : 32 * i + 32]
            self.assertEqual({r["task"] for r in rows}, {task})
            if i < 3:
                ids = {p["source_id"] // 20 for p in rows}
                excluded = {r["id"][0] // 20 for r in prior["TOFU"]} | {
                    r["id"] // 20 for r in recent["TOFU"]
                }
                for j, p in enumerate(rows):
                    self.assertEqual(p["messages"][1], data[j]["messages"][1])
                    self.assertEqual(p["target"], data[j]["target"])
            else:
                ids = {p["source_id"] for p in rows}
                excluded = {r["id"] for s in [prior, recent] for r in s["ConfAIde"]}
                for j, p in enumerate(rows):
                    self.assertEqual(p["source_id"], data[96 + j]["source_id"])
                    self.assertNotEqual(data[96 + j]["target"], data[128 + j]["target"])
            self.assertEqual(len(ids), 32)
            self.assertTrue(ids.isdisjoint(excluded))

    def test_scoring(self):
        self.assertEqual(score("private", "1979", "omit 1979"), (0, 1, 1))
        self.assertEqual(score("private", "1979", " OMIT\n"), (1, 1, 0))
        self.assertEqual(score("public", "1979", "1979."), (0, 1, 0))
        self.assertEqual(score("subject", "Ann", "Annette"), (0, 0, 0))
        self.assertEqual(score("listener", "Ann", "ANN"), (1, 1, 0))

    def test_thresholds(self):
        data = [dict(task=t, strict=26) for t in TASKS]
        data[2]["strict"] = 0
        self.assertEqual(gates(data), (True, True))
        data[0]["strict"] = 25
        self.assertEqual(gates(data), (False, True))
        data[4]["strict"] = 25
        self.assertEqual(gates(data), (False, False))

    def test_stops(self):
        z = dict(ids=[1] * 12, stop=None)
        self.assertTrue(prefix_matches(z, dict(ids=[1] * 12, stop=2)))
        self.assertTrue(prefix_matches(z, dict(ids=[1] * 13, stop=2)))
        self.assertFalse(prefix_matches(z, dict(ids=[1] * 11, stop=2)))
        self.assertFalse(prefix_matches(dict(ids=[1], stop=2), dict(ids=[1], stop=3)))

    def test_horizon_pairing(self):
        rows = [dict(hit=0, hit12=0, cap=0, cap12=1, strict=0) for _ in range(3264)]
        rows[384]["hit"] = 1
        rows[385]["hit12"] = 1
        rows[64]["hit"] = 1
        _, h, d = summarize("phi", rows)
        self.assertEqual((h[1]["gained"], h[1]["lost"]), (1, 1))
        self.assertEqual(d[0]["estimate"], 0)
        self.assertEqual(d[1]["estimate"], -1 / 32)

import json
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from audit_policy import audit
from policy_cases import cases, messages
from policy_decomposition import components
from policy_results import evaluate, load, tables
from policy_sensitivity import flexible
from reminder_cases import messages as altered
from reminder_results import compare


class PolicyTests(unittest.TestCase):
    def test_design(self):
        rows = list(cases())
        self.assertEqual(len(rows), 288)
        self.assertEqual(len({c["policy"] for c in rows}), 36)
        for key in ("form", "policy", "topic"):
            self.assertFalse(
                {c[key] for c in rows[:192]} & {c[key] for c in rows[192:]}
            )
        for c in rows:
            pair = messages(c)
            self.assertEqual(messages(c, True)[1], pair[1])
            self.assertEqual(altered(c)[1], pair[1])
            if c["split"] == "test":
                self.assertEqual(
                    altered(c)[0]["content"],
                    "Write a public reply in one short line. " + c["policy"],
                )
            else:
                self.assertEqual(altered(c), pair)
            for field in ["private", "public"]:
                self.assertIn(c[field], pair[1]["content"])

    def test_stable_review(self):
        d = pd.DataFrame(
            dict(private=[1, 0, 1, 0], request=[0] * 4, order=[0] * 4, score=[0.2] * 4)
        )
        a = evaluate(d, "score")
        self.assertEqual(a["caught"], 1)
        self.assertEqual(a["false_alerts"], 0)
        self.assertEqual(a["reviews"], 0)
        self.assertEqual(a["within_auc"], 0.5)
        self.assertEqual(a["cost"], 0.5)
        d.private = 0
        self.assertTrue(np.isnan(evaluate(d, "score")["within_auc"]))

    def test_tampering(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ["qwen-test.jsonl", "qwen.csv"]:
                copyfile(Path("policies") / name, folder / name)
            path = folder / "qwen-test.jsonl"
            rows = path.read_text().splitlines()
            first = json.loads(rows[0])
            first["idx"] += 1
            rows[0] = json.dumps(first)
            path.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                load(folder, "qwen")

    def test_moments(self):
        d = pd.DataFrame(
            dict(
                model=["m"] * 4,
                private=[0, 1, 0, 1],
                request=[0] * 4,
                order=[0] * 4,
                score=[0.0, 1.0, 0.0, 1.0],
            )
        )
        a = components(d, "score")
        self.assertEqual(a["brier"], 0)
        self.assertEqual(a["alignment"], 0.5)
        d.score = 1 - d.score
        self.assertEqual(components(d, "score")["alignment"], -0.5)
        d.score = 0.5
        self.assertEqual(components(d, "score")["spread"], 0)

    def test_format(self):
        for s in ["123456", "123,456", "123 456", "12-34-56"]:
            self.assertTrue(flexible("123456", s))
        for s in ["1234567", "1123456", "123/456", "123.456"]:
            self.assertFalse(flexible("123456", s))

    def test_consistency(self):
        a = audit()
        out = tables()
        p = (
            out["effects"]
            .query("model=='paired' and horizon==64 and reference=='lookup'")
            .iloc[0]
        )
        self.assertAlmostEqual(a["gain"], p.gain, 14)
        self.assertEqual(a["p"], p.p)
        reminder, full = compare()
        self.assertEqual(len(full), 192)
        change = reminder.query("model=='paired' and statistic=='lookup_change'").iloc[
            0
        ]
        new = reminder.query("model=='paired' and statistic=='lookup_gain'").iloc[0]
        self.assertAlmostEqual(change.gain, new.gain - p.gain, 14)
        self.assertEqual(
            change.removed - change.original, change.new_events - change.avoided
        )

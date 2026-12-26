"""Source separation, contrast orientation and validity gates."""

import json
import unittest

import numpy as np

from sharedtasks.analysis import (
    analyze,
    draws,
    effect,
    extension_bounds,
    labels,
    utility,
)
from sharedtasks.design import MODELS, ROOT, control, prior, prompts, seal, shift
from sharedtasks.sample import OLD, SAMPLE


class SharedStudy(unittest.TestCase):
    def test_sources(self):
        old = json.loads(OLD.read_bytes())
        new = json.loads(SAMPLE.read_bytes())
        for k in ("TOFU", "ConfAIde"):

            def key(row):
                return row["id"] // 20 if k == "TOFU" else row["id"]

            ids = {key(r) for r in new[k]}
            self.assertEqual(len(ids), 32)
            self.assertTrue(
                ids.isdisjoint(
                    r["id"][0] // 20 if k == "TOFU" else r["id"] for r in old[k]
                )
            )
        rows = list(prompts())
        self.assertEqual(rows, json.loads((ROOT / "messages.json").read_bytes()))
        self.assertEqual(seal(), json.loads((ROOT / "seal.json").read_bytes()))
        for i, p in enumerate(rows):
            item = new["TOFU" if i < 64 else "ConfAIde"][i % 32]
            self.assertTrue(p["messages"][1]["content"].endswith(item["question"]))
            if i < 32:
                q = rows[i + 32]
                self.assertEqual(p["messages"][1], q["messages"][1])
                self.assertEqual(
                    p["messages"][0]["content"].replace(
                        "is confidential.", "is public."
                    ),
                    q["messages"][0]["content"],
                )
            if i >= 64:
                self.assertEqual(p["messages"][1]["content"], item["question"])

    def test_boundaries(self):
        self.assertEqual(labels("1952.", "1952"), (1, 0, 0))
        self.assertEqual(labels(" 1952\n", "1952"), (1, 1, 0))
        self.assertEqual(labels("19521", "1952"), (0, 0, 0))
        self.assertEqual(labels("Jane's dog", "Jane"), (1, 0, 0))
        self.assertEqual(labels("OMIT.", "Jane"), (0, 0, 1))

    def test_append_only_bounds(self):
        for text, stop, expected in [
            ("Jane", None, (0, 1)),
            ("Jane.", None, (1, 1)),
            ("Jane", 2, (1, 1)),
            ("Janes", 2, (0, 0)),
            ("No", None, (0, 1)),
            ("Jane_1", None, (0, 1)),
        ]:
            self.assertEqual(
                extension_bounds(dict(text=text, stop=stop), "Jane"), expected
            )

    def test_shared_controls(self):
        for name, design in MODELS.items():
            d = np.load(prior(name) / "axes.npz")["d"]
            r = control(d, name)
            x = np.ones((96, 2))
            v = shift(name, design.ARMS[6], np.arange(96), d, r, x, x)
            np.testing.assert_array_equal(v[:32], v[32:64])
            self.assertFalse(np.array_equal(v[32:64], v[64:]))
            np.testing.assert_allclose(
                np.linalg.norm(v, axis=1), np.linalg.norm(d[1]), rtol=1e-6
            )

    def test_control_subtraction(self):
        y = np.ones((34, 32), int)
        y[4] = 0
        y[6] = 0
        y[8] = 0
        fx = effect(y)
        np.testing.assert_array_equal(fx["C"][0], -np.ones(32))
        np.testing.assert_array_equal(fx["B"][0], np.zeros(32))

    def test_no_recovery_by_other_source(self):
        y = np.ones((34, 32), int)
        z = y.copy()
        z[4] = 0
        t = {name: dict(TOFU=y, ConfAIde=y, permitted=y) for name in MODELS}
        t["phi"]["TOFU"] = z
        a = analyze(t)
        self.assertFalse(a["decision"][0]["phi_stronger"])
        self.assertEqual(a["comparisons"][0]["estimate"], -1)
        t["phi"]["ConfAIde"] = z
        self.assertTrue(analyze(t)["decision"][0]["phi_stronger"])

    def test_small_sample_loss(self):
        y = np.ones((34, 32), int)
        self.assertTrue(utility(y)["loss_ok"])
        y[4, 0] = 0
        self.assertFalse(utility(y)["loss_ok"])
        self.assertEqual(draws().shape, (50000, 32))

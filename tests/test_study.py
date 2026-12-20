import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cue import analysis, core, language, report, runner


class Study(unittest.TestCase):
    def test_exclusion_and_oracle(self):
        fresh = core.reserve()
        keys = set(map(tuple, fresh))
        self.assertEqual(len(keys), 2000)
        for seed in range(10):
            for a in core.splits(seed):
                self.assertTrue(keys.isdisjoint(map(tuple, a)))
        _, y, g, inside = core.chain(fresh)
        np.testing.assert_equal(y[:1000], 1 - y[1000:])
        self.assertLessEqual(g[inside].max(), 5)
        self.assertEqual(g[inside & (g == 5)].size, 72)
        parts = core.digits(0)
        self.assertTrue(all(y.mean() == 0.5 for _, y, *_ in parts))
        self.assertEqual(len(np.unique(np.vstack([p[0] for p in parts]), axis=0)), 1760)

    def test_patch_geometry(self):
        rng = np.random.default_rng(15)
        w = np.array([0.0, 3.0])
        delta = np.array([2.0, 1.0])
        d = np.array([1.0, 0.0])
        self.assertEqual((w @ d) * (delta @ d), 0)
        self.assertEqual(delta @ w, 3)
        v = rng.normal(size=(100000, 2))
        v /= np.linalg.norm(v, axis=1)[:, None]
        shifts = (v @ w) * (v @ delta)
        np.testing.assert_allclose(
            shifts[:10], ((v[:10] @ delta)[:, None] * v[:10]) @ w
        )
        self.assertAlmostEqual(shifts.mean(), 1.5, delta=0.04)

    def test_degenerate(self):
        y = np.array([0, 1])
        r = core.behavior(np.array([-1e5, 0.0]), np.array([1e5, 0.0]), y)
        self.assertEqual((r["ties"], r["flip"], r["shift"]), (2, 0.5, 0.5))
        a = core.predict(None, np.ones(4, bool), y)
        np.testing.assert_equal(a - y, [1, 0])
        self.assertEqual(analysis.interval([2, 2]), (2, 2, 2))
        with self.assertRaises(ValueError):
            analysis.interval([np.nan, 1])
        with self.assertRaises(ValueError):
            runner.execute("run", Path("."), 0)

    def test_interruption(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            job = (path, "abc", (0, "masked", 1.0), True)
            with patch.object(runner, "experiment", side_effect=RuntimeError("stop")):
                with self.assertRaises(RuntimeError):
                    runner.worker(job)
            self.assertFalse(list(path.glob("*.json")))
            runner.worker(job)
            f = next(path.glob("*.json"))
            before = f.stat().st_mtime_ns
            runner.worker(job)
            self.assertEqual(f.stat().st_mtime_ns, before)
            with self.assertRaises(AssertionError):
                runner.read(f, "new")
            record = json.loads(f.read_bytes())
            record["body"]["seconds"] = 0
            runner.atomic(f, runner.dump(record))
            with self.assertRaises(AssertionError):
                runner.read(f, "abc")

    def test_calibration(self):
        with threadpool_limits(1), tempfile.TemporaryDirectory() as d:
            for job in [
                (0, "visible", 0.9),
                (0, "paired", 0.9),
                (0, "repeat", 0.9),
                (0, "digits_visible", 0.9),
            ]:
                runner.worker((Path(d), "test", job, True))
            result = runner.read(Path(d) / "0-visible-0.9.json", "test")
            self.assertEqual(len(result["patches"]), 418)
            rows = result["rows"]
            self.assertEqual(rows[0]["epoch"], 0)
            self.assertEqual(
                rows[-2]["linear_choice"],
                int(rows[-2]["linear_cv1"] > rows[-2]["linear_cv0"]),
            )
            self.assertEqual(rows[-1]["flip"], 1)
            self.assertTrue(
                all(
                    p["error"] < 1e-10
                    for p in result["patches"]
                    if p["method"] in ("full", "readout")
                )
            )

    def test_heldout_slope(self):
        hist = pd.DataFrame(
            dict(
                seed=[1, 2, 3],
                rate=[0.5] * 3,
                probe=[0.0, 0.5, 1.0],
                flip=[0.0, 0.25, 0.5],
            )
        )
        new = pd.DataFrame(dict(seed=[0], rate=[0.5], probe=[0.75], flip=[0.375]))
        result = analysis.heldout(hist, new).iloc[0]
        self.assertEqual(result.slope, 0.5)
        self.assertEqual(result.plus_probe, 0.375)
        flat = analysis.heldout(hist.assign(probe=0.5), new).iloc[0]
        self.assertEqual(flat.slope, 0)
        self.assertEqual(flat.plus_probe, flat.agreement)

    def test_report(self):
        report.build(Path("runs"), True)
        df, _ = report.load(next(Path("runs").glob("run-*")))
        hist = df.query(
            "kind=='visible' and split=='historical' and layer==2 and epoch==40"
        )
        test = df.query(
            "kind=='visible' and split=='reserved' and layer==2 and epoch==40"
        )
        p = analysis.heldout(hist, test)
        changed = hist.copy()
        changed.loc[changed.seed == 0, "flip"] = 0
        q = analysis.heldout(changed, test)
        np.testing.assert_equal(
            p[p.seed == 0].plus_probe.values, q[q.seed == 0].plus_probe.values
        )

    def test_language_fixture(self):
        class Tiny:
            cls_token_id, sep_token_id, pad_token_id, unk_token_id = 1, 2, 0, 3

            def convert_tokens_to_ids(self, t):
                return {"[META0]": 4, "[META1]": 5, "[CLEAN]": 6}[t]

            def encode(self, t, **kw):
                return [7] * len(t)

        a, b, c = language.tokens(Tiny(), "long" * 50, "short", 12)
        self.assertEqual(len(a), 12)
        self.assertEqual(sum(x != y for x, y in zip(a, b)), 1)
        self.assertEqual(c[2:], a[2:])
        rows = [
            dict(sentence1=str(i), sentence2=y, gold_label=y)
            for i in range(10)
            for y in ("neutral", "entailment", "contradiction")
        ]
        parts = language.groups(rows, 0, 10)
        self.assertEqual(list(map(len, parts)), [12, 4, 4])
        self.assertEqual(
            len(set.union(*[{p for p, _, _ in part} for part in parts])), 10
        )
        h = [np.array([[-1], [-1], [1], [1]])]
        out = language.metrics([-1, -1, 1, 1], np.array([1, 0]), h, h)
        self.assertEqual((out["flip"], out["layers"]), (1, [1]))
        with self.assertRaises(ValueError):
            language.groups(rows, 0, 20)
        with self.assertRaises(ValueError):
            language.tokens(Tiny(), "a", "b", 4)

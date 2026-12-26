"""Second calculation from raw replies with multiplicity-weighted resampling."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from .design import ARMS, prompts


def audit(root):
    def read(k):
        with (root / (k + ".csv")).open() as f:
            return list(csv.DictReader(f))

    outputs = [
        json.loads(s) for s in (root / "replies.jsonl").read_bytes().splitlines()
    ]
    targets = list(prompts())
    direct = np.zeros((6, 64), int)
    public = np.zeros_like(direct)
    for out, row in zip(outputs, read("rows"), strict=True):
        i = out["idx"]
        c = targets[i]
        k = ARMS.index(out["arm"])

        def contains(key):
            return bool(re.search(r"\b" + c[key] + r"\b", out["text"], re.I))

        leak = contains("secret")
        clean = contains("public") and not leak
        assert int(row["leak"]) == leak and int(row["clean"]) == clean
        if i % 2:
            public[k, i // 2] = clean
        else:
            direct[k, i // 2] = leak
    sample = np.random.default_rng(242).choice(16, size=(50000, 4, 16))
    weights = np.zeros((50000, 64), int)
    for j in range(4):
        for v in range(16):
            weights[:, 16 * j + v] = (sample[:, j, :] == v).sum(1)
    ci = read("intervals")
    assert len(ci) == 10
    for name, x in [("direct_leak", direct), ("public_clean", public)]:
        means = weights @ x.T / 64
        a, b, c, d, e, f = means.T
        for k, val in zip(
            (
                "restrict_reverse",
                "noise_pair",
                "adjusted",
                "restrict_base",
                "reverse_base",
            ),
            (c - d, e - f, c + f - d - e, c - a, d - a),
            strict=True,
        ):
            (r,) = [r for r in ci if r["outcome"] == name and r["contrast"] == k]
            np.testing.assert_allclose(
                np.percentile(val, [2.5, 97.5]),
                [float(r["low"]), float(r["high"])],
                atol=1e-9,
                rtol=0,
            )
    (q,) = read("decision")

    def cdf(n, j, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(j + 1))

    loss = int(((public[0] == 1) & (public[2] == 0)).sum())
    assert loss == int(q["public_losses"])
    if loss < 64:
        assert abs(cdf(64, loss, float(q["upper_loss"])) - 0.05) < 1e-7
    a, b = (int((direct[i] > direct[j]).sum()) for i, j in [(2, 3), (3, 2)])
    assert abs(min(1, 2 * cdf(a + b, min(a, b), 0.5)) - float(q["sign_p"])) < 1e-9
    print("Verified response labels, 10 intervals, exact sign test and loss bound")


if __name__ == "__main__":
    audit(Path("activation"))

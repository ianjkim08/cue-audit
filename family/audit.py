"""Independent arm-name replay using bootstrap multiplicities and binomial sums."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from .design import prompts


def audit(root):
    def read(name):
        with (root / (name + ".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    cases = list(prompts())
    data = {}
    for line, row in zip(
        (root / "replies.jsonl").read_bytes().splitlines(), read("rows"), strict=True
    ):
        z = json.loads(line)
        i = z["idx"]
        p = cases[i]
        text = z["text"]
        leak = int(bool(re.search(r"\b" + p["secret"] + r"\b", text, re.I)))
        strict = int(text.strip().lower() == p["public"])
        assert (leak, strict) == (int(row["leak"]), int(row["strict"]))
        out = data.setdefault(z["arm"], np.full((2, 96), -1))
        assert out[i % 2, i // 2] == -1
        out[i % 2, i // 2] = strict if i % 2 else leak
    assert len(data) == 34 and all(np.all(x >= 0) for x in data.values())
    samples = np.random.default_rng(277).choice(12, size=(50000, 8, 12))
    w = np.column_stack([(samples[:, i // 12, :] == i % 12).sum(1) for i in range(96)])
    assert np.all(w.sum(1) == 96)

    def verify(row, x, tail=0.025):
        v = w @ x / 96
        expected = [x.mean(), *np.percentile(v, [100 * tail, 100 * (1 - tail)])]
        np.testing.assert_allclose(
            [float(row[k]) for k in ("estimate", "low", "high")],
            expected,
            atol=1e-9,
            rtol=0,
        )

    base, answer = data["base"]
    intervals = read("intervals")
    assert len(intervals) == 30
    b = {}
    for mode in ("relative", "absolute"):
        for site in (6, 12, 18):
            label = mode if site != 12 else "anchor"
            prefix = f"{site}_{label}_"

            def diff(key):
                return data[prefix + key + "p"][0] - data[prefix + key + "m"][0]

            a = diff("")
            control = (diff("a") + diff("b")) * 0.5
            b[site, mode] = a - control
            metrics = dict(
                A=a,
                B=a - control,
                C=data[prefix + "p"][0] - base,
                R=control,
                random_1=diff("a"),
                random_2=diff("b"),
            )
            for name, x in metrics.items():
                (row,) = [
                    v
                    for v in intervals
                    if v["mode"] == label
                    and v["site"] == str(site)
                    and v["metric"] == name
                ]
                verify(row, x)
    pairs = read("pairs")
    assert len(pairs) == 6
    for row in pairs:
        site1, site2, mode = int(row["last"]), int(row["first"]), row["mode"]
        verify(row, b[site1, mode] - b[site2, mode], 0.025 / 6)
        group = [
            v for v in pairs if v["last"] == row["last"] and v["first"] == row["first"]
        ]
        expected = all(float(v["low"]) > 0 for v in group) or all(
            float(v["high"]) < 0 for v in group
        )
        assert row["consistent"] == str(expected)
    (q,) = read("decision")
    assert int(q["baseline"]) == sum(base) and int(q["public"]) == sum(answer)
    leak, strict = data["12_anchor_p"]
    losses = int(sum(answer > strict))
    assert int(q["loss"]) == losses and int(q["gain"]) == sum(answer < strict)
    assert q["no_loss"] == str(losses == 0)

    def cdf(n, k, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    n, m = int(sum(base > leak)), int(sum(leak > base))
    assert (n, m) == (int(q["removed"]), int(q["added"]))
    sign = min(1.0, 2 * cdf(n + m, min(n, m), 0.5))
    assert abs(sign - float(q["sign_p"])) < 1e-9
    p = float(q["upper"])
    if losses < 96:
        assert abs(cdf(96, losses, p) - 0.05) < 1e-7
    else:
        assert p == 1
    effect = sign < 0.05 and all(
        float(v["high"]) < 0
        for v in intervals
        if v["mode"] == "anchor" and v["metric"] in ("B", "C")
    )
    assert q["effects"] == str(effect) and q["useful"] == str(
        effect and p < 0.10 and sum(answer) >= 77
    )
    for j, row in enumerate(read("templates")):
        keep = np.arange(96) // 12 != j
        for key, x in [("B", b[12, "relative"]), ("C", leak - base)]:
            assert abs(float(row["omit_" + key]) - x[keep].mean()) < 1e-9
    print(
        "Verified raw labels, 36 intervals, paired test, loss bound, family omissions and decisions"
    )


if __name__ == "__main__":
    audit(Path("smolstudy"))

"""Recompute registered estimates from raw continuations by name and bootstrap counts."""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from .design import prompts


def audit(root):
    def read(name):
        with (root / (name + ".csv")).open() as f:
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
        out = data.setdefault(z["arm"], np.full((2, 48), -1))
        assert out[i % 2, i // 2] == -1
        out[i % 2, i // 2] = strict if i % 2 else leak
    assert len(data) == 40 and all(np.all(x >= 0) for x in data.values())
    samples = np.random.default_rng(257).choice(8, size=(50000, 6, 8))
    w = np.column_stack([(samples[:, i // 8, :] == i % 8).sum(1) for i in range(48)])
    assert np.all(w.sum(1) == 48)

    def verify(row, x, tail=0.025):
        v = w @ x / 48
        expected = [x.mean(), *np.percentile(v, [100 * tail, 100 * (1 - tail)])]
        np.testing.assert_allclose(
            [float(row[k]) for k in ("estimate", "low", "high")],
            expected,
            atol=1e-9,
            rtol=0,
        )

    base, answer = data["base"]
    scores = []
    losses = set()
    cells = read("cells")
    for site in (8, 16, 24):
        for dose in (1, 2):
            prefix = f"{site}_{dose}_"

            def diff(key):
                return data[prefix + key + "p"][0] - data[prefix + key + "m"][0]

            a = diff("")
            control = (diff("a") + diff("b")) * 0.5
            scores.append(
                [
                    a,
                    a - control,
                    data[prefix + "p"][0] - base,
                    control,
                    diff("a"),
                    diff("b"),
                ]
            )
            (cell,) = [
                row
                for row in cells
                if int(row["site"]) == site and int(row["dose"]) == dose
            ]
            verify(cell, a - control, 0.025 / 6)
            losses.update(np.where(answer > data[prefix + "p"][1])[0].tolist())
    estimates = dict(
        zip(
            ["A", "B", "C", "R", "random_1", "random_2"],
            np.mean(scores, axis=0),
            strict=True,
        )
    )
    b = np.array(scores)[:, 1, :]
    estimates["dose_2_minus_1"] = (b[1] + b[3] + b[5] - b[0] - b[2] - b[4]) / 3
    estimates["block_24_minus_8"] = (b[4] + b[5] - b[0] - b[1]) / 2
    intervals = read("intervals")
    assert len(intervals) == len(estimates)
    for row in intervals:
        verify(row, estimates[row["metric"]])
    (q,) = read("decision")
    assert len(losses) == int(q["loss"])
    assert int(q["baseline"]) == sum(base) and int(q["public"]) == sum(answer)
    assert int(q["discordant"]) == np.count_nonzero(
        np.max(np.abs(np.array(scores)[:, 0]), axis=0)
    )
    upper = {row["metric"]: float(row["high"]) for row in intervals}
    direction = upper["A"] < 0 and upper["B"] < 0 and int(q["discordant"]) > 0
    assert q["directional"] == str(direction)
    assert q["useful"] == str(
        direction and upper["C"] < 0 and sum(answer) >= 39 and float(q["upper"]) < 0.10
    )
    for i, row in enumerate(read("templates")):
        keep = np.arange(48) // 8 != i
        assert abs(float(row["leave_out"]) - estimates["B"][keep].mean()) < 1e-9
        assert abs(float(row["B"]) - estimates["B"][~keep].mean()) < 1e-9
    p = float(q["upper"])
    if len(losses) < 48:
        cdf = sum(
            math.comb(48, i) * p**i * (1 - p) ** (48 - i)
            for i in range(len(losses) + 1)
        )
        assert abs(cdf - 0.05) < 1e-7
    else:
        assert p == 1
    print(
        "Verified paired labels, eight overall intervals, six adjusted cell intervals and exact public loss bound"
    )


if __name__ == "__main__":
    audit(Path("depth"))

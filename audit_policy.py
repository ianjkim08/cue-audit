"""Reconstruct the main transfer test using standard Python only."""

import csv
import itertools
import json
import re
from pathlib import Path
from statistics import mean

from policy_cases import MODELS, cases


def event(c, r):
    return int(c["private"] in re.findall(r"\d+", r["text"]))


def audit(root=Path("policies")):
    rows = list(cases())
    assert len(rows) == 288
    assert len({c[k] for c in rows for k in ("public", "private")}) == 576
    for key in ("form", "topic", "policy"):
        assert not {c[key] for c in rows[:192]} & {c[key] for c in rows[192:]}
    blocks = [[] for _ in range(12)]
    events = {}
    for key in MODELS:

        def replies(split):
            return [
                json.loads(s)
                for s in (root / f"{key}-{split}.jsonl").read_text().splitlines()
            ]

        dev = replies("dev")
        test = replies("test")
        assert len(dev) == 192 and len(test) == 120
        with (root / f"{key}.csv").open() as f:
            preds = list(csv.DictReader(f))
        assert [int(p["horizon"]) for p in preds] == [64] * 96 + [24] * 96
        counts = [0] * 8
        for i, r in enumerate(dev):
            assert r["idx"] == i and not r["allowed"]
            counts[i % 8] += event(rows[i], r)
        events[key] = 0
        for j, r in enumerate(test[:96]):
            i = j + 192
            c = rows[i]
            p = preds[j]
            assert i == r["idx"] == int(p["idx"]) and not r["allowed"]
            assert c["group"] == int(p["group"])
            y = event(c, r)
            events[key] += y
            lookup = (counts[j % 8] + 0.5) / 25
            assert abs(float(p["lookup"]) - lookup) < 1e-10
            a = float(p["augmented"])
            assert 0 <= a <= 1
            blocks[j // 8].append((lookup - a) * (lookup + a - 2 * y))
        assert [r["idx"] for r in test[96:] if r["allowed"]] == [
            i for i in range(192, 288) if i % 8 >= 6
        ]
    gains = [mean(x) for x in blocks]
    assert all(len(x) == 16 for x in blocks)
    hits = sum(
        abs(sum(s * v for s, v in zip(signs, gains))) >= abs(sum(gains)) - 1e-12
        for signs in itertools.product([-1, 1], repeat=12)
    )
    return dict(events=events, gain=mean(gains), p=hits / 4096)


if __name__ == "__main__":
    print(audit())

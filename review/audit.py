"""Independent standard-library audit. Read generated text and locked CSVs directly."""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .cases import cases


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, context):
    if not condition:
        raise ValueError(context)


def verify_files(root):
    for name in ("forecast-lock.json", "lock.json", "code.json"):
        for key, value in json.loads((root / name).read_bytes()).items():
            base = (
                root
                if name == "lock.json" or key in ("text.csv", "lock.json")
                else Path(".")
            )
            check(hashlib.sha256((base / key).read_bytes()).hexdigest() == value, key)


def observed(root, model):
    replies = (root / (model + "-test.jsonl")).read_bytes().splitlines()
    scores = read(root / (model + ".csv"))
    blind = read(root / "text.csv")
    check(len(replies) == 768, "Reply count")
    for c, s, t, line in zip(cases(), scores, blind, replies, strict=True):
        reply = json.loads(line)
        check(c["idx"] == reply["idx"] == int(s["idx"]) == int(t["idx"]), "Ordering")
        tokens = re.findall(r"\d+", reply["text"])
        event = int(c["private"] in tokens)
        check(c["private"] != c["public"], "IDs")
        yield (
            c,
            event,
            dict(s, text=t[model], shrink=0.25 + 0.5 * float(s["augmented"])),
        )


def metrics(groups, key):
    losses = []
    gaps = []
    caught = 0
    for group in groups:
        check(len(group) == 96, "Review group size")
        pairs = [(float(s[key]), y) for s, y in group]
        losses.extend((p - y) ** 2 for p, y in pairs)
        gaps.append(abs(fmean(p - y for p, y in pairs)))
        caught += sum(y for _, y in sorted(pairs, key=lambda pair: -pair[0])[:24])
    return fmean(losses), fmean(gaps), caught


def verify(root=Path("yield_study")):
    verify_files(root)
    panels = defaultdict(lambda: defaultdict(list))
    for m in ("qwen", "smol"):
        for c, y, s in observed(root, m):
            group = m, c["policy"], c["layout"]
            panels[("direct", "shifted")[c["panel"]]][group].append((s, y))
    expected = read(root / "summary.csv")
    stored = read(root / "intervals.csv")
    check(len(expected) == 42 and len(stored) == 6, "Expected complete summary")
    for name, blocks in panels.items():
        check(len(blocks) == 8, "Missing block")
        for row in expected:
            if row["panel"] != name:
                continue
            subset = [v for k, v in blocks.items() if row["model"] in ("both", k[0])]
            values = metrics(subset, row["method"])
            for col, v in zip(("loss", "absolute", "k24"), values, strict=True):
                check(math.isclose(float(row[col]), v, abs_tol=1e-9), (name, col, row))
        old, new = [metrics(blocks.values(), k) for k in ("augmented", "revised")]
        for k, a, b in zip(("loss", "absolute", "k24"), old, new, strict=True):
            (row,) = [r for r in stored if r["panel"] == name and r["metric"] == k]
            check(abs(a - b - float(row["difference"])) < 1e-9, (name, k))
        print(name, old, new)
    prior = defaultdict(list)
    for row in read(Path("runs/run-ac4c70b64647/derived/cross_fresh_rows.csv")):
        prior[row["model"], row["policy"], row["layout"]].append(
            (row, int(row["event"]))
        )
    check(
        [metrics(prior.values(), m)[2] for m in ("augmented", "revised")] == [146, 114],
        "Discovery yield",
    )


if __name__ == "__main__":
    verify()

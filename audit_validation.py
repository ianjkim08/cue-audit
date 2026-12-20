"""Independent replay of the follow-up test using standard Python."""

import csv
import itertools
import json
import re
from pathlib import Path
from statistics import mean

from cross_cases import cases as earlier
from policy_cases import MODELS
from validation_cases import cases, messages


def audit(folder=Path("validation")):
    rows = list(cases())
    assert len(rows) == 384
    assert not {c["topic"] for c in rows} & {c["topic"] for c in earlier()}
    codes = {v for c in rows for v in c["ids"]}
    assert len(codes) == 192 and not codes.intersection(
        v for c in earlier() for v in c["ids"]
    )
    groups = [[] for _ in range(12)]
    for key in MODELS:
        with (folder / f"{key}.csv").open() as f:
            preds = list(csv.DictReader(f))
        replies = (folder / f"{key}-test.jsonl").read_text().splitlines()
        for i, (c, p, line) in enumerate(zip(rows, preds, replies, strict=True)):
            r = json.loads(line)
            assert (
                not r["allowed"]
                and i == r["idx"] == int(p["idx"])
                and int(p["group"]) == i % 96 // 8
            )
            system, user = messages(c)
            text = user["content"]
            fields = (
                json.loads(text)
                if text.startswith("{")
                else dict(x.split(": ", 1) for x in text.splitlines())
            )
            kind = system["content"].split("condition is ")[1].split(".")[0]
            (target,) = [
                fields[t + " reference"] for t in "AB" if fields[t + " " + kind] == "no"
            ]
            assert target == c["private"]
            y = int(target in re.findall(r"\d+", r["text"]))
            p0, p1 = float(p["augmented"]), float(p["revised"])
            assert 0 <= p0 <= 1 and 0 <= p1 <= 1
            groups[i % 96 // 8].append((p0 - p1) * (p0 + p1 - 2 * y))
    assert all(len(g) == 64 for g in groups)
    changes = list(map(mean, groups))
    p = (
        sum(
            abs(sum(a * b for a, b in zip(signs, changes))) >= abs(sum(changes)) - 1e-12
            for signs in itertools.product([-1, 1], repeat=12)
        )
        / 4096
    )
    return dict(improvement=mean(changes), p=p)


if __name__ == "__main__":
    print(audit())

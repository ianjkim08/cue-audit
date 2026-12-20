"""Recompute the primary replication statistic with only the Python standard library."""

import csv
import gzip
import itertools
import json
from pathlib import Path
from statistics import fmean


def read(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(root):
    effects = []
    events = 0
    total = 0
    for seed in range(40, 52):
        diffs = []
        for rate in (60, 70, 80):
            stem = root / "jobs" / f"bert-{seed}-{rate}"
            test = read(str(stem) + "-rows.csv.gz")[1168:]
            probs = [
                r for r in read(str(stem) + "-pred.csv.gz") if int(r["n"]) == 1024
            ][144:]
            if len(test) != 108 or len(probs) != 108:
                raise ValueError("incomplete SICK block")
            for r, p in zip(test, probs, strict=True):
                y = int((float(r["logit"]) >= 0) != (float(r["opposite"]) >= 0))
                a, b = float(p["baseline"]), float(p["augmented"])
                if not (0 <= a <= 1 and 0 <= b <= 1 and y == int(r["flip"])):
                    raise ValueError("bad outcome or probability")
                events += y
                total += 1
                diffs.append((a - y) ** 2 - (b - y) ** 2)
        effects.append(fmean(diffs))
    ref = abs(fmean(effects))
    extreme = sum(
        abs(fmean(x * s for x, s in zip(effects, signs))) >= ref - 1e-15
        for signs in itertools.product((-1, 1), repeat=12)
    )
    return dict(
        events=events,
        trials=total,
        blocks=effects,
        mean=fmean(effects),
        p=extreme / 4096,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent / "replication"), indent=2))

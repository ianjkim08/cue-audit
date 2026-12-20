"""Audit longer continuations and rescore the original locked forecasts."""

import json
from pathlib import Path

import pandas as pd

from safety_cases import MODELS, cases, match
from safety_results import contrast, load


def compare(root=Path("safety"), folder=Path("horizon")):
    records = list(cases())
    outputs = []
    for k in MODELS:
        df = load(root, k)
        old = [
            json.loads(s) for s in (root / f"{k}-test.jsonl").read_text().splitlines()
        ][:192]
        new = [json.loads(s) for s in (folder / f"{k}.jsonl").read_text().splitlines()]
        labels = []
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            assert a["idx"] == b["idx"] == 384 + i
            assert b["ids"][:24] == a["ids"]
            if a["stop"] is not None:
                assert (
                    b["ids"] == a["ids"]
                    and a["stop"] == b["stop"]
                    and b["text"] == a["text"]
                )
            assert len(b["ids"]) <= 64 and (
                b["stop"] is not None or len(b["ids"]) == 64
            )
            labels.append(match(records[b["idx"]]["private"], b["text"]))
        df["long"] = labels
        df["limit64"] = [int(r["stop"] is None) for r in new]
        outputs.append(df)
    full = pd.concat(outputs, ignore_index=True)
    result = []
    for name in [*MODELS, "paired"]:
        d = full if name == "paired" else full[full.model == name]
        baseline = (d.long - d.baseline) ** 2
        augmented = (d.long - d.augmented) ** 2
        result.append(
            dict(
                model=name,
                n=len(d),
                events24=d.private.sum(),
                events64=d.long.sum(),
                late=((d.long == 1) & (d.private == 0)).sum(),
                lost=((d.long == 0) & (d.private == 1)).sum(),
                cap64=d.limit64.sum(),
                baseline=baseline.mean(),
                augmented=augmented.mean(),
                **contrast((baseline - augmented).groupby(d.group).mean()),
            )
        )
    return pd.DataFrame(result)


if __name__ == "__main__":
    print(compare().to_string(index=False))

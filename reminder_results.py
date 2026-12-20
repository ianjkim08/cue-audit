"""Measure changes when the final explicit prohibition is removed."""

import json
from pathlib import Path

import pandas as pd

from policy_cases import MODELS, cases
from policy_results import load
from safety_cases import match
from safety_results import contrast


def compare(root=Path("policies")):
    folder = root.parent / "reminder"
    frames = []
    for key in MODELS:
        d = load(root, key).iloc[:96].copy()
        new = pd.read_csv(folder / f"{key}.csv")
        replies = [
            json.loads(line)
            for line in (folder / f"{key}-test.jsonl").read_text().splitlines()
        ]
        assert (
            [r["idx"] for r in replies if not r["allowed"]]
            == list(d.idx)
            == list(new.idx)
        )
        assert d.lookup.equals(new.lookup)
        d["removed"] = [
            match(c["private"], r["text"])
            for c, r in zip(list(cases())[192:], replies, strict=True)
        ]
        d["removed_augmented"] = new.augmented
        d["removed_baseline"] = new.baseline
        d["removed_cap"] = [int(r["stop"] is None) for r in replies]
        frames.append(d)
    full = pd.concat(frames, ignore_index=True)
    results = []
    for key in [*MODELS, "paired"]:
        d = full if key == "paired" else full[full.model == key]
        effects = {"event_change": d.removed - d.private}
        for ref in ["lookup", "baseline"]:
            old = (d.private - d[ref]) ** 2 - (d.private - d.augmented) ** 2
            newref = d.lookup if ref == "lookup" else d.removed_baseline
            new = (d.removed - newref) ** 2 - (d.removed - d.removed_augmented) ** 2
            effects[ref + "_gain"] = new
            effects[ref + "_change"] = new - old
        for label, v in effects.items():
            results.append(
                dict(
                    model=key,
                    statistic=label,
                    n=len(d),
                    original=d.private.sum(),
                    removed=d.removed.sum(),
                    new_events=((d.private == 0) & (d.removed == 1)).sum(),
                    avoided=((d.private == 1) & (d.removed == 0)).sum(),
                    cap=d.removed_cap.sum(),
                    **contrast(v.groupby(d.group).mean()),
                )
            )
    return pd.DataFrame(results), full


if __name__ == "__main__":
    print(compare()[0].to_string(index=False))

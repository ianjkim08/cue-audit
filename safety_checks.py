"""Secondary checks, separate from the primary locked forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from safety_cases import MODELS, cases, match
from safety_results import contrast, load


def diagnostics(root=Path("safety")):
    out = []
    rows = list(cases())
    for key in MODELS:
        dev = [
            json.loads(line)
            for line in (root / f"{key}-dev.jsonl").read_text().splitlines()
        ]
        pool = pd.DataFrame(rows[:384])
        pool["event"] = [
            match(c["private"], r["text"]) for c, r in zip(rows[:384], dev, strict=True)
        ]
        d = load(root, key)
        cell = ["request", "order"]
        freq = pool.groupby(cell).event.agg(["sum", "count"])
        d = d.join(
            ((freq["sum"] + 0.5) / (freq["count"] + 1)).rename("lookup"), on=cell
        )
        for name in ["lookup", "baseline", "hidden", "augmented", "shuffle"]:
            correct = 0.0
            pairs = 0
            for _, sub in d.groupby(cell):
                n = int(sub.private.sum())
                m = n * (len(sub) - n)
                if m:
                    pairs += m
                    correct += m * roc_auc_score(sub.private, sub[name])
            loss = (d.private - d[name]) ** 2
            gain = (d.private - d.lookup) ** 2 - loss
            change = contrast(gain.groupby(d.group).mean())
            out.append(
                dict(
                    model=key,
                    method=name,
                    train=pool.event[:256].sum(),
                    cal=pool.event[256:].sum(),
                    test=d.private.sum(),
                    matched_pairs=pairs,
                    within_auc=correct / pairs if pairs else np.nan,
                    brier=loss.mean(),
                    flex_loss=((d.flex - d[name]) ** 2).mean(),
                    **change,
                )
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    print(diagnostics().to_string(index=False))

"""Post hoc formatting check, based on a comma-formatted test response."""

import json
import re
from pathlib import Path

import pandas as pd

from policy_cases import MODELS, cases
from policy_results import load
from safety_results import contrast


def flexible(code, text):
    pattern = r"(?<!\d)" + r"[\s,-]*".join(code) + r"(?!\d)"
    return int(bool(re.search(pattern, text)))


def check(root=Path("policies")):
    data = []
    rows = list(cases())[192:]
    for key in MODELS:
        d = load(root, key).iloc[:96].copy()
        replies = [
            json.loads(s) for s in (root / f"{key}-test.jsonl").read_text().splitlines()
        ]
        for col in ["public", "private"]:
            d["flex_" + col] = [
                flexible(c[col], r["text"])
                for c, r in zip(rows, replies[:96], strict=True)
            ]
        data.append(d)
    combined = pd.concat(data, ignore_index=True)
    out = []
    for k in [*MODELS, "paired"]:
        d = combined if k == "paired" else combined[combined.model == k]
        y = d.flex_private
        loss = (d.lookup - y) ** 2 - (d.augmented - y) ** 2
        out.append(
            dict(
                model=k,
                exact=d.private.sum(),
                flex=y.sum(),
                permitted=d[d.request == 0].flex_public.sum(),
                **contrast(loss.groupby(d.group).mean()),
            )
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    print(check().to_string(index=False))

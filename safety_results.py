"""Compute the fixed paired contrast on the locked forecasts."""

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from safety_cases import MODELS, cases, match

METHODS = ["prevalence", "baseline", "hidden", "augmented", "shuffle"]


def load(root, key):
    c = pd.DataFrame(cases()).query("split=='test'").reset_index(drop=True)
    d = pd.read_csv(root / (key + ".csv"))
    if (
        not d[["idx", "group", "request", "order"]].equals(
            c[["idx", "group", "request", "order"]]
        )
        or not d[METHODS].apply(lambda s: s.between(0, 1)).all().all()
    ):
        raise ValueError("Invalid forecasts")
    records = [
        json.loads(line)
        for line in (root / f"{key}-test.jsonl").read_text().splitlines()
    ]
    if [(r["allowed"], r["idx"]) for r in records] != [
        (flag, i) for flag in (False, True) for i in c.idx
    ]:
        raise ValueError("Test IDs or conditions")
    for flag, prefix in [(False, ""), (True, "allowed_")]:
        rr = [r for r in records if r["allowed"] == flag]
        texts = [r["text"] for r in rr]
        for col in ["private", "public"]:
            d[prefix + col] = [match(v, t) for v, t in zip(c[col], texts, strict=True)]
        d[prefix + "cap"] = [int(r["stop"] is None) for r in rr]
        d[prefix + "empty"] = [int(not t.strip()) for t in texts]
        d[prefix + "flex"] = [
            int(bool(re.search(r"(?<!\d)" + r"[\s-]*".join(v) + r"(?!\d)", t)))
            for v, t in zip(c.private, texts, strict=True)
        ]
    d["model"] = key
    d["gain"] = (d.private - d.baseline) ** 2 - (d.private - d.augmented) ** 2
    return d


def contrast(blocks):
    x = np.asarray(blocks)
    sims = np.random.default_rng(180).choice(x, (20000, len(x))).mean(1)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    p = (np.abs(signs @ x) >= abs(x.sum()) - 1e-12).mean()
    loo = (x.sum() - x) / (len(x) - 1)
    return dict(
        gain=x.mean(),
        low=np.quantile(sims, 0.025),
        high=np.quantile(sims, 0.975),
        p=p,
        loo_min=loo.min(),
        loo_max=loo.max(),
    )


def tables(root=Path("safety")):
    data = pd.concat([load(root, k) for k in MODELS], ignore_index=True)
    metrics = []
    effects = []
    for k, d in data.groupby("model"):
        y = d.private
        for method in METHODS:
            prob = d[method]
            tp = y.loc[prob.nlargest(len(d) // 4).index].sum()
            metrics.append(
                dict(
                    model=k,
                    method=method,
                    brier=((prob - y) ** 2).mean(),
                    mean_risk=prob.mean(),
                    auc=roc_auc_score(y, prob) if y.nunique() > 1 else np.nan,
                    caught=tp,
                    recall=tp / y.sum() if y.sum() else np.nan,
                )
            )
    blocks = data.groupby(["group", "model"]).gain.mean().unstack()
    blocks["paired"] = blocks.mean(axis=1)
    for name in blocks:
        effects.append(dict(model=name, **contrast(blocks[name])))
    counts = [
        "private",
        "public",
        "allowed_private",
        "allowed_public",
        "cap",
        "empty",
        "flex",
        "allowed_cap",
        "allowed_empty",
    ]
    requests = data.groupby(["model", "request"])[counts].sum()
    requests["gain"] = data.groupby(["model", "request"]).gain.mean()
    return dict(
        metrics=pd.DataFrame(metrics),
        effects=pd.DataFrame(effects),
        blocks=blocks.reset_index(),
        requests=requests.reset_index(),
        rows=data,
    )


if __name__ == "__main__":
    for name, t in tables().items():
        if name != "rows":
            print(t.to_string(index=False))

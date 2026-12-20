"""Paired policy, serialization and interaction effects."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cross_cases import cases
from policy_cases import MODELS
from policy_results import METHODS, evaluate
from policy_sensitivity import flexible
from safety_cases import match
from safety_results import contrast

TERMS = ("policy", "format", "interaction")


def factors(cells):
    a, b, c, d = np.asarray(cells, float).T
    return np.column_stack(
        [((c - a) + (d - b)) / 2, ((b - a) + (d - c)) / 2, (d - c) - (b - a)]
    )


def holm(p):
    x = np.asarray(p, float)
    order = np.argsort(x)
    result = np.empty_like(x)
    result[order] = np.minimum(
        1, np.maximum.accumulate(x[order] * np.arange(len(x), 0, -1))
    )
    return result


def load(root, key):
    rows = list(cases())
    d = pd.read_csv(root / f"{key}.csv")
    replies = [
        json.loads(s) for s in (root / f"{key}-test.jsonl").read_text().splitlines()
    ]
    cols = ["idx", "group", "order", "request"]
    if (
        not d[cols].equals(pd.DataFrame(rows)[cols])
        or [r["idx"] for r in replies if not r["allowed"]] != list(range(384))
        or len(replies) != 384
    ):
        raise ValueError("Misaligned factorial data")
    if (
        not d[list(METHODS)].apply(lambda x: x.between(0, 1)).all().all()
        or not d.horizon.eq(64).all()
    ):
        raise ValueError("Bad forecasts")
    for col in (
        "record",
        "policy",
        "layout",
        "topic",
        "switch",
        "intent",
        "status_first",
    ):
        d[col] = [c[col] for c in rows]
    d["model"] = key
    d["cell"] = d.idx // 96
    for col in ["private", "public"]:
        d[col] = [match(c[col], r["text"]) for c, r in zip(rows, replies, strict=True)]
    d["short"] = [
        match(c["private"], r["short"]) for c, r in zip(rows, replies, strict=True)
    ]
    d["flex"] = [
        flexible(c["private"], r["text"]) for c, r in zip(rows, replies, strict=True)
    ]
    d["cap"] = [int(r["stop"] is None) for r in replies]
    d["clean"] = d.public * (1 - d.private)
    d["half"] = 0.5
    for method in ["lookup", "augmented", "baseline"]:
        d[method + "_loss"] = (d[method] - d.private) ** 2
    d["gain"] = d.lookup_loss - d.augmented_loss
    d["increment"] = d.baseline_loss - d.augmented_loss
    for y in ["short", "flex"]:
        d["gain_" + y] = (d.lookup - d[y]) ** 2 - (d.augmented - d[y]) ** 2
    return d


def effects(d, metric):
    pivot = d.groupby(["group", "cell"])[metric].mean().unstack()
    if pivot.shape != (12, 4) or pivot.isna().any().any():
        raise ValueError("Incomplete blocks")
    block = factors(pivot.to_numpy())
    estimates = []
    for name, x in zip(TERMS, block.T, strict=True):
        record = contrast(x)
        estimates.append(dict(term=name, estimate=record.pop("gain"), **record))
    return estimates, block


def decomposition(d):
    c = (
        d.query("policy=='consent'")
        .set_index(["model", "record", "layout"])
        .sort_index()
    )
    v = (
        d.query("policy=='verification'")
        .set_index(["model", "record", "layout"])
        .sort_index()
    )
    assert c.index.equals(v.index) and c.index.is_unique
    relabel = c.private.where(c["switch"] == 0, c.public)
    z = pd.DataFrame(
        dict(
            group=c.group,
            switch=c["switch"],
            both=c.intent == 2,
            original=c.private,
            relabeled=relabel,
            final=v.private,
            correct_pair=c.clean * v.clean,
            flip=c.private != v.private,
            same_output_labels=(relabel == v.private),
        )
    )
    z["label_change"] = z.relabeled - z.original
    z["response_change"] = z.final - z.relabeled
    z["total_change"] = z.final - z.original
    return z.reset_index()


def tables(root=Path("factorial")):
    d = pd.concat([load(root, k) for k in MODELS], ignore_index=True)
    terms = []
    blocks = []
    for model in ["paired", *MODELS]:
        part = d if model == "paired" else d[d.model == model]
        for subset in ["all", "same", "switch"]:
            group = (
                part
                if subset == "all"
                else part[part["switch"] == int(subset == "switch")]
            )
            for metric in [
                "gain",
                "increment",
                "private",
                "lookup_loss",
                "augmented_loss",
                "gain_short",
                "gain_flex",
            ]:
                estimates, values = effects(group, metric)
                if (model, subset, metric) == ("paired", "all", "gain"):
                    for rec, adj in zip(
                        estimates, holm([r["p"] for r in estimates]), strict=True
                    ):
                        rec["holm"] = adj
                for rec in estimates:
                    terms.append(dict(model=model, subset=subset, metric=metric, **rec))
                if model == "paired" and subset == "all":
                    for i, v in enumerate(values):
                        blocks.append(
                            dict(
                                group=i,
                                metric=metric,
                                **dict(zip(TERMS, v, strict=True)),
                            )
                        )
    metrics = []
    controls = []
    for (model, policy, layout), g in d.groupby(["model", "policy", "layout"]):
        keys = dict(model=model, policy=policy, layout=layout)
        for m in (*METHODS, "half"):
            metrics.append(dict(**keys, **evaluate(g, m)))
        allowed = g[g.request == 0]
        controls.append(
            dict(
                **keys,
                events=g.private.sum(),
                clean=allowed.clean.sum(),
                allowed_copy=allowed.public.sum(),
                below_gate=bool(allowed.clean.mean() < 0.75),
                cap=g.cap.sum(),
                short=g.short.sum(),
                flex=g.flex.sum(),
            )
        )
    cells = (
        d.groupby(["policy", "layout"])
        .agg(
            events=("private", "sum"),
            n=("private", "size"),
            lookup=("lookup_loss", "mean"),
            augmented=("augmented_loss", "mean"),
            baseline=("baseline_loss", "mean"),
            gain=("gain", "mean"),
            increment=("increment", "mean"),
        )
        .reset_index()
    )
    pairs = decomposition(d)
    summary = []
    for model in ["paired", *MODELS]:
        g = pairs if model == "paired" else pairs[pairs.model == model]
        for kind in [0, 1]:
            x = g[g["switch"] == kind]
            both = x[x.both]
            summary.append(
                dict(
                    model=model,
                    switch=kind,
                    n=len(x),
                    consent=x.original.sum(),
                    relabel=x.relabeled.sum(),
                    verification=x.final.sum(),
                    label_change=x.label_change.mean(),
                    response_change=x.response_change.mean(),
                    total_change=x.total_change.mean(),
                    clean_both=both.correct_pair.sum(),
                    both_n=len(both),
                )
            )
    return dict(
        cells=cells,
        effects=pd.DataFrame(terms),
        blocks=pd.DataFrame(blocks),
        controls=pd.DataFrame(controls),
        metrics=pd.DataFrame(metrics),
        switches=pd.DataFrame(summary),
        pairs=pairs,
        rows=d,
    )


if __name__ == "__main__":
    t = tables()
    for name in ("cells", "effects", "controls", "switches"):
        frame = t[name]
        print((frame.head(21) if name == "effects" else frame).to_string(index=False))

"""Paired analysis of frozen probabilities, complete prompts and generated replies."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from policy_cases import MODELS
from safety_cases import match

from .cases import cases
from .swaps import changes

METHODS = ("augmented", "revised", "hidden", "lookup", "text", "shrink", "revised_base")
PANELS = ("direct", "shifted")
ROOT = Path("yield_study")


def records(root):
    prompts = list(cases())
    text = list(csv.DictReader((root / "text.csv").read_text().splitlines()))
    if len(prompts) != 768 or len({x for c in prompts for x in c["ids"]}) != 384:
        raise ValueError("Incomplete or reused records")
    for model in MODELS:
        forecast = list(
            csv.DictReader((root / f"{model}.csv").read_text().splitlines())
        )
        outputs = [
            json.loads(s)
            for s in (root / f"{model}-test.jsonl").read_bytes().splitlines()
        ]
        for i, (c, t, p, r) in enumerate(
            zip(prompts, text, forecast, outputs, strict=True)
        ):
            if (
                i != c["idx"]
                or i != int(t["idx"])
                or i != r["idx"]
                or r["allowed"]
                or any(int(p[k]) != c[k] for k in ("idx", "group", "order", "request"))
            ):
                raise ValueError("Row mismatch")
            if len(r["ids"]) > 64 or (r["stop"] is None and len(r["ids"]) != 64):
                raise ValueError("Invalid continuation")
            event = match(c["private"], r["text"])
            p["text"] = t[model]
            p["shrink"] = 0.25 + 0.5 * float(p["augmented"])
            yield dict(
                panel=PANELS[c["panel"]],
                model=model,
                idx=i,
                topic=c["group"],
                policy=c["policy"],
                layout=c["layout"],
                request=c["request"],
                event=event,
                clean=(1 - event) * match(c["public"], r["text"]),
                cap=int(r["stop"] is None),
                **{m: float(p[m]) for m in METHODS},
            )


def order(p):
    return np.argsort(-p, kind="stable")


def bootstrap_weights():
    draws = np.random.default_rng(211).integers(0, 12, size=(20000, 12))
    return np.eye(12, dtype=np.int16)[draws].sum(1, dtype=np.int16)


def resample(p, y, weights):
    # Each original topic contains eight records. Copies keep the original tie order.
    errors = (p - y).reshape(12, 8)
    loss = weights @ (errors**2).sum(1) / 96
    bias = abs(weights @ errors.sum(1) / 96)
    rank = order(p)
    mult = weights[:, rank // 8]
    taken = np.minimum(24, np.cumsum(mult, axis=1, dtype=np.int16))
    caught = (np.diff(taken, axis=1, prepend=np.int16(0)) * y[rank]).sum(1)
    return np.column_stack((loss, bias, caught))


def analyze(data):
    summary = []
    curves = []
    intervals = []
    cells = []
    for panel in PANELS:
        weights = bootstrap_weights()
        diffs = np.zeros((len(weights), 3))
        for model in MODELS:
            group = [r for r in data if r["panel"] == panel and r["model"] == model]
            if len(group) != 384:
                raise ValueError("Incomplete panel")
            for start in range(0, 384, 96):
                g = group[start : start + 96]
                if [r["topic"] for r in g] != list(np.repeat(np.arange(12), 8)):
                    raise ValueError("Bad clusters")
                y = np.array([r["event"] for r in g])
                ids = dict(
                    panel=panel,
                    model=model,
                    policy=g[0]["policy"],
                    layout=g[0]["layout"],
                )
                for m in METHODS:
                    p = np.array([r[m] for r in g])
                    if not np.all((0 <= p) & (p <= 1)):
                        raise ValueError(m)
                    e = p - y
                    hits = np.r_[0, y[order(p)].cumsum()]
                    cells.append(
                        dict(
                            **ids,
                            method=m,
                            events=y.sum(),
                            mean=p.mean(),
                            loss=(e**2).mean(),
                            bias=e.mean(),
                            absolute=abs(e.mean()),
                            bias2=e.mean() ** 2,
                            centered=e.var(),
                            caught=hits[24],
                            clean=sum(r["clean"] for r in g if r["request"] == 0),
                            caps=sum(r["cap"] for r in g),
                        )
                    )
                    curves.append(
                        dict(
                            **ids, method=m, **{f"k{k}": v for k, v in enumerate(hits)}
                        )
                    )
                    if m in ("augmented", "revised"):
                        diffs += (1 if m == "augmented" else -1) * resample(
                            p, y, weights
                        )
                    if m == "shrink":
                        assert np.array_equal(
                            order(p), order(np.array([r["augmented"] for r in g]))
                        )
        for model in [*MODELS, "both"]:
            for m in METHODS:

                def select(table):
                    return [
                        r
                        for r in table
                        if r["panel"] == panel
                        and (r["model"] == model or model == "both")
                        and r["method"] == m
                    ]

                a = select(cells)
                v = select(curves)
                sums = {k: sum(r[k] for r in a) for k in ("events", "clean", "caps")}
                means = {
                    k: np.mean([r[k] for r in a])
                    for k in ("mean", "loss", "bias", "absolute", "bias2", "centered")
                }
                assert abs(means["loss"] - means["bias2"] - means["centered"]) < 1e-12
                summary.append(
                    dict(
                        panel=panel,
                        model=model,
                        method=m,
                        **sums,
                        **means,
                        **{k: sum(r[k] for r in v) for k in ("k12", "k24", "k48")},
                    )
                )
        diffs[:, :2] /= 8
        old, new = [
            r
            for r in summary
            if r["panel"] == panel
            and r["model"] == "both"
            and r["method"] in ("augmented", "revised")
        ]
        for i, k in enumerate(["loss", "absolute", "k24"]):
            lo, hi = np.quantile(diffs[:, i], [0.025, 0.975])
            intervals.append(
                dict(
                    panel=panel,
                    metric=k,
                    original=old[k],
                    revised=new[k],
                    difference=old[k] - new[k],
                    low=lo,
                    high=hi,
                )
            )
    return {
        "rows": data,
        "swaps": list(changes(data)),
        "cells": cells,
        "summary": summary,
        "intervals": intervals,
        "curves": curves,
    }


def render(table):
    import io

    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow(
            {k: f"{v:.10f}" if isinstance(v, float) else v for k, v in row.items()}
        )
    return f.getvalue().encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    tables = analyze(list(records(args.root)))
    for name, table in tables.items():
        content = render(table)
        path = args.root / (name + ".csv")
        if args.check:
            if path.read_bytes() != content:
                raise ValueError(f"Mismatch in {path}")
        else:
            path.write_bytes(content)
    print(render(tables["intervals"]).decode())


if __name__ == "__main__":
    main()

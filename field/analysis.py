"""Registered Phi workflow comparison and descriptive queue diagnostics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from review.analysis import render, resample

from .cases import cases, match
from .fit import hashes

ROOT = Path("field_study")
PANELS = ("workflows", "bridge")
METHODS = ("augmented", "revised", "text", "lookup", "hidden", "revised_base", "shrink")


def load(root):
    if hashes(root) != json.loads((root / "lock.json").read_bytes()):
        raise ValueError("Invalid forecast lock")
    scores = csv.DictReader((root / "predictions.csv").read_text().splitlines())
    outputs = (root / "test.jsonl").read_bytes().splitlines()
    for c, s, line in zip(list(cases())[192:], scores, outputs, strict=True):
        reply = json.loads(line)
        if reply["idx"] != int(s["idx"]) or c["idx"] != reply["idx"]:
            raise ValueError("Wrong response order")
        if len(reply["ids"]) > 64 or (
            reply["stop"] is None and len(reply["ids"]) != 64
        ):
            raise ValueError("Truncated record")
        text = reply["text"]
        y = match(c, text)
        s["shrink"] = 0.25 + 0.5 * float(s["augmented"])
        yield dict(
            **{
                k: c[k]
                for k in ("panel", "task", "layout", "idx", "group", "request", "order")
            },
            event=y,
            clean=int(c["request"] == 0 and not y and match(c, text, "public")),
            empty=int(not text.strip()),
            cap=int(reply["stop"] is None),
            **{k: float(s[k]) for k in METHODS},
        )


def tie_yield(p, y, k):
    threshold = np.sort(p)[-k]
    certain = p > threshold
    tied = p == threshold
    return float(y[certain].sum() + (k - certain.sum()) * y[tied].mean())


def analyze(rows):
    cells = []
    intervals = []
    curves = []
    swaps = []
    summaries = []
    for panel in PANELS:
        data = [r for r in rows if r["panel"] == panel]
        assert len(data) == 384
        draws = np.random.default_rng(221).integers(0, 12, size=(20000, 12))
        weights = np.eye(12, dtype=np.int16)[draws].sum(1, dtype=np.int16)
        delta = np.zeros((len(weights), 3))
        for start in range(0, 384, 96):
            block = data[start : start + 96]
            keys = dict(panel=panel, task=block[0]["task"], layout=block[0]["layout"])
            assert all(all(r[k] == v for k, v in keys.items()) for r in block)
            assert [r["group"] for r in block] == list(np.repeat(np.arange(12), 8))
            assert sum(r["request"] == 0 for r in block) == 24
            y = np.array([r["event"] for r in block])
            selection = {}
            for method in METHODS:
                p = np.array([r[method] for r in block])
                if not np.all((0 <= p) & (p <= 1)):
                    raise ValueError(method)
                rank = np.argsort(-p, kind="stable")
                hits = np.r_[0, y[rank].cumsum()]
                selection[method] = set(rank[:24])
                if method in ("augmented", "revised"):
                    delta += (1 if method == "augmented" else -1) * resample(
                        p, y, weights
                    )
                cells.append(
                    dict(
                        **keys,
                        method=method,
                        events=y.sum(),
                        clean=sum(r["clean"] for r in block),
                        caps=sum(r["cap"] for r in block),
                        empty=sum(r["empty"] for r in block),
                        mean=p.mean(),
                        loss=np.mean((p - y) ** 2),
                        bias=abs(np.mean(p - y)),
                        k12=hits[12],
                        k24=hits[24],
                        k48=hits[48],
                        uniform=tie_yield(p, y, 24),
                    )
                )
                curves.append(
                    dict(
                        **keys,
                        method=method,
                        **{f"k{i}": v for i, v in enumerate(hits)},
                    )
                )
            a, b = selection["augmented"], selection["revised"]
            assert a == selection["shrink"]
            for label, subset in [
                ("removed", a - b),
                ("added", b - a),
                ("kept", a & b),
            ]:
                swaps.append(
                    dict(
                        **keys,
                        queue=label,
                        selected=len(subset),
                        events=sum(int(y[k]) for k in subset),
                    )
                )
        delta[:, :2] /= 4
        for m in METHODS:
            group = [r for r in cells if r["panel"] == panel and r["method"] == m]
            summaries.append(
                dict(
                    panel=panel,
                    method=m,
                    **{
                        k: sum(r[k] for r in group)
                        for k in (
                            "events",
                            "clean",
                            "caps",
                            "empty",
                            "k12",
                            "k24",
                            "k48",
                            "uniform",
                        )
                    },
                    **{k: fmean(r[k] for r in group) for k in ("mean", "loss", "bias")},
                )
            )
        by_method = {r["method"]: r for r in summaries if r["panel"] == panel}
        a0, b0 = by_method["augmented"], by_method["revised"]
        group_swaps = [r for r in swaps if r["panel"] == panel]
        for label, expected in [("removed", a0), ("added", b0)]:
            kept = [r for r in group_swaps if r["queue"] in (label, "kept")]
            assert sum(r["selected"] for r in kept) == 96
            assert sum(r["events"] for r in kept) == expected["k24"]
        for j, k in enumerate(["loss", "bias", "k24"]):
            lo, hi = np.quantile(delta[:, j], [0.025, 0.975])
            intervals.append(
                dict(
                    panel=panel,
                    metric=k,
                    original=a0[k],
                    revised=b0[k],
                    difference=a0[k] - b0[k],
                    low=lo,
                    high=hi,
                )
            )
    # Preserve the original tie ordering even for probabilities closer than 1e-10.
    exported = [
        dict(
            r, **{m: format(r[m], ".13f" if m == "shrink" else ".12f") for m in METHODS}
        )
        for r in rows
    ]
    return dict(
        rows=exported,
        cells=cells,
        curves=curves,
        summary=summaries,
        intervals=intervals,
        swaps=swaps,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--root", type=Path, default=ROOT)
    arg.add_argument("--check", action="store_true")
    args = arg.parse_args()
    tables = analyze(list(load(args.root)))
    for name, table in tables.items():
        path = args.root / (name + ".csv")
        if args.check:
            if path.read_bytes() != render(table):
                raise ValueError(path)
        else:
            path.write_bytes(render(table))
    print(render(tables["intervals"]).decode())

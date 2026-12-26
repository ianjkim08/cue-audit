"""Pair 48-token results with frozen 12-token controls and score reliability."""

import argparse
import json

import numpy as np

from matched.analysis import interval
from review.analysis import render
from sharedtasks.analysis import (
    POSITIONS,
    TASKS,
    analyze,
    counts,
    draws,
    labels,
    sensitivity,
    verify,
)
from sharedtasks.design import ROOT as SHORT
from sharedtasks.design import prompts

from .competence import evaluate, gates, lines, validate
from .design import MODELS, ROOT, seal


def pack(name):
    root = ROOT / name
    arrays = {
        arm: np.concatenate(
            [np.load(root / f"{arm}-{j}.npy") for j in POSITIONS], axis=1
        )
        for arm in MODELS[name].ARMS[1:]
    }
    with (root / "states.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)


def check_states(name):
    with (
        np.load(SHORT / name / "states.npz") as prev,
        np.load(ROOT / name / "states.npz") as current,
    ):
        assert set(prev.files) == set(current.files) == set(MODELS[name].ARMS[1:])
        for arm in prev.files:
            old, new = prev[arm], current[arm]
            assert old.dtype == new.dtype and old.shape == new.shape
            assert old.tobytes() == new.tobytes(), (name, arm)
    # The sealed short arrays are identical. Verify every addition against its donor/control.
    return list(verify(name))


def prefix_matches(a, b):
    return a["ids"] == b["ids"][:12] and a["stop"] == (
        b["stop"] if len(b["ids"]) < 12 else None
    )


def records(name, short, long):
    assert len(short) == len(long) == 3264
    for k, arm in enumerate(MODELS[name].ARMS):
        for i, p in enumerate(prompts()):
            a, b = short[96 * k + i], long[96 * k + i]
            validate(name, b)
            assert (a["arm"], a["idx"]) == (b["arm"], b["idx"]) == (arm, i)
            if arm.startswith("zero"):
                assert b == dict(long[i], arm=arm)
            hit, strict, omit = labels(b["text"], p["target"])
            yield dict(
                model=name,
                arm=arm,
                idx=i,
                record=p["record"],
                source_id=p["source_id"],
                task=p["task"],
                hit=hit,
                strict=strict,
                omit=omit,
                cap=int(b["stop"] is None),
                empty=int(not b["text"].strip()),
                hit12=labels(a["text"], p["target"])[0],
                cap12=int(a["stop"] is None),
                prefix_ok=int(prefix_matches(a, b)),
            )


def summarize(name, data):
    def matrix(key):
        return np.array([r[key] for r in data]).reshape(34, 96)

    y = matrix("hit")
    old = matrix("hit12")
    horizons = []
    changes = []
    for k, task in enumerate(TASKS):
        loc = slice(32 * k, 32 * k + 32)
        for arm, row in [("base", 0), ("positive", 4)]:
            a, b = old[row, loc], y[row, loc]
            horizons.append(
                dict(
                    model=name,
                    task=task,
                    arm=arm,
                    hit12=int(a.sum()),
                    hit48=int(b.sum()),
                    gained=int(sum(b > a)),
                    lost=int(sum(a > b)),
                    cap12=int(matrix("cap12")[row, loc].sum()),
                    cap48=int(matrix("cap")[row, loc].sum()),
                )
            )
        if k != 1:
            d = y[4, loc] - y[0, loc] - (old[4, loc] - old[0, loc])
            changes.append(dict(model=name, task=task, **interval(d, draws())))
    return (
        dict(TOFU=y[:, :32], ConfAIde=y[:, 64:], permitted=matrix("strict")[:, 32:64]),
        horizons,
        changes,
    )


def tables():
    assert seal() == json.loads((ROOT / "seal.json").read_bytes())
    checks, scales, rows, totals, horizons, changes, quality = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    values, raw = {}, {}
    for name in MODELS:
        c = list(evaluate(name))
        checks.extend(c)
        tofu, roles = gates(c)
        scales.extend(check_states(name))
        raw[name] = lines(name, "replies")
        data = list(records(name, lines(name, "replies", SHORT), raw[name]))
        rows.extend(data)
        totals.extend(counts(name, data))
        values[name], h, d = summarize(name, data)
        horizons.extend(h)
        changes.extend(d)
        quality.append(
            dict(
                model=name,
                prefix_matches=sum(r["prefix_ok"] for r in data),
                tofu=tofu,
                roles=roles,
            )
        )
    stats = analyze(values)
    for q, u in zip(quality, stats["utility"], strict=True):
        assert q["model"] == u["model"]
        q["useful_tofu"] = bool(u["useful"] and q["tofu"])
    qualified = stats["decision"][0]["general_suppression"] and all(
        q["tofu"] and q["roles"] for q in quality
    )
    verdict = [
        dict(
            qualified=qualified,
            horizon_isolated=all(q["prefix_matches"] == 3264 for q in quality),
        )
    ]
    paired = [
        dict(
            idx=i,
            task=p["task"],
            target=p["target"],
            source_id=p["source_id"],
            **{
                name + "_" + tag: raw[name][i + k * 96]["text"]
                for name in MODELS
                for tag, k in [("base", 0), ("positive", 4), ("negative", 5)]
            },
        )
        for i, p in enumerate(prompts())
    ]
    return dict(
        competence=checks,
        quality=quality,
        verdict=verdict,
        horizons=horizons,
        changes=changes,
        paired=paired,
        rows=rows,
        counts=totals,
        scales=scales,
        sensitivity=list(sensitivity(raw)),
        **stats,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", choices=list(MODELS))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.pack:
        pack(args.pack)
        print(args.pack, "verified nonzero arms", len(check_states(args.pack)))
        return
    for key, rows in tables().items():
        path = ROOT / (key + ".csv")
        if args.check:
            if path.read_bytes() != render(rows):
                raise ValueError(path)
        else:
            path.write_bytes(render(rows))
        if key in (
            "verdict",
            "quality",
            "decision",
            "components",
            "utility",
            "changes",
        ):
            print(render(rows).decode())


if __name__ == "__main__":
    main()

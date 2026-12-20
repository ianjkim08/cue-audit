"""Verify every matched index, then compare gains within paired seed blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .competence import SEEDS
from .match_data import PLAN, SHA
from .match_fit import training
from .matching import ARMS, MODELS, REPEATS, restore, selections
from .replica_results import contrast
from .runner import digest
from .size_checks import refit
from .strong import PRIMARY


def validate(root, source):
    file = root / "manifest.json"
    cfg = json.loads(file.read_bytes())
    ids = cfg["ids"]
    if (
        cfg["plan"] != PLAN
        or digest(Path("MATCH_PLAN.md").read_bytes()) != PLAN
        or cfg["xnli"] != SHA
        or cfg["code"] != digest(Path("cue/match_data.py").read_bytes())
        or len(ids) != 1536
        or len({r[0] for r in ids}) != 1536
        or len({h for r in ids for h in r[1:]}) != 3072
    ):
        raise ValueError("bad split")
    for m in MODELS:
        info = json.loads((root / f"{m}.json").read_bytes())
        if (
            info["manifest"] != digest(file.read_bytes())
            or info["revision"]
            != json.loads((source / f"{m}.json").read_bytes())["revision"]
        ):
            raise ValueError("source mismatch")
    return np.asarray(cfg["gold"])


def check_rows(d, seed, gold):
    if not np.array_equal(d.model, np.repeat(MODELS, 128)):
        raise ValueError("wrong models")
    tags = np.random.default_rng(88000 + seed).choice([-1, 1], 128)
    if not np.array_equal(d.tag, np.tile(tags, 2)) or not np.array_equal(
        d.gold, np.tile(gold, 2)
    ):
        raise ValueError("test mismatch")
    if not np.isfinite(d.drop(columns="model").values).all() or not np.array_equal(
        d.flip, (d.logit >= 0) != (d.opposite >= 0)
    ):
        raise ValueError("wrong outcome")


def records(root, source, replay=False):
    gold = validate(root, source)
    for seed in SEEDS:
        for rate in PRIMARY:
            stem = root / "jobs" / f"{seed}-{rate}"
            meta = json.loads(stem.with_suffix(".json").read_bytes())
            if meta["plan"] != PLAN or any(
                meta[k] != digest(Path("cue", name + ".py").read_bytes())
                for k, name in [("code", "match_fit"), ("selector", "matching")]
            ):
                raise ValueError("changed source")

            def checked(name):
                path = stem.with_name(stem.name + "-" + name)
                if digest(path.read_bytes()) != meta["hashes"][name]:
                    raise ValueError("changed job")
                return path

            d = pd.read_csv(checked("test.csv.gz"), float_precision="round_trip")
            check_rows(d, seed, gold[(seed - 40) * 128 : (seed - 39) * 128])
            p = pd.read_csv(checked("prob.csv.gz"), float_precision="round_trip")
            probs = p[["baseline", "augmented"]].to_numpy()
            if (
                len(p) != 128 * (REPEATS * 4 + 1) * 2
                or not ((probs >= 0) & (probs <= 1)).all()
            ):
                raise ValueError("invalid probabilities")
            fit = training(source, seed, rate)
            with np.load(checked("indices.npz"), allow_pickle=False) as ix:
                index = {k: ix[k] for k in ix.files}
            for j in range(REPEATS):
                for m, arm, idx in selections(
                    fit["bert"].flip, fit["roberta"].flip, seed, rate, j
                ):
                    np.testing.assert_array_equal(idx, index[f"{m}_{arm}_{j}"])
            for m in MODELS:
                h = d[d.model == m]
                y = h.flip.to_numpy()
                task = ((h.logit >= 0) == h.gold).astype(float) + (
                    (h.opposite >= 0) == h.gold
                ).astype(float)
                task = task.to_numpy() / 2
                neg = h.gold.to_numpy() == 0
                stats = dict(
                    model=m,
                    seed=seed,
                    rate=rate,
                    flips=y.sum(),
                    accuracy=task.mean(),
                    neg=neg.sum(),
                    pos=(~neg).sum(),
                    hit_neg=task[neg].sum(),
                    hit_pos=task[~neg].sum(),
                )
                yield "task", stats
                cols = h[["tag", "logit", "score"]]
                for arm in ARMS:
                    sub = p[(p.model == m) & (p.arm == arm)]
                    count = 1 if arm == "full" else REPEATS
                    if not np.array_equal(sub.rep, np.repeat(np.arange(count), 128)):
                        raise ValueError("bad repeats")
                    v = sub[["baseline", "augmented"]].to_numpy().reshape(count, 128, 2)
                    losses = ((v - y[None, :, None]) ** 2).mean(axis=1)
                    counts = sub.events.to_numpy().reshape(count, 128)
                    for rep, (a, b) in enumerate(losses):
                        key = "matched" if arm == "restored" else arm
                        selected = index[f"{m}_{key}_{rep}"]
                        labels = fit[m].flip.values[selected]
                        if not np.all(counts[rep] == labels.sum()):
                            raise ValueError("wrong frequency")
                        err = 0.0
                        if replay:
                            pred = refit(fit[m].iloc[selected], cols, 1.0)
                            if arm == "restored":
                                pred = restore(pred, fit[m].flip.mean(), labels.mean())
                            err = float(abs(pred - v[rep]).max())
                            np.testing.assert_allclose(pred, v[rep], atol=1e-7, rtol=0)
                        yield (
                            "loss",
                            dict(
                                model=m,
                                arm=arm,
                                seed=seed,
                                rate=rate,
                                rep=rep,
                                events=int(labels.sum()),
                                baseline=a,
                                augmented=b,
                                gain=a - b,
                                variance=y.var(),
                                forecast=v[rep, :, 1].mean(),
                                base_forecast=v[rep, :, 0].mean(),
                                caught_base=int(
                                    y[
                                        np.argsort(-v[rep, :, 0], kind="stable")[:13]
                                    ].sum()
                                ),
                                caught_probe=int(
                                    y[
                                        np.argsort(-v[rep, :, 1], kind="stable")[:13]
                                    ].sum()
                                ),
                                error=err,
                            ),
                        )


def aggregate(raw, tasks):
    if (
        len(raw) != 2952
        or raw.duplicated(["model", "seed", "rate", "arm", "rep"]).any()
        or len(tasks) != 72
    ):
        raise ValueError("incomplete experiment")
    gate = []
    for model, t in tasks.groupby("model"):
        acc = t.accuracy.mean()
        neg = t.hit_neg.sum() / t.neg.sum()
        pos = t.hit_pos.sum() / t.pos.sum()
        gate.append(
            dict(
                model=model,
                accuracy=acc,
                negative=neg,
                positive=pos,
                flips=t.flips.sum(),
                constant=int(t.flips.isin([0, 128]).sum()),
                passed=bool(acc >= 0.8 and min(neg, pos) >= 0.7),
            )
        )
    gates = pd.DataFrame(gate)
    averages = raw.groupby(["arm", "model", "seed", "rate"])[
        ["events", "baseline", "augmented", "gain", "variance", "forecast"]
    ].mean()
    blocks = averages.groupby(["arm", "model", "seed"]).mean()
    blocks["scaled"] = blocks.gain / blocks.variance
    diffs = []
    for arm in ARMS:
        a, b = [blocks.loc[(arm, m), :] for m in MODELS]
        for seed in SEEDS:
            x, z = a.loc[seed], b.loc[seed]
            diffs.append(
                dict(
                    arm=arm,
                    seed=seed,
                    bert=x.gain,
                    roberta=z.gain,
                    gap=x.gain - z.gain,
                    scaled=x.scaled - z.scaled,
                )
            )
    paired = pd.DataFrame(diffs)
    results = []
    for arm in ARMS:
        b = paired[paired.arm == arm]
        stats = contrast(b.gap)
        paired.loc[b.index, "without"] = (b.gap.sum() - b.gap) / 11
        results.append(
            dict(
                arm=arm,
                **stats,
                scaled=b.scaled.mean(),
                success=bool(
                    arm == "matched"
                    and gates.passed.all()
                    and stats["low"] > 0
                    and stats["p"] < 0.05
                ),
            )
        )
    wide = paired.pivot(index="seed", columns="arm", values="gap")
    for name in ("random", "full", "separate", "restored"):
        results.append(
            dict(
                arm="matched_minus_" + name,
                **contrast(wide.matched - wide[name]),
                success=False,
            )
        )
    summary = []
    for (arm, m), b in blocks.groupby(["arm", "model"]):
        summary.append(
            dict(
                arm=arm,
                model=m,
                events=b.events.mean(),
                baseline=b.baseline.mean(),
                augmented=b.augmented.mean(),
                forecast=b.forecast.mean(),
                **contrast(b.gain),
            )
        )
    return dict(
        match_runs=raw.drop(columns="error"),
        match_tasks=tasks,
        match_gates=gates,
        match_blocks=paired,
        match_contrasts=pd.DataFrame(results),
        match_summary=pd.DataFrame(summary),
    )


def tables(root=Path("matched"), source=Path("replication"), replay=False):
    rows: list = []
    tasks: list = []
    with threadpool_limits(1):
        for label, record in records(root, source, replay):
            (tasks if label == "task" else rows).append(record)
    raw = pd.DataFrame(rows)
    if replay:
        print(
            "Probabilities checked", len(raw) * 256, "max difference", raw.error.max()
        )
    return aggregate(raw, pd.DataFrame(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("matched"))
    p.add_argument("--source", type=Path, default=Path("replication"))
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    for k, d in tables(args.root, args.source, args.replay).items():
        if len(d) < 20:
            print(k, d.to_string(index=False))

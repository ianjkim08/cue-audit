"""Fit the crossed comparison. Commit every forecast before revealing either destination."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .competence import SEEDS
from .replica_data import PLAN
from .runner import atomic, digest, dump
from .size_fit import GRID, pack, start
from .strong import (
    PRIMARY,
    get_state,
    predictions,
    present,
    reveal,
    train_decoder,
    train_head,
    verify_source,
)


def load(cache, meta, label):
    record = json.loads((meta / f"{label}.json").read_bytes())
    path = cache / f"{label}.npz"
    if digest(path.read_bytes()) != record["sha"]:
        raise ValueError("inconsistent cache")
    with np.load(path, allow_pickle=False) as data:
        return data["h"], data["base"], data["y"]


def part(data, i, j):
    h, x, y = data
    return h[:, i:j], x[:, i:j], y[i:j]


def observe(data, apply, decoders, seed):
    x, b, _ = data
    t = np.random.default_rng(seed + 47000).choice([-1, 1], 108)
    idx = ((t + 1) // 2, np.arange(len(t)))
    h, z = apply(x[idx], b[idx])
    probe, shuffled, v = decoders
    return pd.DataFrame(
        dict(
            tag=t,
            logit=z,
            original=b[idx].astype(float),
            score=t * probe.decision_function(h),
            shuffle=t * shuffled.decision_function(h),
            random=t * (h @ v),
        )
    )


def forecast(fit, held, seed):
    if len(fit) != 1024 or len(held) != 252:
        raise ValueError("incomplete design")
    allowed = held[["tag", "logit", "original", "score", "shuffle", "random"]]
    return pd.concat(
        [
            pd.DataFrame(dict(n=n, **predictions(fit.iloc[:n], allowed, seed)))
            for n in GRID
        ],
        ignore_index=True,
    )


def job(old, extra, sick, gate, seed, rate, name, curve, output):
    started = time.perf_counter()
    apply, _ = train_head(old, seed, rate)
    _, g = apply(*gate[:2])
    decoders = train_decoder(old, apply, seed)
    first = present(old, apply, decoders, seed, "fit")
    reveal(old, apply, first, 224)
    extended = start(extra, apply, decoders, seed)
    add = extended.iloc[:896].copy()
    reveal(extra, apply, add, 0)
    fit = pd.concat([first.drop(columns="role"), add], ignore_index=True)
    m = extended.iloc[896:].reset_index(drop=True)
    s = observe(sick, apply, decoders, seed)
    pred = forecast(fit, pd.concat([m, s], ignore_index=True), seed)
    stem = f"{name}-{seed}-{rate}"
    raw = pack(pred)
    atomic(output / f"{stem}-pred.csv.gz", raw)
    reveal(extra, apply, m, 896)
    reveal(sick, apply, s, 0)
    rows = pd.concat([fit, m, s], ignore_index=True)
    previous = pd.read_csv(
        curve / f"{seed}-{rate}-rows.csv.gz", float_precision="round_trip"
    )
    np.testing.assert_array_equal(
        rows.iloc[:1168][["gold", "tag"]], previous[["gold", "tag"]]
    )
    if name == "roberta":
        np.testing.assert_array_equal(rows.iloc[:1168], previous[rows.columns])
        archived = pd.read_csv(
            curve / f"{seed}-{rate}-forecasts.csv.gz", float_precision="round_trip"
        )
        np.testing.assert_allclose(
            pred.loc[np.arange(len(pred)) % 252 < 144],
            archived[pred.columns],
            atol=1e-10,
            rtol=0,
        )
    records = pack(rows)
    atomic(output / f"{stem}-rows.csv.gz", records)
    atomic(
        output / f"{stem}.json",
        dump(
            dict(
                plan=PLAN,
                code=digest(Path(__file__).read_bytes()),
                pred=digest(raw),
                rows=digest(records),
                gate=g.tolist(),
                seconds=time.perf_counter() - started,
            )
        ),
    )


def run(args):
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    origin, key, _ = verify_source(args.source)
    args.output.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        for model in args.models:
            cfg = json.loads((args.root / f"{model}.json").read_bytes())
            if (
                cfg["plan"] != PLAN
                or digest(Path("REPLICATION_PLAN.md").read_bytes()) != PLAN
            ):
                raise ValueError("plan mismatch")
            target = load(args.cache, args.root, model + "-sick")
            gate = (
                load(args.cache, args.root, "bert-gate")
                if model == "bert"
                else get_state(origin, key, args.states, "gate")
            )
            for seed in args.seeds:
                if model == "bert":
                    data = load(args.cache, args.root, f"bert-{seed}")
                    old = part(data, 0, 352)
                    extra = part(data, 352, 1392)
                else:
                    old = get_state(origin, key, args.states, seed)
                    extra = load(args.extra, args.curve, str(seed))
                sick = part(target, (seed - 40) * 108, (seed - 39) * 108)
                for rate in PRIMARY:
                    job(
                        old,
                        extra,
                        sick,
                        gate,
                        seed,
                        rate,
                        model,
                        args.curve,
                        args.output,
                    )
                print(model, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("replication"))
    p.add_argument("--source", type=Path, default=Path("competent"))
    p.add_argument("--curve", type=Path, default=Path("curve"))
    p.add_argument("--output", type=Path, default=Path("replication/jobs"))
    for k in ("states", "cache", "extra"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--models", nargs="+", choices=["bert", "roberta"], default=["bert", "roberta"]
    )
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    run(p.parse_args())

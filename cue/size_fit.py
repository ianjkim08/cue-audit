"""Reconstruct each task model once and vary only its forecast fit set."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .competence import SEEDS
from .runner import atomic, digest, dump
from .strong import (
    BORDERS,
    PRIMARY,
    get_state,
    predictions,
    present,
    reveal,
    train_decoder,
    train_head,
    unique,
    verify_source,
)

PLAN = "14efb8cb48dbdef9da9d2d37777170e7e5aeaf3a8845e006c910765fc579c702"
GRID = (128, 256, 512, 1024)


def pack(df):
    return gzip.compress(df.to_csv(index=False, lineterminator="\n").encode(), mtime=0)


def start(extra, apply, decoders, seed):
    x, b, _ = extra
    t = np.random.default_rng(seed + 31000).choice([-1, 1], 1040)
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


def fit_curve(fit, test, seed):
    if len(fit) != 1024 or len(test) != 144:
        raise ValueError("incomplete block")
    cols = ["tag", "logit", "original", "score", "shuffle", "random"]
    first = test[cols].copy()
    frames = []
    for n in GRID:
        p = predictions(fit.iloc[:n], first, seed)
        frames.append(pd.DataFrame(dict(n=n, **p)))
    return pd.concat(frames, ignore_index=True)


def execute(old, extra, seed, rate, archive, folder):
    apply, _ = train_head(old, seed, rate)
    decoders = train_decoder(old, apply, seed)
    first = present(old, apply, decoders, seed, "fit")
    reveal(old, apply, first, BORDERS[2])
    historic = pd.read_csv(archive, float_precision="round_trip").iloc[:128]
    for col in first.columns.drop("role"):
        np.testing.assert_array_equal(first[col], historic[col])
    fresh = start(extra, apply, decoders, seed)
    add = fresh.iloc[:896].copy()
    reveal(extra, apply, add, 0)
    fit = pd.concat([first.drop(columns="role"), add], ignore_index=True)
    test = fresh.iloc[896:].reset_index(drop=True)
    probs = fit_curve(fit, test, seed)
    files = {}

    def save(label, df):
        name = f"{seed}-{rate}-{label}.csv.gz"
        raw = pack(df)
        atomic(folder / name, raw)
        files[name] = digest(raw)

    save("forecasts", probs)
    reveal(extra, apply, test, 896)
    save("rows", pd.concat([fit, test], ignore_index=True))
    return files


def run(source, states, cache, folder, seeds):
    import torch

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    origin, key, _ = verify_source(source)
    archive = unique(source, "heads")
    folder.mkdir(exist_ok=True, parents=True)
    if digest(Path("SIZE_PLAN.md").read_bytes()) != PLAN:
        raise ValueError("changed plan")
    with threadpool_limits(1):
        for seed in seeds:
            meta = json.loads((cache / f"{seed}.json").read_bytes())
            path = cache / f"{seed}.npz"
            cfg = meta["config"]
            if (
                cfg["plan"] != PLAN
                or cfg["source"] != key
                or cfg["code"] != digest(Path("cue/size_data.py").read_bytes())
                or digest(path.read_bytes()) != meta["sha"]
            ):
                raise ValueError("stale states")
            old = get_state(origin, key, states, seed)
            with np.load(path, allow_pickle=False) as z:
                extra = z["h"], z["base"], z["y"]
            started = time.perf_counter()
            files = {}
            for rate in PRIMARY:
                files.update(
                    execute(
                        old,
                        extra,
                        seed,
                        rate,
                        archive / f"{seed}-{rate}.csv.gz",
                        folder,
                    )
                )
            meta.update(
                files=files,
                fit_code=digest(Path(__file__).read_bytes()),
                fit_seconds=time.perf_counter() - started,
            )
            atomic(folder / f"{seed}.json", dump(meta))
            print(seed, meta["fit_seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("competent"))
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("curve"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    args = p.parse_args()
    run(args.source, args.states, args.cache, args.output, args.seeds)

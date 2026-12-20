"""Control effective training exposure and learn independent log-odds offsets."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .calibration_data import PLAN
from .competence import SEEDS
from .core import linear
from .match_fit import training
from .match_weight import weights
from .matching import MODELS
from .replica_fit import load, part
from .runner import atomic, digest, dump
from .size_fit import pack
from .strong import (
    PRIMARY,
    get_state,
    present,
    reveal,
    train_decoder,
    train_head,
    verify_source,
)
from .transfer import design

LEVELS = (2, 5, 8, 12)
DRAWS = 5


def offset(z, y):
    z, y = np.asarray(z), np.asarray(y)
    if (
        z.shape != (128,)
        or not np.isfinite(z).all()
        or y.shape != z.shape
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("invalid calibration observations")
    return brentq(
        lambda b: float((expit(z + b) - y).sum() + b / 4), -513, 513, xtol=1e-13
    )


def schemes(y, seed, rate):
    all_rows = np.arange(len(y))
    yield "natural", 0, 0, all_rows, np.ones(len(y))
    for pct in LEVELS:
        yield "weighted", pct, 0, all_rows, weights(y, pct / 100)
    for j in range(DRAWS):
        rng = np.random.default_rng([917, seed, rate, j])
        pos = rng.choice(np.flatnonzero(y == 1), 120)
        neg = rng.choice(np.flatnonzero(y == 0), 980)
        for pct in LEVELS:
            ix = np.r_[pos[: 10 * pct], neg[: 1000 - 10 * pct]]
            yield "counts", pct, j, ix, np.ones(1000)


def forecast(fit, start, calibration, seed, rate):
    if len(fit) != 1024 or len(start) != 208:
        raise ValueError("wrong roles")

    def arrays(d):
        return design(d.logit.to_numpy(), d.tag.to_numpy(), d.score.to_numpy())[1]

    x, z = arrays(fit), arrays(start)
    y = fit.flip.to_numpy()
    logits = []
    records = []
    predictions = []
    for arm, t, j, ix, w in schemes(y, seed, rate):
        scale = StandardScaler().fit(x[ix], sample_weight=w)
        a, b = scale.transform(x[ix]), scale.transform(z)
        raw = np.column_stack(
            [
                linear()
                .fit(a[:, :n], y[ix], sample_weight=w)
                .decision_function(b[:, :n])
                for n in (14, 15)
            ]
        )
        shifts = np.array([offset(col, calibration) for col in raw[:128].T])
        logits.append(raw)
        predictions.append(
            np.column_stack([expit(raw[128:]), expit(raw[128:] + shifts)])
        )
        records.append(
            dict(
                arm=arm,
                pct=t,
                draw=j,
                frequency=float(w @ y[ix] / w.sum()),
                unique_events=len(np.unique(ix[y[ix] == 1])),
                unique_rows=len(np.unique(ix)),
                shift=shifts.tolist(),
            )
        )
    return np.stack(logits), np.stack(predictions), records


def first(data, apply, probe, seed):
    t = np.random.default_rng(97000 + seed).choice([-1, 1], 208)
    ix = ((t + 1) // 2, np.arange(len(t)))
    h, a = apply(data[0][ix], data[1][ix])
    return pd.DataFrame(
        dict(
            tag=t,
            logit=a,
            score=t * probe.decision_function(h),
            original=data[1][ix].astype(float),
        )
    )


def job(old, target, fit, seed, rate, model, folder):
    from io import BytesIO

    started = time.perf_counter()
    apply, _ = train_head(old, seed, rate)
    dec = train_decoder(old, apply, seed)
    check = present(old, apply, dec, seed, "fit")
    reveal(old, apply, check, 224)
    fields = ["score", "logit", "tag", "flip", "opposite", "gold"]
    np.testing.assert_array_equal(check[fields], fit.iloc[:128][fields])
    start = first(target, apply, dec[0], seed)
    cal = start.iloc[:128].copy()
    reveal(target, apply, cal, 0)
    logit, prob, records = forecast(
        fit, start[["logit", "tag", "score"]], cal.flip.to_numpy(), seed, rate
    )
    stem = f"{model}-{seed}-{rate}"
    buf = BytesIO()
    np.savez_compressed(buf, logits=logit, prob=prob)
    raw = buf.getvalue()
    atomic(folder / f"{stem}.npz", raw)
    test = start.iloc[128:].copy()
    reveal(target, apply, test, 128)
    rows = pack(pd.concat([cal, test], ignore_index=True))
    atomic(folder / f"{stem}.csv.gz", rows)
    atomic(
        folder / f"{stem}.json",
        dump(
            dict(
                plan=PLAN,
                code=digest(Path(__file__).read_bytes()),
                rows=digest(rows),
                pred=digest(raw),
                records=records,
                seconds=time.perf_counter() - started,
            )
        ),
    )


def run(args):
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(Path("CALIBRATION_PLAN.md").read_bytes()) != PLAN:
        raise ValueError("plan mismatch")
    origin, key, _ = verify_source(args.source)
    dest = args.output or args.root / "jobs"
    dest.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        for model in args.models:
            target = load(args.cache, args.root, model)
            for seed in args.seeds:
                old = (
                    part(load(args.previous, args.replication, f"bert-{seed}"), 0, 352)
                    if model == "bert"
                    else get_state(origin, key, args.states, seed)
                )
                new = part(target, (seed - 40) * 208, (seed - 39) * 208)
                for rate in PRIMARY:
                    fit = training(args.replication, seed, rate)[model]
                    job(old, new, fit, seed, rate, model, dest)
                print(model, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("states", "previous", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path("competent"))
    p.add_argument("--replication", type=Path, default=Path("replication"))
    p.add_argument("--root", type=Path, default=Path("calibrated"))
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    run(p.parse_args())

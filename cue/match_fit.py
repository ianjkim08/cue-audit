"""Train only on archived SNLI outcomes. Write forecasts before evaluating new opposite states."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .competence import SEEDS
from .forecast import predict
from .match_data import PLAN
from .matching import MODELS, REPEATS, restore, selections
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


def training(source, seed, rate):
    fit = {}
    for name in MODELS:
        stem = source / "jobs" / f"{name}-{seed}-{rate}"
        path = stem.with_name(stem.name + "-rows.csv.gz")
        if (
            digest(path.read_bytes())
            != json.loads(stem.with_suffix(".json").read_bytes())["rows"]
        ):
            raise ValueError("changed training input")
        fit[name] = pd.read_csv(path, nrows=1024, float_precision="round_trip")
    np.testing.assert_array_equal(
        fit["bert"][["tag", "gold"]], fit["roberta"][["tag", "gold"]]
    )
    return fit


def observe(target, apply, probe, seed):
    t = np.random.default_rng(88000 + seed).choice([-1, 1], 128)
    ix = ((t + 1) // 2, np.arange(128))
    h, a = apply(target[0][ix], target[1][ix])
    return pd.DataFrame(
        dict(
            tag=t,
            logit=a,
            score=t * probe.decision_function(h),
            original=target[1][ix].astype(float),
        )
    )


def forecasts(fit, held, seed, rate):
    def features(d):
        return design(d.logit.to_numpy(), d.tag.to_numpy(), d.score.to_numpy())

    tr = {m: features(fit[m]) for m in MODELS}
    te = {m: features(held[m]) for m in MODELS}
    ys = {m: fit[m].flip.to_numpy() for m in MODELS}
    frames = []
    samples = []
    for rep in range(REPEATS):
        for m, arm, ix in selections(ys[MODELS[0]], ys[MODELS[1]], seed, rate, rep):
            y = ys[m][ix]
            p = np.column_stack([predict(x[ix], y, z) for x, z in zip(tr[m], te[m])])
            samples.append(dict(model=m, arm=arm, rep=rep, indices=ix.tolist()))

            def record(label, v):
                frames.append(
                    pd.DataFrame(
                        dict(
                            model=m,
                            arm=label,
                            rep=rep,
                            events=int(y.sum()),
                            baseline=v[:, 0],
                            augmented=v[:, 1],
                        )
                    )
                )

            record(arm, p)
            if arm == "matched":
                record("restored", restore(p, ys[m].mean(), y.mean()))
    return pd.concat(frames, ignore_index=True), samples


def run(args):
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(Path("MATCH_PLAN.md").read_bytes()) != PLAN:
        raise ValueError("plan")
    origin, key, _ = verify_source(args.source)
    targets = {m: load(args.cache, args.root, m) for m in MODELS}
    dest = args.output or args.root / "jobs"
    dest.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        for seed in args.seeds:
            old = {
                "bert": part(
                    load(args.previous, args.replication, f"bert-{seed}"), 0, 352
                ),
                "roberta": get_state(origin, key, args.states, seed),
            }
            targets_seed = {
                m: part(v, (seed - 40) * 128, (seed - 39) * 128)
                for m, v in targets.items()
            }
            for rate in PRIMARY:
                start = time.perf_counter()
                fit = training(args.replication, seed, rate)
                held = {}
                functions = {}
                for m in MODELS:
                    apply, _ = train_head(old[m], seed, rate)
                    dec = train_decoder(old[m], apply, seed)
                    check = present(old[m], apply, dec, seed, "fit")
                    reveal(old[m], apply, check, 224)
                    cols = ["tag", "score", "logit", "opposite", "flip", "gold"]
                    np.testing.assert_array_equal(check[cols], fit[m].iloc[:128][cols])
                    functions[m] = apply
                    held[m] = observe(targets_seed[m], apply, dec[0], seed)
                pred, ix = forecasts(fit, held, seed, rate)
                stem = f"{seed}-{rate}"
                hashes = {}

                def save(label, raw):
                    atomic(dest / f"{stem}-{label}", raw)
                    hashes[label] = digest(raw)

                save("prob.csv.gz", pack(pred))
                save("indices.npz", indices_bytes(ix))
                for m in MODELS:
                    reveal(targets_seed[m], functions[m], held[m], 0)
                    held[m]["model"] = m
                save("test.csv.gz", pack(pd.concat(held.values(), ignore_index=True)))
                atomic(
                    dest / f"{stem}.json",
                    dump(
                        dict(
                            plan=PLAN,
                            code=digest(Path(__file__).read_bytes()),
                            selector=digest(Path("cue/matching.py").read_bytes()),
                            hashes=hashes,
                            seconds=time.perf_counter() - start,
                        )
                    ),
                )
            print(seed, flush=True)


def indices_bytes(ix):
    from io import BytesIO

    buf = BytesIO()
    np.savez_compressed(
        buf,
        **{
            f"{r['model']}_{r['arm']}_{r['rep']}": np.array(
                r["indices"], dtype=np.int16
            )
            for r in ix
        },
    )
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("matched"))
    p.add_argument("--replication", type=Path, default=Path("replication"))
    p.add_argument("--source", type=Path, default=Path("competent"))
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    run(p.parse_args())

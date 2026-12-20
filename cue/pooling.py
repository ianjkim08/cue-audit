"""Exploratory forecast information budget and regularization controls."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .forecast import linear
from .runner import atomic, digest, dump
from .strong import DESTINATIONS, PRIMARY, SEEDS, unique
from .strong_results import validate
from .transfer import design

SIZES = (1, 3, 6, 12)
PENALTIES = (1.0, 0.01)


def indices(seed, size):
    if size not in SIZES or seed not in SEEDS:
        raise ValueError("invalid training pool")
    return [SEEDS[(SEEDS.index(seed) + j) % len(SEEDS)] for j in range(size)]


def xpair(d):
    return design(d.logit.to_numpy(), d.tag.to_numpy(), d.score.to_numpy())


def compare(train, test, c):
    if not (train.role == "fit").all():
        raise ValueError("evaluation row in training")
    y = train.flip.values
    if np.unique(y).size == 1:
        return np.full((len(test), 2), float(y[0]))
    return np.column_stack(
        [
            make_pipeline(StandardScaler(), linear(c)).fit(x, y).predict_proba(v)[:, 1]
            for x, v in zip(xpair(train), xpair(test))
        ]
    )


def location(root):
    heads = unique(root, "heads")
    key = digest(
        (heads / "manifest.json").read_bytes()
        + Path(__file__).read_bytes()
        + Path("POOLING.md").read_bytes()
    )
    return heads, root / ("pool-" + key[:12]), key


def run(root):
    heads, folder, key = location(root)
    folder.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        for rate in PRIMARY:
            path = folder / f"{rate}.csv.gz"
            record = folder / f"{rate}.json"
            if record.exists():
                if digest(path.read_bytes()) != json.loads(record.read_bytes())["sha"]:
                    raise ValueError("corrupt pooled results")
                continue
            start = time.perf_counter()
            frames = {s: pd.read_csv(heads / f"{s}-{rate}.csv.gz") for s in SEEDS}
            outputs = []
            for seed, d in frames.items():
                validate(d, seed)
                test = d[d.role != "fit"].reset_index(drop=True)
                for size in SIZES:
                    train = pd.concat(
                        [frames[i].query("role=='fit'") for i in indices(seed, size)]
                    )
                    for c in PENALTIES:
                        p = compare(train, test[["tag", "logit", "score"]], c)
                        if c == 1 and size == 1:
                            np.testing.assert_allclose(
                                p, test[["baseline", "augmented"]], atol=2e-6
                            )
                        outputs.append(
                            pd.DataFrame(
                                dict(
                                    seed=seed,
                                    rate=rate,
                                    size=size,
                                    c=c,
                                    events=int(train.flip.sum()),
                                    base=p[:, 0],
                                    probe=p[:, 1],
                                )
                            )
                        )
            data = gzip.compress(
                pd.concat(outputs).to_csv(index=False, lineterminator="\n").encode(),
                mtime=0,
            )
            atomic(path, data)
            atomic(
                record,
                dump(
                    dict(key=key, sha=digest(data), seconds=time.perf_counter() - start)
                ),
            )


def scores(root):
    heads, folder, key = location(root)
    rows = []
    for rate in PRIMARY:
        path = folder / f"{rate}.csv.gz"
        record = json.loads((folder / f"{rate}.json").read_bytes())
        if key != record["key"] or digest(path.read_bytes()) != record["sha"]:
            raise ValueError("pool mismatch")
        data = pd.read_csv(path)
        for seed in SEEDS:
            test = (
                pd.read_csv(heads / f"{seed}-{rate}.csv.gz")
                .iloc[128:]
                .reset_index(drop=True)
            )
            for size in SIZES:
                for c in PENALTIES:
                    pred = data[
                        (data.seed == seed) & (data["size"] == size) & (data.c == c)
                    ]
                    if len(pred) != len(test) or not pred.rate.eq(rate).all():
                        raise ValueError("missing or unmatched predictions")
                    if size == 1 and c == 1:
                        np.testing.assert_allclose(
                            pred[["base", "probe"]],
                            test[["baseline", "augmented"]],
                            atol=2e-6,
                        )
                    loss = (
                        test.flip.values[:, None] - pred[["base", "probe"]].values
                    ) ** 2
                    for role in DESTINATIONS:
                        base, probe = loss[test.role.values == role].mean(0)
                        rows.append(
                            dict(
                                seed=seed,
                                rate=rate,
                                blocks=size,
                                c=c,
                                corpus=role,
                                events=pred.events.iloc[0],
                                baseline=base,
                                augmented=probe,
                                gain=base - probe,
                            )
                        )
    raw = pd.DataFrame(rows)
    return raw, raw.groupby(["corpus", "blocks", "c"])[
        ["events", "baseline", "augmented", "gain"]
    ].mean().reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("competent"))
    args = parser.parse_args()
    run(args.root)
    print(scores(args.root)[1].to_string(index=False))

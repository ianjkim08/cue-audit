"""Predict before revealing the second tag. See FORECAST.md for the frozen protocol."""

import argparse
import gzip
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .core import labels, linear, tag, train, unit
from .runner import atomic, digest, dump, identity

HASHES = {
    "mnist": (
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
    "fashion": (
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    ),
}


@lru_cache
def universe():
    a = np.array([p for p in permutations(range(9)) if p[0] < p[-1]], dtype=np.int8)
    np.random.default_rng(2601).shuffle(a)
    assert len(np.unique(a, axis=0)) == 181440
    return a


def encode9(a):
    a = np.vstack((a, a[:, ::-1]))
    edges: np.ndarray = np.zeros((len(a), 9, 9), dtype=np.int8)
    edges[np.arange(len(a))[:, None], a[:, :-1], a[:, 1:]] = 1
    i, j = np.triu_indices(9, 1)
    x = (edges[:, i, j] - edges[:, j, i]).astype(float)
    pos = a.argsort(axis=1)
    gap = pos[:, 1] - pos[:, 0]
    reached = np.zeros_like(a, bool)
    reached[:, 0] = True
    for _ in range(8):
        reached |= (reached[:, None, :] @ edges)[:, 0] > 0
    assert np.array_equal(reached[:, 1], gap > 0)
    return x, (gap > 0).astype(int), abs(gap)


@lru_cache
def images(name, root):
    data = []
    for file, sha in zip(["images-idx3", "labels-idx1"], HASHES[name]):
        raw = (root / f"{name}-t10k-{file}-ubyte.gz").read_bytes()
        if digest(raw) != sha:
            raise ValueError(f"bad checksum {name} {file}")
        data.append(gzip.decompress(raw))
    x = (
        np.frombuffer(data[0], np.uint8, offset=16)
        .reshape(10000, 14, 2, 14, 2)
        .sum((2, 4))
        .reshape(10000, -1)
    )
    y = np.frombuffer(data[1], np.uint8, offset=8)
    _, idx = np.unique(x, axis=0, return_index=True)
    return x[idx] / 1020.0, (y[idx] % 2 if name == "mnist" else y[idx] >= 5).astype(int)


def split(name, seed, root):
    if name == "chain":
        if not 100 <= seed < 120:
            raise ValueError("invalid block")
        a = universe().reshape(-1, 9)[(seed - 100) * 5000 : (seed - 99) * 5000]
        return list(map(encode9, np.split(a, [2500, 3000, 4000])))
    x, y = images(name, root)
    rng = np.random.default_rng(seed)
    ids = [rng.permutation(np.where(y == k)[0]) for k in range(2)]
    if min(map(len, ids)) < 4800:
        raise ValueError("insufficient examples")
    result: list = []
    for start, end in ((0, 2500), (2500, 3000), (3000, 4000), (4000, 4800)):
        ix = rng.permutation(np.concatenate([v[start:end] for v in ids]))
        result.append((x[ix], y[ix], np.zeros(len(ix), int)))
    return result


def present(state, x, t):
    h = tag(x, t)
    for w, b in state[:-1]:
        h = np.tanh(h @ w + b)
    return h, (h @ state[-1][0] + state[-1][1]).ravel()


def features(logit, t, g):
    margin = np.abs(logit)
    hinge = np.maximum(margin[:, None] - np.array([1, 2, 4, 8, 16]), 0)
    match = ((logit >= 0) == (t == 1)).astype(float)
    terms = np.column_stack((margin, hinge))
    distance = np.eye(9)[g]
    return distance, np.column_stack(
        (distance, t, match, terms, terms * match[:, None])
    )


def predict(x, y, test):
    if np.unique(y).size == 1:
        return np.full(len(test), float(y[0]))
    return make_pipeline(StandardScaler(), linear()).fit(x, y).predict_proba(test)[:, 1]


def evaluate(parts, seed, rate, masked):
    tr, cal, fit, test = parts
    states, actual = train(tr, seed, rate, "masked" if masked else "visible", 40)
    state = states[40]
    on = int(not masked)
    c = np.vstack([present(state, cal[0], s * on)[0] for s in (-1, 1)])
    probe = linear().fit(c, labels(c))
    rng = np.random.default_rng(seed + 2000)
    shuffled = linear().fit(c, rng.permutation(labels(c)))
    random = unit(rng.normal(size=c.shape[1]))

    def observe(data, offset):
        x, y, g = data
        t = np.random.default_rng(seed + offset).choice([-1, 1], len(x))
        h, a = present(state, x, t * on)
        distance, base = features(a, t, g)
        score = t * probe.decision_function(h)
        designs = dict(
            distance=distance,
            baseline=base,
            augmented=np.column_stack((base, score)),
            shuffle=np.column_stack((base, t * shuffled.decision_function(h))),
            random=np.column_stack((base, t * (h @ random))),
        )
        return designs, t, a, score

    first, t0, a0, _ = observe(fit, 4000)
    _, z0 = present(state, fit[0], -t0 * on)
    outcome = (a0 >= 0) != (z0 >= 0)
    next_x, t, a, score = observe(test, 5000)
    preds = {k: predict(first[k], outcome, x) for k, x in next_x.items()}
    assert np.isfinite(list(preds.values())).all()
    # First access to the held-out counterfactual comes after every forecast.
    _, z = present(state, test[0], -t * on)
    result = pd.DataFrame(
        dict(
            tag=t,
            logit=a,
            confidence=expit(abs(a)),
            gap=test[2],
            score=score,
            **preds,
            flip=((a >= 0) != (z >= 0)).astype(int),
            correct=((a >= 0) == test[1]).astype(int),
            decoded=((score * t >= 0) == (t == 1)).astype(int),
        )
    )
    return result, actual


def tasks(dataset):
    if dataset == "chain":
        return [(s, r, False) for s in range(100, 120) for r in (0.9, 0.75, 0.99)]
    return [(s, 0.9, m) for s in range(100, 110) for m in [False, True]]


def worker(args):
    name, seed, rate, mask, root, folder, key = args
    stem = f"{seed}-{rate}-{int(mask)}"
    dest = folder / (stem + ".csv.gz")
    record = folder / (stem + ".json")
    if record.exists():
        meta = json.loads(record.read_bytes())
        if meta["key"] != key or meta["sha"] != digest(dest.read_bytes()):
            raise ValueError("corrupt job")
        return
    started = time.perf_counter()
    try:
        with threadpool_limits(1), warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            data, actual = evaluate(split(name, seed, root), seed, rate, mask)
        raw = gzip.compress(
            data.to_csv(index=False, lineterminator="\n").encode(),
            compresslevel=5,
            mtime=0,
        )
        atomic(dest, raw)
        atomic(
            record,
            dump(
                dict(
                    key=key,
                    sha=digest(raw),
                    seconds=time.perf_counter() - started,
                    seed=seed,
                    rate=rate,
                    masked=mask,
                    actual=actual,
                    warnings=[str(w.message) for w in log],
                )
            ),
        )
    except Exception as e:
        atomic(folder / (stem + f"-{time.time_ns()}.failure"), repr(e).encode())
        raise


def run(name, root, data, workers):
    if not 1 <= workers <= 16:
        raise ValueError("invalid worker count")
    cfg = identity("forecast")
    cfg.update(
        dataset=name,
        seeds=sorted({s for s, _, _ in tasks(name)}),
        rates=sorted({r for _, r, _ in tasks(name)}),
        source=HASHES[name] if name != "chain" else digest(universe().tobytes()),
    )
    for path in ("FORECAST.md", "cue/forecast.py"):
        cfg["files"][path] = digest(Path(path).read_bytes())
    key = digest(dump(cfg))
    folder = root / (name + "-" + key[:12])
    folder.mkdir(parents=True, exist_ok=True)
    atomic(folder / "manifest.json", dump(dict(config=cfg, key=key)))
    print(folder, flush=True)
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                worker, [(name, s, r, m, data, folder, key) for s, r, m in tasks(name)]
            )
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["chain", "mnist", "fashion"])
    p.add_argument("--root", type=Path, default=Path("forecast"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    run(args.dataset, args.root, args.data, args.workers)


if __name__ == "__main__":
    main()

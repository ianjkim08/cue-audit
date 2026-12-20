"""Exploratory diagnostic after seeing the single-permutation result."""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .core import chain, labels, linear, pair, reserve, splits, train
from .runner import atomic, digest, dump, identity


def main():
    cfg = identity("permutation")
    cfg["script"] = digest(Path(__file__).read_bytes())
    key = digest(dump(cfg))
    folder = Path("diagnostic") / key[:12]
    folder.mkdir(parents=True, exist_ok=True)
    atomic(folder / "manifest.json", dump(cfg))
    with threadpool_limits(1):
        for seed in range(10):
            path = folder / f"{seed}.csv"
            if path.exists():
                continue
            start = time.perf_counter()
            tr, cal, _ = splits(seed)
            with warnings.catch_warnings(record=True) as log:
                state = train(chain(tr), seed, 0.9, "visible", 40)[0][40]
                h = pair(state, chain(cal), 2, 1)
                test = pair(state, chain(reserve()), 2, 1)
                rng = np.random.default_rng(seed + 50)
                rows = []
                for i in range(100):
                    t = rng.permutation(labels(h))
                    score = linear().fit(h, t).score(test, labels(test))
                    rows.append(
                        dict(
                            seed=seed,
                            draw=i,
                            positive=t[len(h) // 2 :].mean(),
                            score=score,
                        )
                    )
            atomic(
                folder / f"{seed}.log",
                dump(
                    dict(
                        seconds=time.perf_counter() - start,
                        warnings=[str(w.message) for w in log],
                    )
                ),
            )
            atomic(path, pd.DataFrame(rows).to_csv(index=False).encode())


if __name__ == "__main__":
    main()

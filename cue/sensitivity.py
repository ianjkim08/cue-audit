"""Exploratory forecast-family sensitivity. Repeat the primary fits exactly."""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .forecast import labels, linear, present, split, train
from .runner import atomic, digest, dump


def compare(seed, source):
    tr, cal, fit, test = split("chain", seed, None)
    state = train(tr, seed, 0.9, "visible", 40)[0][40]
    c = np.vstack([present(state, cal[0], s)[0] for s in (-1, 1)])
    probe = linear().fit(c, labels(c))

    def design(data, offset):
        x, _, g = data
        t = np.random.default_rng(seed + offset).choice([-1, 1], len(x))
        h, a = present(state, x, t)
        score = t * probe.decision_function(h)
        return np.column_stack((abs(a), t, (a >= 0) == (t > 0), g, score)), a, t

    x, a, t = design(fit, 4000)
    _, z = present(state, fit[0], -t)
    y = (a >= 0) != (z >= 0)
    v, logits, _ = design(test, 5000)
    preds = []
    for n in (4, 5):
        model = HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=7,
            l2_regularization=1,
            random_state=seed,
            early_stopping=False,
        )
        preds.append(model.fit(x[:, :n], y).predict_proba(v[:, :n])[:, 1])
    held = pd.read_csv(source / f"{seed}-0.9-0.csv.gz")
    np.testing.assert_allclose(held.logit, logits, atol=1e-10)
    np.testing.assert_allclose(held.score, v[:, -1], atol=1e-10)
    base, aug = [np.mean((p - held.flip) ** 2) for p in preds]
    return dict(seed=seed, baseline=base, augmented=aug, gain=base - aug)


def main():
    source = next(Path("forecast").glob("chain-*"))
    key = digest(Path(__file__).read_bytes() + (source / "manifest.json").read_bytes())
    folder = Path("robustness") / key[:12]
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        for seed in range(100, 120):
            path = folder / f"{seed}.json"
            if path.exists():
                continue
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as log:
                row = compare(seed, source)
            atomic(
                path,
                dump(
                    dict(
                        key=key,
                        result=row,
                        seconds=time.perf_counter() - start,
                        warnings=[str(w.message) for w in log],
                    )
                ),
            )


if __name__ == "__main__":
    main()

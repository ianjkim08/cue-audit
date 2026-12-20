"""Rebuild the two main probabilities from a whitelisted design and test source mix."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .runner import atomic
from .size_results import GRID, rows


def design(frame):
    a = frame.logit.to_numpy()
    t = frame.tag.to_numpy()
    ok = ((a >= 0) == (t == 1)).astype(float)
    terms = [abs(a)] + [np.maximum(abs(a) - k, 0) for k in [1, 2, 4, 8, 16]]
    return np.column_stack([t, ok, *terms, *[v * ok for v in terms], frame.score])


def refit(train, target, c):
    y = train.flip.to_numpy()
    if np.unique(y).size == 1:
        return np.full((len(target), 2), float(y[0]))
    x, z = design(train), design(target)
    out = []
    for n in (14, 15):
        scale = StandardScaler()
        model = LogisticRegression(C=c, max_iter=500).fit(
            scale.fit_transform(x[:, :n].copy()), y
        )
        out.append(model.predict_proba(scale.transform(z[:, :n]))[:, 1])
    return np.column_stack(out)


def check(root, source):
    output = []
    with threadpool_limits(1):
        for seed, rate, d, p in rows(root, source):
            held = d.iloc[1024:]
            allowed = held[["logit", "tag", "score"]]
            for kind, start, n, c in (
                [("replay", 0, n, 1.0) for n in GRID]
                + [("fresh_only", 128, n, 1.0) for n in (128, 256, 512, 896)]
                + [("constant_penalty", 0, 1024, 0.125)]
            ):
                fit = d.iloc[start : start + n]
                pr = refit(fit, allowed, c)
                err = 0.0
                if kind == "replay":
                    saved = p.loc[p.n == n, ["baseline", "augmented"]].to_numpy()
                    err = float(abs(pr - saved).max())
                    np.testing.assert_allclose(pr, saved, atol=1e-7, rtol=0)
                a, b = ((pr - held.flip.to_numpy()[:, None]) ** 2).mean(0)
                output.append(
                    dict(
                        seed=seed,
                        rate=rate,
                        kind=kind,
                        n=n,
                        c=c,
                        events=fit.flip.sum(),
                        baseline=a,
                        augmented=b,
                        gain=a - b,
                        error=err,
                    )
                )
    return pd.DataFrame(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("curve"))
    parser.add_argument("--source", type=Path, default=Path("competent"))
    parser.add_argument("--output", type=Path, default=Path("refit.csv"))
    args = parser.parse_args()
    result = check(args.root, args.source)
    print(result.groupby(["kind", "n"]).mean().to_string(), result.error.max())
    atomic(
        args.output,
        result.to_csv(index=False, lineterminator="\n").encode(),
    )

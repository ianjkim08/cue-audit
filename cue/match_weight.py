"""Post hoc common prevalence sensitivity using every fitting row."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .competence import SEEDS
from .core import linear
from .match_fit import training
from .matching import MODELS
from .runner import atomic, digest
from .size_checks import design
from .strong import PRIMARY


def weights(y, target):
    p = y.mean()
    if not 0 < p < 1 or not 0 < target < 1:
        raise ValueError("need positive support")
    w = np.where(y == 1, target / p, (1 - target) / (1 - p))
    np.testing.assert_allclose([w.sum(), w @ y], [len(y), target * len(y)], rtol=1e-12)
    return w


def run(root, source, out):
    out.mkdir(exist_ok=True, parents=True)
    scores = []
    predictions = []
    with threadpool_limits(1):
        for seed in SEEDS:
            for rate in PRIMARY:
                fit = training(source, seed, rate)
                test = pd.read_csv(
                    root / "jobs" / f"{seed}-{rate}-test.csv.gz",
                    float_precision="round_trip",
                )
                freq = [f.flip.mean() for f in fit.values()]
                for m in MODELS:
                    d = fit[m]
                    h = test[test.model == m]
                    x = design(d)
                    z = design(h[["tag", "logit", "score"]])
                    y = d.flip.to_numpy()
                    for name, t in [
                        ("lower", min(freq)),
                        ("midpoint", np.mean(freq)),
                        ("upper", max(freq)),
                    ]:
                        w = weights(y, t)
                        scaler = StandardScaler().fit(x, sample_weight=w)
                        a, b = scaler.transform(x), scaler.transform(z)
                        p = np.column_stack(
                            [
                                linear()
                                .fit(a[:, :k], y, sample_weight=w)
                                .predict_proba(b[:, :k])[:, 1]
                                for k in [14, 15]
                            ]
                        )
                        base, probe = ((p - h.flip.to_numpy()[:, None]) ** 2).mean(0)
                        predictions.append(p)
                        scores.append(
                            dict(
                                seed=seed,
                                rate=rate,
                                model=m,
                                target=name,
                                frequency=t,
                                effective_n=w.sum() ** 2 / (w @ w),
                                baseline=base,
                                augmented=probe,
                                gain=base - probe,
                            )
                        )
    raw = pd.DataFrame(scores)
    np.savez_compressed(out / "probabilities.npz", p=np.stack(predictions))
    atomic(out / "scores.csv", raw.to_csv(index=False, lineterminator="\n").encode())
    atomic(out / "code.sha256", digest(Path(__file__).read_bytes()).encode())
    print(raw.groupby(["model", "target"]).mean().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("matched"))
    p.add_argument("--source", type=Path, default=Path("replication"))
    p.add_argument("--out", type=Path, default=Path("matched/weighted"))
    args = p.parse_args()
    run(args.root, args.source, args.out)

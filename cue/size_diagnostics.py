"""Exploratory probability calibration and fixed-budget review on the primary rows."""

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import interval
from .size_results import rows


def diagnostic(root=Path("curve"), source=Path("competent")):
    records = []
    samples = []
    for seed, rate, d, p in rows(root, source):
        y = d.flip.iloc[1024:].to_numpy()
        for name in ("baseline", "augmented"):
            prob = p.loc[p.n == 1024, name].to_numpy()
            chosen = np.argsort(-prob, kind="stable")[:14]
            records.append(
                dict(
                    seed=seed,
                    rate=rate,
                    model=name,
                    found=int(y[chosen].sum()),
                    total=int(y.sum()),
                    precision=y[chosen].mean(),
                    recall=y[chosen].sum() / max(1, y.sum()),
                )
            )
            samples.append(
                pd.DataFrame(
                    dict(
                        model=name,
                        predicted=prob,
                        observed=y,
                        band=pd.cut(
                            prob,
                            [-0.001, 0.01, 0.05, 0.2, 0.5, 1],
                            labels=["0–1%", "1–5%", "5–20%", "20–50%", "50–100%"],
                        ),
                    )
                )
            )
    review = pd.DataFrame(records)
    cal = (
        pd.concat(samples)
        .groupby(["model", "band"], observed=True)
        .agg(
            rows=("observed", "size"),
            events=("observed", "sum"),
            forecast=("predicted", "mean"),
            actual=("observed", "mean"),
        )
        .reset_index()
    )
    return {"size_review": review, "size_calibration": cal}


if __name__ == "__main__":
    data = diagnostic()
    print(data["size_calibration"].to_string(index=False))
    r = data["size_review"]
    print(r.groupby("model").sum())
    matched = r.groupby(["seed", "model"]).precision.mean().unstack()
    print(interval(matched.augmented - matched.baseline))

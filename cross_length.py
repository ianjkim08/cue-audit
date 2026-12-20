"""Exploratory length ablation. Private temporary inputs keep the locks intact."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from cross_fit import estimate
from cross_results import load
from policy_cases import MODELS


def diagnostic(root=Path("factorial")):
    base = root.parent / "policies"
    results = []
    with TemporaryDirectory() as tmp:
        dev = Path(tmp) / "dev"
        test = Path(tmp) / "test"
        dev.mkdir()
        test.mkdir()
        for key in MODELS:
            d = load(root, key)
            name = key + ".npz"
            with np.load(base / name) as a, np.load(root / name) as b:
                raw = a["stats"]
                extra = b["stats"]
                low, high = raw[:128, 0].min(), raw[:128, 0].max()
                copyfile(base / (key + "-dev.jsonl"), dev / (key + "-dev.jsonl"))
                for method in ("original", "clip", "drop"):
                    x = raw.copy()
                    z = extra.copy()
                    if method == "clip":
                        z[:, 0] = np.clip(z[:, 0], low, high)
                    if method == "drop":
                        x[:, 0] = 0
                        z[:, 0] = 0
                    np.savez(dev / name, hidden=a["hidden"], stats=x)
                    np.savez(test / name, hidden=b["hidden"], stats=z)
                    prediction = estimate(dev, key, test)
                    if method == "original":
                        np.testing.assert_allclose(
                            prediction.augmented, d.augmented, atol=1e-6, rtol=0
                        )
                    for layout in ["plain", "json", "both"]:
                        idx = (
                            d.index if layout == "both" else d.index[d.layout == layout]
                        )
                        lengths = extra[idx, 0]
                        p = prediction.augmented.iloc[idx]
                        y = d.private.iloc[idx]
                        results.append(
                            dict(
                                model=key,
                                layout=layout,
                                method=method,
                                train_min=int(low),
                                train_max=int(high),
                                test_min=int(lengths.min()),
                                test_max=int(lengths.max()),
                                out_of_range=int(
                                    ((lengths < low) | (lengths > high)).sum()
                                ),
                                risk=p.mean(),
                                rate=y.mean(),
                                brier=((p - y) ** 2).mean(),
                                baseline=(
                                    (prediction.baseline.iloc[idx] - y) ** 2
                                ).mean(),
                            )
                        )
    return pd.DataFrame(results)


if __name__ == "__main__":
    print(diagnostic().to_string(index=False))

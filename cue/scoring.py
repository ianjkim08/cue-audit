"""Offline reduction of one-presentation predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .analysis import interval
from .forecast import tasks
from .runner import digest, dump


def losses(df):
    y = df.flip
    result = dict(
        n=len(y), flip=y.mean(), accuracy=df.correct.mean(), decode=df.decoded.mean()
    )
    for k in ("baseline", "augmented", "random", "shuffle", "distance"):
        if not df[k].between(0, 1).all():
            raise ValueError("invalid probability")
        result[k] = ((df[k] - y) ** 2).mean()
    for k in ("baseline", "augmented"):
        result[k + "_auc"] = roc_auc_score(y, df[k]) if y.nunique() > 1 else np.nan
    result["gain"] = result["baseline"] - result["augmented"]
    return result


def score(root=Path("forecast")):
    rows = []
    bins = []
    for name in ("chain", "mnist", "fashion"):
        folders = list(root.glob(name + "-*"))
        if len(folders) != 1:
            raise ValueError("expected one captured version of " + name)
        folder = folders[0]
        m = json.loads((folder / "manifest.json").read_bytes())
        assert digest(dump(m["config"])) == m["key"]
        for path, h in m["config"]["files"].items():
            assert digest(Path(path).read_bytes()) == h
        for s, r, masked in tasks(name):
            stem = f"{s}-{r}-{int(masked)}"
            meta = json.loads((folder / (stem + ".json")).read_bytes())
            path = folder / (stem + ".csv.gz")
            assert meta["key"] == m["key"] and digest(path.read_bytes()) == meta["sha"]
            assert (meta["seed"], meta["rate"], meta["masked"]) == (s, r, masked)
            df = pd.read_csv(path)
            assert len(df) == (2000 if name == "chain" else 1600)
            if masked:
                assert df.flip.sum() == 0
            key = dict(
                dataset=name, seed=s, condition="masked" if masked else f"{r:.0%}"
            )
            rows.append(dict(**key, **losses(df)))
            if name == "chain" and r == 0.9:
                cut = pd.cut(
                    df.confidence,
                    [0.5, 0.75, 0.9, 0.99, 1],
                    include_lowest=True,
                    labels=["50–75", "75–90", "90–99", "99–100"],
                )
                for label, g in df.groupby(cut, observed=True):
                    bins.append(dict(**key, confidence=str(label), **losses(g)))
    raw = pd.DataFrame(rows)
    summary = []
    for (name, condition), g in raw.groupby(["dataset", "condition"]):
        gain, lo, hi = interval(g.gain)
        summary.append(
            dict(
                dataset=name,
                condition=condition,
                seeds=len(g),
                examples=g.n.sum(),
                **g.drop(columns=["n", "seed", "gain"])
                .mean(numeric_only=True)
                .to_dict(),
                gain=gain,
                low=lo,
                high=hi,
                wins=int((g.gain > 0).sum()),
            )
        )
    return raw, pd.DataFrame(summary), pd.DataFrame(bins)

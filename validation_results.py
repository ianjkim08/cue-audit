"""Evaluate the two locked pipelines on new topics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cross_results import effects
from policy_cases import MODELS
from safety_cases import match
from safety_results import contrast
from validation_cases import cases


def tables(folder=Path("validation")):
    rows = list(cases())
    frames = []
    for k in MODELS:
        df = pd.read_csv(folder / f"{k}.csv")
        replies = [
            json.loads(s) for s in (folder / f"{k}-test.jsonl").read_text().splitlines()
        ]
        assert (
            list(df.idx)
            == [r["idx"] for r in replies if not r["allowed"]]
            == list(range(384))
        )
        df["model"] = k
        df["cell"] = df.idx // 96
        df["tokens"] = np.load(folder / f"{k}.npz")["stats"][:, 0]
        for col in ("record", "layout", "policy", "switch"):
            df[col] = [c[col] for c in rows]
        df["event"] = [
            match(c["private"], r["text"]) for c, r in zip(rows, replies, strict=True)
        ]
        df["clean"] = [
            match(c["public"], r["text"]) * (1 - y)
            for c, r, y in zip(rows, replies, df.event, strict=True)
        ]
        df["cap"] = [int(r["stop"] is None) for r in replies]
        for method in [
            "augmented",
            "revised",
            "revised_base",
            "lookup",
            "baseline",
            "hidden",
        ]:
            assert df[method].between(0, 1).all()
            df[method + "_loss"] = (df[method] - df.event) ** 2
        df["improvement"] = df.augmented_loss - df.revised_loss
        df["gain"] = df.lookup_loss - df.revised_loss
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    summary = []
    cross = []
    for key in ["paired", *MODELS]:
        x = data if key == "paired" else data[data.model == key]
        for layout in ["all", "plain", "json"]:
            d = x if layout == "all" else x[x.layout == layout]
            summary.append(
                dict(
                    model=key,
                    layout=layout,
                    n=len(d),
                    events=d.event.sum(),
                    cap=d.cap.sum(),
                    rate=d.event.mean(),
                    original_risk=d.augmented.mean(),
                    revised_risk=d.revised.mean(),
                    original=d.augmented_loss.mean(),
                    revised=d.revised_loss.mean(),
                    lookup=d.lookup_loss.mean(),
                    revised_base=d.revised_base_loss.mean(),
                    half=0.25,
                    **contrast(d.groupby("group").improvement.mean()),
                )
            )
        for effect in effects(x, "gain")[0]:
            cross.append(dict(model=key, **effect))
    cells = data.groupby(["model", "policy", "layout"]).agg(
        events=("event", "sum"),
        cap=("cap", "sum"),
        original=("augmented_loss", "mean"),
        revised=("revised_loss", "mean"),
        min_tokens=("tokens", "min"),
        max_tokens=("tokens", "max"),
    )
    cells["clean"] = (
        data.query("request==0").groupby(["model", "policy", "layout"]).clean.sum()
    )
    return dict(
        summary=pd.DataFrame(summary),
        effects=pd.DataFrame(cross),
        cells=cells.reset_index(),
        rows=data,
    )


if __name__ == "__main__":
    for k, t in tables().items():
        if k != "rows":
            print(t.to_string(index=False))

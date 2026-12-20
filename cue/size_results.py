"""Check the numeric archive and estimate paired learning curves."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import interval
from .competence import SEEDS
from .runner import digest
from .size_fit import GRID, PLAN
from .strong import PRIMARY, unique
from .strong_results import PROBS, metrics, reference


def validate(d, p, seed):
    if len(d) != 1168 or not np.array_equal(p.n, np.repeat(GRID, 144)):
        raise ValueError("partial size experiment")
    if not np.isfinite(d.to_numpy()).all() or not d.gold.isin([0, 1]).all():
        raise ValueError("invalid states")
    if not np.array_equal(d.flip, (d.logit >= 0) != (d.opposite >= 0)):
        raise ValueError("flip mismatch")
    if not np.array_equal(
        d.tag.iloc[128:], np.random.default_rng(seed + 31000).choice([-1, 1], 1040)
    ):
        raise ValueError("starting tag mismatch")
    if not ((p[list(PROBS)] >= 0) & (p[list(PROBS)] <= 1)).all().all():
        raise ValueError("invalid probability")


def rows(root, source):
    old = unique(source, "heads")
    seen: set = set()
    for seed in SEEDS:
        meta = json.loads((root / f"{seed}.json").read_bytes())
        cfg = meta["config"]
        ids = set(cfg["ids"])
        if len(ids) != 1040 or ids & seen:
            raise ValueError("duplicate premises")
        seen.update(ids)
        if (
            cfg["plan"] != PLAN
            or digest(Path("SIZE_PLAN.md").read_bytes()) != PLAN
            or cfg["code"] != digest(Path("cue/size_data.py").read_bytes())
            or meta["fit_code"] != digest(Path("cue/size_fit.py").read_bytes())
        ):
            raise ValueError("provenance mismatch")
        common = None
        for rate in PRIMARY:

            def read(kind):
                path = root / f"{seed}-{rate}-{kind}.csv.gz"
                if digest(path.read_bytes()) != meta["files"][path.name]:
                    raise ValueError("file changed")
                return pd.read_csv(path, float_precision="round_trip")

            d, p = read("rows"), read("forecasts")
            validate(d, p, seed)
            orig = pd.read_csv(
                old / f"{seed}-{rate}.csv.gz", nrows=128, float_precision="round_trip"
            )
            np.testing.assert_array_equal(d.iloc[:128], orig[d.columns])
            shared = d[["tag", "original", "other_original", "gold"]]
            if common is not None:
                np.testing.assert_array_equal(common, shared)
            common = shared
            yield seed, rate, d, p


def summarize(raw):
    expected = {(n, s, r) for n in GRID for s in SEEDS for r in PRIMARY}
    if len(raw) != len(expected) or set(zip(raw.n, raw.seed, raw.rate)) != expected:
        raise ValueError("incomplete grid")
    blocks = raw.groupby(["n", "seed"], as_index=False).mean().drop(columns="rate")
    summary = []
    for n in GRID:
        b = blocks[blocks.n == n]
        if list(b.seed) != list(SEEDS):
            raise ValueError("missing block")
        g, lo, hi = interval(b.gain)
        p = reference(b.gain)
        blocks.loc[b.index, "without"] = (b.gain.sum() - b.gain) / 11
        means = (
            b.drop(columns=["seed", "n", "without"], errors="ignore").mean().to_dict()
        )
        summary.append(
            dict(
                n=n,
                **means,
                low=lo,
                high=hi,
                p=p,
                wins=int((b.gain > 0).sum()),
                success=bool(
                    n == 1024 and b.balanced.mean() >= 0.8 and lo > 0 and p < 0.05
                ),
            )
        )
    return blocks, pd.DataFrame(summary)


def tables(root=Path("curve"), source=Path("competent")):
    results = []
    for seed, rate, d, p in rows(root, source):
        for n in GRID:
            fit = d.iloc[:n]
            test = d.iloc[1024:].reset_index(drop=True).copy()
            test[list(PROBS)] = p.loc[p.n == n, list(PROBS)].to_numpy()
            stats = metrics(test, fit.flip.mean())
            stats.pop("n")
            results.append(
                dict(
                    seed=seed,
                    rate=rate,
                    n=n,
                    events=int(fit.flip.sum()),
                    predicted=test.baseline.mean(),
                    probe_predicted=test.augmented.mean(),
                    **stats,
                )
            )
    raw = pd.DataFrame(results)
    blocks, summary = summarize(raw)
    return {"size_runs": raw, "size_blocks": blocks, "size_summary": summary}


if __name__ == "__main__":
    print(tables()["size_summary"].T.to_string())

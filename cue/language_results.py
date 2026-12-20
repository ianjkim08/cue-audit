"""Validate paired forecasts and compute matched, seed-level results offline."""

import argparse
import gzip
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .analysis import interval
from .runner import atomic, digest, dump
from .transfer import DATA, RATES, REVISIONS, SEEDS


def folders(root):
    previous = None
    for encoder in REVISIONS:
        versions = list(root.glob(encoder + "-*"))
        if len(versions) != 1:
            raise ValueError(f"Expected one version of {encoder} in {root}")
        folder = versions[0]
        m = json.loads((folder / "manifest.json").read_bytes())
        cfg = m["config"]
        if (
            digest(dump(cfg)) != m["key"]
            or cfg["encoder"] != encoder
            or cfg["revision"] != REVISIONS[encoder]
            or cfg["inputs"] != DATA
        ):
            raise ValueError("manifest mismatch")
        for path, h in cfg["files"].items():
            if digest(Path(path).read_bytes()) != h:
                raise ValueError("source mismatch " + path)
        if previous is not None and previous != cfg["partitions"]:
            raise ValueError("encoder partitions differ")
        previous = cfg["partitions"]
        yield encoder, folder, m["key"]


def validate(frame, seed):
    roles = ["fit", "snli", "mnli"]
    if frame.role.tolist() != np.repeat(roles, [384, 384, 256]).tolist():
        raise ValueError("split or count mismatch")
    for k in ["logit", "score", "shuffled", "random", "opposite"]:
        if not np.isfinite(frame[k]).all():
            raise ValueError("invalid feature")
    for role, n, offset in zip(roles, [384, 384, 256], [4000, 5000, 6000]):
        x = frame[frame.role == role]
        if not np.array_equal(
            x.tag, np.random.default_rng(seed + offset).choice([-1, 1], n)
        ):
            raise ValueError("starting tag mismatch")
    if not np.array_equal(frame.flip, (frame.logit >= 0) != (frame.opposite >= 0)):
        raise ValueError("flip mismatch")
    if not frame.gold.isin([0, 1]).all():
        raise ValueError("invalid target")


def read(folder, key, seed, rate):
    stem = folder / f"{seed}-{rate}"
    meta = json.loads(stem.with_suffix(".json").read_bytes())
    p = stem.with_suffix(".csv.gz")
    if (meta["key"], meta["seed"], meta["rate"], meta["sha"]) != (
        key,
        seed,
        rate,
        digest(p.read_bytes()),
    ):
        raise ValueError("job mismatch")
    frame = pd.read_csv(p)
    validate(frame, seed)
    return frame, meta


def tree_features(d):
    a = d.logit.to_numpy()
    t = d.tag.to_numpy()
    return np.column_stack([abs(a), t, (a >= 0) == (t == 1), d.score])


def tree_forecast(fit, held, seed):
    y = fit.flip.to_numpy()
    if np.unique(y).size == 1:
        return np.full((len(held), 2), float(y[0]))
    x, v = tree_features(fit), tree_features(held)
    out = []
    for n in [3, 4]:
        estimator = HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=7,
            l2_regularization=1,
            random_state=seed,
            early_stopping=False,
        )
        out.append(estimator.fit(x[:, :n], y).predict_proba(v[:, :n])[:, 1])
    return np.column_stack(out)


def tree_path(root, folder):
    code = digest(Path(__file__).read_bytes())[:12]
    return root / "trees" / code / folder.name


def rates(encoder):
    return sorted((*RATES, 55)) if encoder == "mini" else list(RATES)


def trees(root):
    with threadpool_limits(1):
        for name, folder, key in folders(root):
            dest = tree_path(root, folder)
            dest.mkdir(parents=True, exist_ok=True)
            for seed, rate in product(SEEDS, rates(name)):
                d, meta = read(folder, key, seed, rate)
                p = dest / f"{seed}-{rate}.json"
                if p.exists():
                    continue
                start = time.perf_counter()
                out = tree_forecast(
                    d.iloc[:384], d.iloc[384:][["tag", "logit", "score"]], seed
                )
                raw = gzip.compress(
                    pd.DataFrame(out, columns=["tree_base", "tree_probe"])
                    .to_csv(index=False, lineterminator="\n")
                    .encode(),
                    mtime=0,
                )
                atomic(p.with_suffix(".csv.gz"), raw)
                atomic(
                    p,
                    dump(
                        dict(
                            source=meta["sha"],
                            sha=digest(raw),
                            seconds=time.perf_counter() - start,
                        )
                    ),
                )


def measures(d, prevalence):
    y = d.flip.to_numpy()
    a, z = d.logit.to_numpy() >= 0, d.opposite.to_numpy() >= 0
    tag = d.tag.to_numpy() > 0
    truth = d.gold.to_numpy()
    aligned = np.where(tag == truth, a, z)
    conflicting = np.where(tag == truth, z, a)
    row = dict(
        n=len(d),
        flips=int(y.sum()),
        flip=y.mean(),
        start=(a == truth).mean(),
        aligned=(aligned == truth).mean(),
        conflict=(conflicting == truth).mean(),
        balanced=((a == truth).mean() + (z == truth).mean()) / 2,
        decode=((d.score * d.tag >= 0) == tag).mean(),
        constant=int(np.unique(y).size == 1),
        prevalence=((prevalence - y) ** 2).mean(),
    )
    for name in (
        "baseline",
        "augmented",
        "chain_base",
        "chain_probe",
        "random_pred",
        "shuffled_pred",
        "tree_base",
        "tree_probe",
    ):
        prob = d[name].to_numpy()
        if not ((prob >= 0) & (prob <= 1)).all():
            raise ValueError("invalid forecast")
        row[name] = np.mean((prob - y) ** 2)
        if name in ("baseline", "augmented"):
            row[name + "_auc"] = np.nan if row["constant"] else roc_auc_score(y, prob)
    row["gain"] = row["baseline"] - row["augmented"]
    row["chain_gain"] = row["chain_base"] - row["chain_probe"]
    row["tree_gain"] = row["tree_base"] - row["tree_probe"]
    return row


def sign_reference(values):
    x = np.asarray(values, float)
    if len(x) != 6 or not np.isfinite(x).all():
        raise ValueError("six complete seeds required")
    signs = np.asarray(list(product([-1, 1], repeat=len(x))))
    return (np.abs(signs @ x) >= abs(x.sum()) - 1e-14).mean()


def results(root=Path("transfer")):
    rows = []
    labels: dict = {}
    for name, folder, key in folders(root):
        for seed, rate in product(SEEDS, rates(name)):
            d, meta = read(folder, key, seed, rate)
            if not np.array_equal(
                labels.setdefault(seed, d.gold.values), d.gold.values
            ):
                raise ValueError("unmatched blocks")
            p = tree_path(root, folder) / f"{seed}-{rate}.json"
            info = json.loads(p.read_bytes())
            scores = p.with_suffix(".csv.gz")
            if (
                info["source"] != meta["sha"]
                or digest(scores.read_bytes()) != info["sha"]
            ):
                raise ValueError("tree mismatch")
            extra = pd.read_csv(scores)
            if len(extra) != 640:
                raise ValueError("wrong tree count")
            held = pd.concat([d.iloc[384:].reset_index(drop=True), extra], axis=1)
            prev = d.flip.iloc[:384].mean()
            for role, g in held.groupby("role"):
                rows.append(
                    dict(
                        encoder=name,
                        seed=seed,
                        rate=rate,
                        corpus=role,
                        actual=meta["actual"],
                        train_flip=prev,
                        **measures(g, prev),
                    )
                )
    raw = pd.DataFrame(rows)
    summary = []
    blocks = []
    for (name, corpus), d in raw.groupby(["encoder", "corpus"]):
        for r in [*rates(name), 0]:
            group = d[d.rate == r] if r else d[d.rate.isin([60, 70, 80])]
            per = group.groupby("seed").mean(numeric_only=True)
            if not r:
                for s, v in per.iterrows():
                    blocks.append(
                        dict(encoder=name, corpus=corpus, seed=s, **v.to_dict())
                    )
            row = dict(
                encoder=name,
                corpus=corpus,
                setting=str(r) if r else "60–80",
                **per.mean().to_dict(),
            )
            row.update(
                records=len(group),
                pairs=int(group.n.sum()),
                constant_runs=int(group.constant.sum()),
                wins=int((per.gain > 0).sum()),
                sign_p=sign_reference(per.gain),
            )
            for k in ["gain", "chain_gain", "tree_gain"]:
                _, row[k + "_low"], row[k + "_high"] = interval(per[k])
            summary.append(row)
    return raw, pd.DataFrame(summary), pd.DataFrame(blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("transfer"))
    args = parser.parse_args()
    trees(args.root)
    print(
        results(args.root)[1][
            ["encoder", "corpus", "setting", "flip", "gain", "gain_low", "gain_high"]
        ].to_string(index=False)
    )

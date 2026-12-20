"""Paired FEVER estimates, with replay using an independent offset solver."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .calibration_data import FEVER, PLAN
from .calibration_fit import schemes
from .competence import SEEDS
from .core import linear
from .match_fit import training
from .matching import MODELS
from .replica_results import contrast
from .runner import digest
from .size_checks import design
from .strong import PRIMARY


def validate(root):
    file = root / "manifest.json"
    info = json.loads(file.read_bytes())
    if (
        info["plan"] != PLAN
        or digest(Path("CALIBRATION_PLAN.md").read_bytes()) != PLAN
        or info["code"] != digest(Path("cue/calibration_data.py").read_bytes())
        or info["fever"] != FEVER
    ):
        raise ValueError("bad provenance")
    ids = info["ids"]
    if (
        [r["split"] for r in ids]
        != (["train"] * 128 + ["test"] * 40 + ["valid"] * 40) * 12
        or any(len({r[k] for r in ids}) != 2496 for k in ("article", "claim_id"))
        or len({x for r in ids for x in r["text"]}) != 7488
    ):
        raise ValueError("shared source or incorrect role")
    for model in MODELS:
        if json.loads((root / f"{model}.json").read_bytes())["manifest"] != digest(
            file.read_bytes()
        ):
            raise ValueError("different samples")
    return np.array(info["gold"]).reshape(12, 208)


def independently_calibrate(z, y):
    lo = np.full((len(z), 2), -520.0)
    hi = -lo
    for _ in range(55):
        mid = (lo + hi) / 2
        score = expit(z[:, :128] + mid[:, None, :]).sum(1) - y.sum() + mid * 0.25
        lo, hi = np.where(score < 0, mid, lo), np.where(score < 0, hi, mid)
    return (lo + hi) / 2


def verify_job(root, model, seed, rate, fit, gold, replay):
    stem = root / "jobs" / f"{model}-{seed}-{rate}"
    meta = json.loads(stem.with_suffix(".json").read_bytes())
    table = stem.with_suffix(".csv.gz")
    path = stem.with_suffix(".npz")
    if (
        meta["plan"] != PLAN
        or meta["code"] != digest(Path("cue/calibration_fit.py").read_bytes())
        or meta["pred"] != digest(path.read_bytes())
        or meta["rows"] != digest(table.read_bytes())
    ):
        raise ValueError("changed fit")
    d = pd.read_csv(table, float_precision="round_trip")
    if (
        not np.array_equal(d.gold, gold)
        or not np.array_equal(
            d.tag, np.random.default_rng(97000 + seed).choice([-1, 1], 208)
        )
        or not np.array_equal(d.flip, (d.logit >= 0) != (d.opposite >= 0))
        or not np.isfinite(d.values).all()
    ):
        raise ValueError("bad rows")
    with np.load(path, allow_pickle=False) as f:
        z, p = f["logits"], f["prob"]
    rec = meta["records"]
    if (
        len(rec) != 25
        or z.shape != (25, 208, 2)
        or p.shape != (25, 80, 4)
        or not np.isfinite(z).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("incomplete grid")
    y = fit.flip.to_numpy()
    errors = []
    x = design(fit)
    v = design(d[["logit", "tag", "score"]])
    for i, (arm, t, j, ix, w) in enumerate(schemes(y, seed, rate)):
        r = rec[i]
        if (
            (arm, t, j) != (r["arm"], r["pct"], r["draw"])
            or abs(r["frequency"] - (t / 100 if t else y.mean())) > 1e-12
            or r["unique_events"] != len(np.unique(ix[y[ix] == 1]))
            or r["unique_rows"] != len(np.unique(ix))
        ):
            raise ValueError("frequency mismatch")
        if replay:
            if arm == "weighted":
                w = np.where(
                    y == 1, t / (100 * y.mean()), (100 - t) / (100 * (1 - y.mean()))
                )
            scale = StandardScaler().fit(x[ix], sample_weight=w)
            a, b = scale.transform(x[ix]), scale.transform(v)
            logits = np.column_stack(
                [
                    linear()
                    .fit(a[:, :k], y[ix], sample_weight=w)
                    .decision_function(b[:, :k])
                    for k in (14, 15)
                ]
            )
            errors.append(abs(expit(logits) - expit(z[i])).max())
            np.testing.assert_allclose(expit(logits), expit(z[i]), atol=1e-6, rtol=0)
            z[i] = logits
    shifts = independently_calibrate(z, d.flip.to_numpy()[:128])
    np.testing.assert_allclose(
        shifts, [r["shift"] for r in rec], atol=2e-5 if replay else 1e-10, rtol=0
    )
    check = np.concatenate(
        [expit(z[:, 128:]), expit(z[:, 128:] + shifts[:, None, :])], axis=2
    )
    np.testing.assert_allclose(check, p, atol=2e-6 if replay else 1e-10, rtol=0)
    return d, rec, p, float(abs(check - p).max())


def aggregate(raw, task):
    if (
        len(raw) != 3600
        or len(task) != 72
        or raw.duplicated(
            ["model", "seed", "rate", "arm", "pct", "draw", "stage"]
        ).any()
    ):
        raise ValueError("incomplete comparison")
    gates = []
    for m, d in task.groupby("model"):
        neg = d.hit_neg.sum() / d.neg.sum()
        pos = d.hit_pos.sum() / d.pos.sum()
        acc = d.accuracy.mean()
        gates.append(
            dict(
                model=m,
                accuracy=acc,
                negative=neg,
                positive=pos,
                passed=bool(min(neg, pos) >= 0.70 and acc >= 0.80),
                events=d.events.sum(),
                cal_events=d.cal_events.sum(),
                constant=int((d.events == 0).sum()),
                constant_cal=int((d.cal_events == 0).sum()),
            )
        )
    gate = pd.DataFrame(gates)
    cols = [
        "base",
        "probe",
        "gain",
        "predicted",
        "prevalence",
        "unique_events",
        "unique_rows",
        "base_mean",
    ]
    block = (
        raw.groupby(["arm", "stage", "pct", "model", "seed"])[cols].mean().reset_index()
    )
    summary = []
    gaps = []
    for (arm, stage, pct), g in block.groupby(["arm", "stage", "pct"]):
        for m, d in g.groupby("model"):
            summary.append(
                dict(
                    arm=arm,
                    stage=stage,
                    pct=pct,
                    model=m,
                    **d[[k for k in cols if k != "gain"]].mean().to_dict(),
                    **contrast(d.gain),
                )
            )
        wide = g.pivot(index="seed", columns="model", values="gain")
        gaps.append(
            dict(arm=arm, stage=stage, pct=pct, **contrast(wide.bert - wide.roberta))
        )
    wide = block.pivot(
        index=["arm", "stage", "seed"], columns=["model", "pct"], values="gain"
    )
    effects = []
    influence = []
    for arm in ("weighted", "counts"):
        shifts = {}
        for stage in ("raw", "calibrated"):
            d = wide.loc[(arm, stage)]
            delta = {m: d[m, 12] - d[m, 2] for m in MODELS}
            x = delta["bert"] - delta["roberta"]
            shifts[stage] = x
            success = bool(
                arm == "weighted"
                and stage == "calibrated"
                and gate.passed.all()
                and contrast(x)["low"] > 0
                and contrast(x)["p"] < 0.05
            )
            effects.append(dict(arm=arm, stage=stage, **contrast(x), success=success))
            for seed in SEEDS:
                influence.append(
                    dict(
                        arm=arm,
                        stage=stage,
                        seed=seed,
                        bert=delta["bert"][seed],
                        roberta=delta["roberta"][seed],
                        effect=x[seed],
                        without=(x.sum() - x[seed]) / 11,
                    )
                )
        effects.append(
            dict(
                arm=arm,
                stage="calibrated_minus_raw",
                **contrast(shifts["calibrated"] - shifts["raw"]),
                success=False,
            )
        )
    return dict(
        frequency_runs=raw,
        frequency_tasks=task,
        frequency_gates=gate,
        frequency_blocks=block,
        frequency_summary=pd.DataFrame(summary),
        frequency_gaps=pd.DataFrame(gaps),
        frequency_effects=pd.DataFrame(effects),
        frequency_influence=pd.DataFrame(influence),
    )


def tables(root=Path("calibrated"), source=Path("replication"), replay=False):
    gold = validate(root)
    rows = []
    tasks = []
    err = 0.0
    with threadpool_limits(1):
        for seed in SEEDS:
            for rate in PRIMARY:
                fit = training(source, seed, rate)
                for m in MODELS:
                    d, rec, p, e = verify_job(
                        root, m, seed, rate, fit[m], gold[seed - 40], replay
                    )
                    err = max(err, e)
                    h = d.iloc[128:]
                    y = h.flip.to_numpy()
                    acc = (
                        ((h.logit >= 0) == h.gold).astype(float)
                        + ((h.opposite >= 0) == h.gold).astype(float)
                    ) / 2
                    neg = h.gold == 0
                    shared = dict(model=m, seed=seed, rate=rate)
                    tasks.append(
                        dict(
                            **shared,
                            accuracy=acc.mean(),
                            events=y.sum(),
                            cal_events=d.flip.iloc[:128].sum(),
                            neg=neg.sum(),
                            pos=(~neg).sum(),
                            hit_neg=acc[neg].sum(),
                            hit_pos=acc[~neg].sum(),
                        )
                    )
                    losses = ((p - y[None, :, None]) ** 2).mean(1)
                    for i, r in enumerate(rec):
                        for stage, k in [("raw", 0), ("calibrated", 2)]:
                            a, b = losses[i, k : k + 2]
                            rows.append(
                                dict(
                                    **shared,
                                    **{key: r[key] for key in r if key != "shift"},
                                    stage=stage,
                                    base=a,
                                    probe=b,
                                    gain=a - b,
                                    base_mean=p[i, :, k].mean(),
                                    predicted=p[i, :, k + 1].mean(),
                                    prevalence=y.mean(),
                                    offset_base=r["shift"][0] if k else 0.0,
                                    offset_probe=r["shift"][1] if k else 0.0,
                                )
                            )
    if replay:
        print("576000 evaluation probabilities, maximum difference", err)
    return aggregate(pd.DataFrame(rows), pd.DataFrame(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("calibrated"))
    p.add_argument("--source", type=Path, default=Path("replication"))
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    for k, v in tables(a.root, a.source, a.replay).items():
        if len(v) < 25:
            print(k, v.to_string(index=False))

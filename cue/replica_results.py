"""Offline verification and paired-block estimates for the independent replication."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .analysis import interval
from .competence import REV, SEEDS, gate
from .correction import decomposition
from .replica_data import BERT, MODEL, PLAN, SICK
from .runner import digest
from .size_checks import refit
from .size_fit import GRID
from .strong import PRIMARY
from .strong_results import PROBS, metrics, reference

MODELS = ("bert", "roberta")
DEST = ("sick", "mnli")


def evidence(root, name):
    info = json.loads((root / f"{name}.json").read_bytes())
    if (
        info["plan"] != PLAN
        or digest(Path("REPLICATION_PLAN.md").read_bytes()) != PLAN
        or info["archive"] != SICK
        or info["code"] != digest(Path("cue/replica_data.py").read_bytes())
        or info["revision"] != (BERT if name == "bert" else REV)
        or (name == "bert" and info["files"] != MODEL)
    ):
        raise ValueError("input mismatch")
    y = np.asarray(info["gate_gold"])
    raw = np.asarray(info["gate_logits"])
    stats = gate(y, raw)
    if len(y) != 512 or stats != info["stats"]:
        raise ValueError("competence discrepancy")
    np.testing.assert_allclose(raw[:32], info["independent"], atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(
        raw[:32].argmax(1), np.argmax(info["independent"], axis=1)
    )
    seen: set = set()
    for row in info["audit"]:
        if seen.intersection(row["hashes"]):
            raise ValueError("shared source")
        seen.update(row["hashes"])
    if len(info["audit"]) != 1296 or len({r["pair"] for r in info["audit"]}) != 1296:
        raise ValueError("incomplete destination")
    target = gate(np.array(info["gold"]), np.array(info["raw"]))
    summary = dict(
        model=name,
        snli=stats["accuracy"],
        lower=stats["ci"][0],
        upper=stats["ci"][1],
        gate_pass=stats["passed"],
        sick=target["accuracy"],
        contradiction=target["recalls"][0],
        entailment=target["recalls"][1],
        native=target["native"],
    )
    return info, summary


def check_job(d, p, seed):
    if len(d) != 1276 or not np.array_equal(p.n, np.repeat(GRID, 252)):
        raise ValueError("incomplete job")
    if not np.isfinite(d.to_numpy()).all() or not d.gold.isin([0, 1]).all():
        raise ValueError("invalid observations")
    if not np.array_equal(d.flip, (d.logit >= 0) != (d.opposite >= 0)):
        raise ValueError("incorrect outcome")
    t = np.random.default_rng(seed + 47000).choice([-1, 1], 108)
    np.testing.assert_array_equal(d.tag.iloc[1168:], t)
    if not p[list(PROBS)].apply(lambda v: v.between(0, 1)).all().all():
        raise ValueError("bad forecasts")


def jobs(root, curve):
    common = None
    for model in MODELS:
        info, _ = evidence(root, model)
        if common is None:
            common = info
        for field in ("audit", "gold", "gate_gold"):
            if info[field] != common[field]:
                raise ValueError("different evaluation blocks")
        for seed in SEEDS:
            sl = slice((seed - 40) * 108, (seed - 39) * 108)
            strict = np.array([v["strict"] for v in info["audit"][sl]])
            for rate in PRIMARY:
                stem = root / "jobs" / f"{model}-{seed}-{rate}"
                meta = json.loads(stem.with_suffix(".json").read_bytes())
                if meta["plan"] != PLAN or meta["code"] != digest(
                    Path("cue/replica_fit.py").read_bytes()
                ):
                    raise ValueError("fit provenance")

                def read(k):
                    path = stem.with_name(stem.name + f"-{k}.csv.gz")
                    if digest(path.read_bytes()) != meta[k]:
                        raise ValueError("bad table digest")
                    return pd.read_csv(path, float_precision="round_trip")

                d, p = read("rows"), read("pred")
                check_job(d, p, seed)
                orig = pd.read_csv(
                    curve / f"{seed}-{rate}-rows.csv.gz", float_precision="round_trip"
                )
                cols = list(orig.columns) if model == "roberta" else ["tag", "gold"]
                np.testing.assert_array_equal(d.iloc[:1168][cols], orig[cols])
                np.testing.assert_array_equal(d.gold.iloc[1168:], info["gold"][sl])
                z = np.asarray(meta["gate"])
                if z.shape != (2, 512) or not np.isfinite(z).all():
                    raise ValueError("missing gate")
                accuracy = float(((z >= 0) == np.array(info["gate_gold"])).mean())
                yield model, seed, rate, d, p, strict, accuracy


def replay(root, curve):
    largest = 0.0
    count = 0
    with threadpool_limits(1):
        for _, _, _, d, p, _, _ in jobs(root, curve):
            test = d.iloc[1024:][["logit", "tag", "score"]]
            for n in GRID:
                actual = refit(d.iloc[:n], test, 1.0)
                saved = p.loc[p.n == n, ["baseline", "augmented"]].to_numpy()
                np.testing.assert_allclose(actual, saved, atol=1e-7, rtol=0)
                largest = max(largest, float(abs(actual - saved).max()))
                count += actual.size
    return count, largest


def contrast(x):
    g, lo, hi = interval(x)
    return dict(gain=g, low=lo, high=hi, p=reference(x), wins=int((x > 0).sum()))


def aggregate(raw):
    if (
        len(raw) != 576
        or raw.duplicated(["model", "corpus", "n", "seed", "rate"]).any()
    ):
        raise ValueError("incomplete or duplicate grid")
    blocks = (
        raw.groupby(["model", "corpus", "n", "seed"], as_index=False)
        .mean()
        .drop(columns="rate")
    )
    output = []
    for (model, corpus, n), b in blocks.groupby(["model", "corpus", "n"]):
        if list(b.seed) != list(SEEDS):
            raise ValueError("missing seed")
        blocks.loc[b.index, "without"] = (b.gain.sum() - b.gain) / 11
        means = (
            b.drop(
                columns=["n", "seed", "gain", "model", "corpus", "without"],
                errors="ignore",
            )
            .mean()
            .to_dict()
        )
        output.append(
            dict(model=model, corpus=corpus, n=n, **means, **contrast(b.gain))
        )
    wide = blocks.query("n==1024").pivot(
        index="seed", columns=["model", "corpus"], values="gain"
    )
    bs, bm, rs, rm = [wide[m, c] for m in MODELS for c in DEST]
    paired = pd.DataFrame(
        [
            dict(effect=k, **contrast(v))
            for k, v in {
                "bert_minus_roberta_sick": bs - rs,
                "bert_minus_roberta_mnli": bm - rm,
                "sick_minus_mnli_bert": bs - bm,
                "sick_minus_mnli_roberta": rs - rm,
                "difference_of_differences": bs - rs - bm + rm,
            }.items()
        ]
    )
    return blocks, pd.DataFrame(output), paired


def tables(root=Path("replication"), curve=Path("curve")):
    records = []
    bands = []
    subset = []
    for model, seed, rate, d, p, strict, check in jobs(root, curve):
        for corpus, i, j, k in [("mnli", 0, 144, 14), ("sick", 144, 252, 11)]:
            test = d.iloc[1024 + i : 1024 + j].reset_index(drop=True).copy()
            for n in GRID:
                test[list(PROBS)] = p[p.n == n].iloc[i:j][list(PROBS)].to_numpy()
                fit = d.iloc[:n]
                stats = metrics(test, fit.flip.mean())
                stats.pop("n")
                stats.update(decomposition(test.flip, test.baseline, test.augmented))
                y = test.gold.to_numpy()
                correct = ((test.logit.to_numpy() >= 0) == y).astype(float) + (
                    (test.opposite.to_numpy() >= 0) == y
                ).astype(float)
                stats.update(
                    neg=int((y == 0).sum()),
                    pos=int(y.sum()),
                    correct_neg=correct[y == 0].sum() / 2,
                    correct_pos=correct[y == 1].sum() / 2,
                )
                for label in ["baseline", "augmented"]:
                    prob = test[label].to_numpy()
                    stats[label + "_mean"] = prob.mean()
                    stats[label + "_caught"] = int(
                        test.flip.iloc[np.argsort(-prob, kind="stable")[:k]].sum()
                    )
                    if n == 1024:
                        bands.append(
                            pd.DataFrame(
                                dict(
                                    model=model,
                                    corpus=corpus,
                                    method=label,
                                    observed=test.flip,
                                    forecast=prob,
                                    band=pd.cut(
                                        prob,
                                        [-0.001, 0.01, 0.05, 0.2, 0.5, 1],
                                        labels=[
                                            "0–1%",
                                            "1–5%",
                                            "5–20%",
                                            "20–50%",
                                            "50–100%",
                                        ],
                                    ),
                                )
                            )
                        )
                records.append(
                    dict(
                        model=model,
                        corpus=corpus,
                        seed=seed,
                        rate=rate,
                        n=n,
                        gate=check,
                        events=fit.flip.sum(),
                        **stats,
                    )
                )
                if n == 1024 and corpus == "sick":
                    q = test.loc[strict]
                    loss = (q.baseline - q.flip) ** 2 - (q.augmented - q.flip) ** 2
                    subset.append(
                        dict(
                            model=model,
                            seed=seed,
                            rate=rate,
                            pairs=len(q),
                            flips=q.flip.sum(),
                            gain=loss.mean(),
                        )
                    )
    raw = pd.DataFrame(records)
    blocks, summary, paired = aggregate(raw)
    gates = []
    for model in MODELS:
        _, info = evidence(root, model)
        b = raw.query("model==@model and n==1024 and corpus=='sick'")
        r = summary.query("model==@model and n==1024 and corpus=='sick'").iloc[0]
        passed = bool(info["gate_pass"] and r.gate >= 0.80 and r.balanced >= 0.80)
        info.update(
            adapted_gate=r.gate,
            passed_heads=int((b.gate >= 0.80).sum()),
            adapted_sick=r.balanced,
            adapted_neg=b.correct_neg.sum() / b.neg.sum(),
            adapted_pos=b.correct_pos.sum() / b.pos.sum(),
            competent=passed,
            primary_success=bool(
                model == "bert" and passed and r.low > 0 and r.p < 0.05
            ),
        )
        gates.append(info)
    calibration = (
        pd.concat(bands)
        .groupby(["model", "corpus", "method", "band"], observed=True)
        .agg(
            rows=("observed", "size"),
            flips=("observed", "sum"),
            forecast=("forecast", "mean"),
            actual=("observed", "mean"),
        )
        .reset_index()
    )
    return dict(
        replica_runs=raw,
        replica_blocks=blocks,
        replica_summary=summary,
        replica_contrasts=paired,
        replica_gate=pd.DataFrame(gates),
        replica_calibration=calibration,
        replica_strict=pd.DataFrame(subset),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("replication"))
    parser.add_argument("--curve", type=Path, default=Path("curve"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        print(
            "Probability count and maximum discrepancy", replay(args.root, args.curve)
        )
    data = tables(args.root, args.curve)
    print(data["replica_gate"].to_string(index=False))
    print(
        data["replica_summary"][
            [
                "model",
                "corpus",
                "n",
                "events",
                "balanced",
                "flip",
                "baseline",
                "augmented",
                "gain",
                "low",
                "high",
                "p",
                "wins",
            ]
        ].to_string(index=False)
    )

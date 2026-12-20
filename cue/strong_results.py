"""Recreate competent NLI results from numeric predictions without torch or input text."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from .analysis import interval
from .competence import SEEDS, SIZES
from .runner import digest, dump
from .strong import DESTINATIONS, PRIMARY, RATES, ROLES, unique, verify_source

PROBS = (
    "baseline",
    "augmented",
    "random_pred",
    "shuffle_pred",
    "tree_base",
    "tree_probe",
    "anchor",
    "anchor_probe",
)


def reference(values):
    x = np.array(values, dtype=float)
    if x.shape != (12,) or not np.isfinite(x).all():
        raise ValueError("12 matched contrasts required")
    signs = np.asarray(list(product([-1, 1], repeat=12)))
    return float((abs(signs @ x) >= abs(x.sum()) - 1e-14).mean())


def behavior(d, a, z):
    y = d.gold.to_numpy()
    agree = (d.tag.to_numpy() == 1) == y
    lo, hi = a >= 0, z >= 0
    aligned = np.where(agree, lo, hi) == y
    conflict = np.where(agree, hi, lo) == y
    return dict(
        flip=(lo != hi).mean(),
        balanced=(aligned.mean() + conflict.mean()) / 2,
        aligned=aligned.mean(),
        conflict=conflict.mean(),
        shift=np.mean(abs(expit(a) - expit(z))),
    )


def metrics(d, prior):
    y = d.flip.to_numpy()
    res = behavior(d, d.logit.to_numpy(), d.opposite.to_numpy())
    original = behavior(d, d.original.to_numpy(), d.other_original.to_numpy())
    res.update({"frozen_" + k: v for k, v in original.items()})
    res.update(
        n=len(y),
        flips=int(y.sum()),
        positive=int(d.gold.sum()),
        prevalence=((prior - y) ** 2).mean(),
        constant=int(np.unique(y).size == 1),
        decode=((d.score * d.tag >= 0) == (d.tag == 1)).mean(),
    )
    for k in PROBS:
        p = d[k].to_numpy()
        if not np.all((p >= 0) & (p <= 1)):
            raise ValueError("invalid forecasts")
        res[k] = ((p - y) ** 2).mean()
        if k in ["baseline", "augmented"]:
            res[k + "_auc"] = np.nan if res["constant"] else roc_auc_score(y, p)
    for k, a, b in [
        ("gain", "baseline", "augmented"),
        ("tree_gain", "tree_base", "tree_probe"),
        ("anchor_gain", "anchor", "anchor_probe"),
    ]:
        res[k] = res[a] - res[b]
    return res


def validate(d, seed):
    if not np.array_equal(d.role, np.repeat(ROLES, SIZES[2:])):
        raise ValueError("wrong roles")
    if (
        not np.isfinite(
            d[
                [
                    "logit",
                    "original",
                    "opposite",
                    "other_original",
                    "score",
                    "shuffle",
                    "random",
                ]
            ]
        )
        .all()
        .all()
    ):
        raise ValueError("missing observations")
    if not d.gold.isin([0, 1]).all() or not np.array_equal(
        d.flip, (d.logit >= 0) != (d.opposite >= 0)
    ):
        raise ValueError("invalid labels")
    for i, role in enumerate(ROLES):
        tags = d[d.role == role].tag
        if not np.array_equal(
            tags,
            np.random.default_rng(seed + 4000 + 1000 * i).choice([-1, 1], len(tags)),
        ):
            raise ValueError("unmatched starts")


def collect(root):
    state, key, gate = verify_source(root)
    folder = unique(root, "heads")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    cfg = manifest["config"]
    if (
        cfg["states"] != key
        or digest(dump(cfg)) != manifest["key"]
        or cfg["check"] != digest((state / "competence.json").read_bytes())
    ):
        raise ValueError("wrong input manifest")
    for name, h in cfg["files"].items():
        if digest(Path("cue", name + ".py").read_bytes()) != h:
            raise ValueError("source drift " + name)
    gold = np.asarray(manifest["gate_gold"])
    if not np.array_equal(
        gold, json.loads((state / "competence.json").read_bytes())["gold"]
    ):
        raise ValueError("gate mismatch")
    gate["frozen_pair"] = float(((np.array(manifest["gate_base"]) >= 0) == gold).mean())
    rows = []
    checks = []
    for s in SEEDS:
        matched = None
        for rate in RATES:
            p = folder / f"{s}-{rate}"
            m = json.loads(p.with_suffix(".json").read_bytes())
            path = p.with_suffix(".csv.gz")
            if (m["seed"], m["rate"], m["key"], m["sha"]) != (
                s,
                rate,
                manifest["key"],
                digest(path.read_bytes()),
            ):
                raise ValueError("corrupt head")
            d = pd.read_csv(path)
            validate(d, s)
            fixed = d[["tag", "original", "other_original", "gold", "role"]]
            if matched is not None and not fixed.equals(matched):
                raise ValueError("unpaired rates")
            matched = fixed
            z = np.asarray(m["gate_logits"])
            if (
                z.shape != (2, 512)
                or not np.isfinite(z).all()
                or ((z >= 0) == gold).mean() != m["check"]
            ):
                raise ValueError("adapted gate mismatch")
            prior = d.iloc[:128].flip.mean()
            info = dict(
                seed=s,
                rate=str(rate),
                actual=m["actual"],
                check=m["check"],
                fit_flip=prior,
            )
            checks.append(
                dict(**info, seconds=m["seconds"], warnings=len(m["warnings"]))
            )
            for role in DESTINATIONS:
                rows.append(
                    dict(**info, corpus=role, **metrics(d[d.role == role], prior))
                )
    ck = pd.DataFrame(checks)
    main = ck[ck.rate.isin(list(map(str, PRIMARY)))]
    gate.update(
        adapted=main.check.mean(),
        minimum=main.check.min(),
        passes=int((main.check >= 0.8).sum()),
        heads=len(main),
        threshold=0.8,
    )
    return pd.DataFrame(rows), ck, gate


def summarize(raw):
    groups = []
    blocks = []
    deltas = []
    for role in DESTINATIONS:
        g = raw[raw.corpus == role]
        for condition in [*map(str, RATES), "60–80"]:
            d = (
                g[g.rate.isin(list(map(str, PRIMARY)))]
                if condition == "60–80"
                else g[g.rate == condition]
            )
            per = d.groupby("seed").mean(numeric_only=True)
            if set(per.index) != set(SEEDS) or len(d) != (
                36 if condition == "60–80" else 12
            ):
                raise ValueError("incomplete condition")
            if condition == "60–80":
                for seed, v in per.iterrows():
                    blocks.append(
                        dict(
                            corpus=role,
                            seed=seed,
                            **v.to_dict(),
                            without=(per.gain.sum() - v.gain) / 11,
                        )
                    )
            row = dict(
                corpus=role,
                setting=condition,
                **per.mean().to_dict(),
                jobs=len(d),
                constant_jobs=int(d.constant.sum()),
                pairs=d.n.sum(),
                events=d.flips.sum(),
                wins=int((per.gain > 0).sum()),
                p=reference(per.gain),
            )
            for k in ("gain", "anchor_gain", "tree_gain", "balanced", "flip"):
                _, row[k + "_low"], row[k + "_high"] = interval(per[k])
            groups.append(row)
        v = g[g.rate == "90"].set_index("seed")
        paired = g[g.rate == "paired"].set_index("seed")
        for s in SEEDS:
            deltas.append(
                dict(
                    corpus=role,
                    seed=s,
                    **{
                        k: paired.loc[s, k] - v.loc[s, k]
                        for k in ("flip", "balanced", "shift", "conflict")
                    },
                )
            )
    return pd.DataFrame(groups), pd.DataFrame(blocks), pd.DataFrame(deltas)


def tables(root=Path("competent")):
    raw, ck, gate = collect(root)
    summary, blocks, deltas = summarize(raw)
    primary = summary[(summary.corpus == "mnli") & (summary.setting == "60–80")].iloc[0]
    gate["success"] = bool(
        gate["passed"]
        and gate["adapted"] >= 0.80
        and primary.gain_low > 0
        and primary.p < 0.05
    )
    return dict(
        strong_runs=raw,
        strong_checks=ck,
        strong_summary=summary,
        strong_blocks=blocks,
        strong_mitigation=deltas,
    ), gate


if __name__ == "__main__":
    frames, gate = tables()
    print(gate)
    print(
        frames["strong_summary"][
            [
                "corpus",
                "setting",
                "flip",
                "balanced",
                "gain",
                "gain_low",
                "gain_high",
                "p",
            ]
        ].to_string(index=False)
    )

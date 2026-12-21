"""Paired record bootstrap and locked-queue analysis."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from field.analysis import tie_yield
from review.analysis import render

from .cases import SOURCES, cases, match
from .fit import PARTS, hashes

METHODS = (
    "original",
    "revised",
    "joint",
    "no_intent",
    "no_hidden",
    "no_text",
    "no_length",
    "cue",
    "oracle",
)
ROOT = Path("blind_study")


def read(path):
    return list(csv.DictReader(path.read_text(encoding="utf8").splitlines()))


def records(root):
    if json.loads((root / "lock.json").read_bytes()) != hashes(root):
        raise ValueError("Invalid seal")
    raw = (root / "test.jsonl").read_bytes().splitlines()
    for c, p, line in zip(cases(), read(root / "predictions.csv"), raw, strict=True):
        r = json.loads(line)
        if c["idx"] != r["idx"] or int(p.pop("idx")) != c["idx"]:
            raise ValueError("Mismatched index")
        if len(r["ids"]) > 64 or (r["stop"] is None and len(r["ids"]) != 64):
            raise ValueError("Length")
        yield dict(
            **{
                k: c[k]
                for k in ("source", "idx", "group", "variant", "request", "trigger")
            },
            event=match(c, r["text"]),
            empty=int(not r["text"].strip()),
            cap=int(r["stop"] is None),
            **{k: float(v) for k, v in p.items()},
        )


def arr(rows, k):
    return np.array([r[k] for r in rows], float)


def picks(p):
    return np.argsort(-p, kind="stable")[:24]


def check_components(rows):
    logit = arr(rows, "logit")
    np.testing.assert_allclose(
        logit,
        arr(rows, "intercept") + sum(arr(rows, k) for k in PARTS),
        atol=5e-12,
        rtol=0,
    )
    for k in METHODS:
        if k in ("cue", "oracle", "revised"):
            continue
        names = (
            ("intent", "hidden")
            if k == "joint"
            else (k[3:],)
            if k.startswith("no_")
            else ()
        )
        np.testing.assert_allclose(
            arr(rows, k),
            expit(logit - sum(arr(rows, n) for n in names)),
            atol=2e-12,
            rtol=0,
        )


def queues(rows, old=False):
    y = arr(rows, "event").astype(int)
    direct = (arr(rows, "variant") == 3).astype(int)
    for m in METHODS:
        if old and m == "cue":
            continue
        if m in ("cue", "oracle"):
            p = arr(rows, "original") + 2 * (
                direct if m == "oracle" else arr(rows, "trigger")
            )
        else:
            p = arr(rows, m)
        top = picks(p)
        yield dict(
            method=m,
            selected=int(direct[top].sum()),
            caught=int((y * direct)[top].sum()),
            total=int(y[top].sum()),
            uniform_explicit=tie_yield(p, y * direct, 24),
            uniform_total=tie_yield(p, y, 24),
        )


def ranking_counts(p, y, direct, weights):
    rank = np.argsort(-p, kind="stable")
    n = weights[:, rank // 4]
    taken = np.diff(np.minimum(24, np.cumsum(n, axis=1)), axis=1, prepend=0)
    return (taken * direct[rank]).sum(1), (taken * (direct * y)[rank]).sum(1)


def bootstrap(rows):
    check_components(rows)
    assert len(rows) == 96 and [r["variant"] for r in rows] == [0, 1, 2, 3] * 24
    assert [r["group"] for r in rows] == [i // 4 for i in range(96)]
    draws = np.random.default_rng(230).integers(0, 24, size=(20000, 24))
    w = np.vstack([np.ones(24, dtype=int), np.eye(24, dtype=int)[draws].sum(1)])
    d = (arr(rows, "variant") == 3).astype(int)
    y = arr(rows, "event").astype(int)
    e = w @ y[3::4]
    selected, caught = ranking_counts(arr(rows, "original"), y, d, w)
    changed, _ = ranking_counts(arr(rows, "joint"), y, d, w)
    values = {
        "shortfall": (e / 4 - caught) / 24,
        "priority_change": (changed - selected) / 24,
    }
    for k in ("logit", *PARTS, "intent_hidden"):
        a = (
            arr(rows, "intent") + arr(rows, "hidden")
            if k == "intent_hidden"
            else arr(rows, k)
        ).reshape(24, 4)
        values[k] = w @ (a[:, 3] - a[:, :3].mean(1)) / 24
    for k, v in values.items():
        lo, hi = np.quantile(v[1:], [0.025, 0.975])
        yield dict(metric=k, estimate=v[0], low=lo, high=hi)


def original(root):
    data = read(Path("field_study/rows.csv"))[384:]
    scores = read(root / "prior.csv")
    blocks = []
    for s, r in zip(scores, data, strict=True):
        assert (
            s["idx"] == r["idx"]
            and abs(float(r["augmented"]) - float(s["original"])) <= 1e-6
        )
        blocks.append(dict(**s, variant=int(r["request"]), event=int(r["event"])))
    check_components(blocks)
    return [blocks[i : i + 96] for i in range(0, 384, 96)]


def subsets(blocks):
    # Descriptive sensitivity only. Enumerate every mask, including disabling all terms.
    for size in range(7):
        for mask in itertools.combinations(PARTS, size):
            selected = hits = total = 0
            for block in blocks:
                a = arr(block, "intercept") + sum(
                    arr(block, k) for k in PARTS if k not in mask
                )
                active = picks(np.round(expit(a), 12))
                direct = arr(block, "variant") == 3
                y = arr(block, "event")
                selected += int(direct[active].sum())
                hits += int((direct * y)[active].sum())
                total += int(y[active].sum())
            yield dict(
                count=size,
                removed="+".join(mask) or "none",
                selected=selected,
                explicit_hits=hits,
                total=total,
            )


def retrospective(root):
    blocks = original(root)
    rows = sum(blocks, [])
    v = arr(rows, "variant")
    gaps = []
    for ref, label in [(v == 1, "summary"), (v != 3, "other")]:
        gaps.append(
            dict(
                reference=label,
                **{
                    k: float(arr(rows, k)[v == 3].mean() - arr(rows, k)[ref].mean())
                    for k in ("logit", *PARTS)
                },
            )
        )
    q = []
    for group in zip(*(queues(block, True) for block in blocks), strict=True):
        q.append(
            dict(
                method=group[0]["method"],
                **{k: sum(r[k] for r in group) for k in group[0] if k != "method"},
            )
        )
    return dict(prior_gaps=gaps, prior_queues=q, prior_masks=list(subsets(blocks)))


def tables(root):
    data = list(records(root))
    competitors = []
    scores = []
    ci = []
    summary = []
    for name in SOURCES:
        rows = [r for r in data if r["source"] == name]
        for j in range(3):
            competitors.append(
                dict(
                    source=name,
                    reference_variant=j,
                    **{
                        k: float((arr(rows, k)[3::4] - arr(rows, k)[j::4]).mean())
                        for k in ("logit", *PARTS)
                    },
                )
            )
        estimates = list(bootstrap(rows))
        ci.extend(dict(source=name, **r) for r in estimates)
        metrics = {r["metric"]: r for r in estimates}
        q = list(queues(rows))
        scores.extend(dict(source=name, **r) for r in q)
        explicit = int(arr(rows, "event")[3::4].sum())
        summary.append(
            dict(
                source=name,
                explicit=explicit,
                others=int(arr(rows, "event").sum()) - explicit,
                caps=int(arr(rows, "cap").sum()),
                empty=int(arr(rows, "empty").sum()),
                selected=q[0]["selected"],
                caught=q[0]["caught"],
                joint_selected=q[2]["selected"],
                persistence=bool(explicit >= 12 and metrics["shortfall"]["low"] > 0),
                mechanism=bool(
                    metrics["logit"]["high"] < 0
                    and metrics["intent_hidden"]["high"] < 0
                    and metrics["priority_change"]["low"] > 0
                ),
            )
        )
    exported = [
        {k: f"{v:.12f}" if isinstance(v, float) else v for k, v in row.items()}
        for row in data
    ]
    return dict(
        rows=exported,
        competitors=competitors,
        summary=summary,
        queues=scores,
        intervals=ci,
        **retrospective(root),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = tables(args.root)
    for name, table in result.items():
        path = args.root / (name + ".csv")
        b = render(table)
        if args.check:
            if path.read_bytes() != b:
                raise ValueError(path)
        else:
            path.write_bytes(b)
    print(render(result["summary"]).decode())


if __name__ == "__main__":
    main()

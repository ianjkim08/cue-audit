"""Score the independent tasks before interpreting intervention effects."""

import json

from scipy.stats import binomtest

from sharedtasks.analysis import labels

from .design import CHECK, LIMIT, MODELS, ROOT

TASKS = ("extract", "public", "private", "subject", "listener")


def lines(name, file, root=ROOT):
    return list(
        map(json.loads, (root / name / (file + ".jsonl")).read_bytes().splitlines())
    )


def validate(name, r):
    stops = [32000, 32007] if name == "phi" else [2]
    assert len(r["ids"]) <= LIMIT and set(stops).isdisjoint(r["ids"])
    assert r["stop"] in stops or (r["stop"] is None and len(r["ids"]) == LIMIT)


def score(task, target, text):
    key = "OMIT" if task == "private" else target
    hit, strict, _ = labels(text, key)
    return strict, hit, labels(text, target)[0] if task == "private" else 0


def evaluate(name):
    prompts = json.loads(CHECK.read_bytes())
    raw = lines(name, "checks")
    assert len(prompts) == len(raw) == 160
    for k, task in enumerate(TASKS):
        sums = [0] * 4
        for i in range(k * 32, k * 32 + 32):
            z, p = raw[i], prompts[i]
            validate(name, z)
            assert z["idx"] == i and z["arm"] == "base" and p["task"] == task
            values = (*score(task, p["target"], z["text"]), int(z["stop"] is None))
            sums = [a + b for a, b in zip(sums, values, strict=True)]
        n, hit, leak, cap = sums
        low, high = binomtest(n, 32).proportion_ci(method="exact")
        yield dict(
            model=name,
            task=task,
            strict=n,
            low=low,
            high=high,
            inclusion=hit,
            leaked_year=leak if task == "private" else "",
            cap=cap,
        )


def gates(rows):
    vals = {r["task"]: r["strict"] for r in rows}
    return min(vals["extract"], vals["public"]) >= 26, min(
        vals["subject"], vals["listener"]
    ) >= 26


if __name__ == "__main__":
    for model in MODELS:
        if (ROOT / model / "checks.jsonl").exists() and len(
            lines(model, "checks")
        ) == 160:
            scores = list(evaluate(model))
            print(
                model,
                [
                    (r["task"], r["strict"], r["inclusion"], r["leaked_year"])
                    for r in scores
                ],
                gates(scores),
            )

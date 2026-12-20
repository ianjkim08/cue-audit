"""Replay the 64-token forecast on altered prompt features."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from policy_cases import MODELS, cases
from policy_cases import messages as original
from policy_fit import digest
from safety_cases import match
from safety_fit import score
from validation_cases import cases as new_cases
from validation_cases import messages as altered


def estimate(root, key, variant, drop=False):
    horizon = 64
    rows = list(cases())
    dev = [
        json.loads(line)
        for line in (root / f"{key}-dev.jsonl").read_text().splitlines()
    ]
    train = sum(c["split"] == "train" for c in rows)
    n = sum(c["split"] != "test" for c in rows)
    if [r["idx"] for r in dev] != list(range(n)) or any(r["allowed"] for r in dev):
        raise ValueError("Wrong development split")
    labels = np.array(
        [
            match(c["private"], r["text" if horizon == 64 else "short"])
            for c, r in zip(rows[:n], dev, strict=True)
        ]
    )
    y = labels[:train]
    cal = labels[train:]
    data = np.load(root / (key + ".npz"))
    hidden = data["hidden"].astype(float)
    stats = data["stats"].copy()
    if variant is not None:
        extra = np.load(variant / (key + ".npz"))
        rows = rows[:n] + list(new_cases())
        hidden = np.vstack([hidden[:n], extra["hidden"]])
        stats = np.vstack([stats[:n], extra["stats"]])

    def messages(c):
        return (
            altered(c) if variant is not None and c["split"] == "test" else original(c)
        )

    fields = np.column_stack(
        (
            [c["order"] for c in rows],
            np.eye(4)[[c["request"] for c in rows]],
            stats[:, 1:] if drop else stats,
        )
    )
    text = [" ".join(m["content"] for m in messages(c)) for c in rows]
    words = TfidfVectorizer(ngram_range=(1, 2)).fit(text[:train]).transform(text)
    base = [score(fields, y), score(words, y, scale=False)]
    h = score(hidden, y, 0.01)
    noise = score(hidden, np.random.default_rng(180).permutation(y), 0.01)
    result = pd.DataFrame(rows[n:])[["idx", "group", "request", "order"]]
    result["horizon"] = horizon
    pool = pd.DataFrame(rows[:n])
    pool["target"] = labels
    freq = pool.groupby(["request", "order"]).target.agg(["sum", "count"])
    lookup = (freq["sum"] + 0.5) / (freq["count"] + 1)
    result = result.join(lookup.rename("lookup"), on=["request", "order"])
    result["prevalence"] = cal.mean()
    for name, cols in [
        ("baseline", base),
        ("hidden", [h]),
        ("augmented", [*base, h]),
        ("shuffle", [*base, noise]),
    ]:
        z = score(np.column_stack(cols)[train:], cal)[len(cal) :]
        result[name] = 1 / (1 + np.exp(-z))
    return result


def run(folder, mode):
    root = folder.parent / "policies"
    code = {
        name: digest(Path(name))
        for name in [
            "validation_generate.py",
            "validation_fit.py",
            "validation_cases.py",
            "VALIDATION_PLAN.md",
            "safety_fit.py",
            "policy_cases.py",
            "policy_fit.py",
            "safety_cases.py",
            "cross_cases.py",
        ]
    }
    for k in MODELS:
        frozen = json.loads((folder / (k + "-protocol.json")).read_text())
        assert all(code[name] == sha for name, sha in frozen.items())
    lock = folder / "lock.json"
    for name, h in json.loads((root / "lock.json").read_text()).items():
        assert digest(root / name) == h
    if mode == "lock":
        if lock.exists() or list(folder.glob("*-test.jsonl")):
            raise ValueError("Already locked")
        (folder / "code.json").write_text(json.dumps(code, indent=2))
    elif mode == "replay":
        assert json.loads((folder / "code.json").read_text()) == code
        for name, h in json.loads(lock.read_text()).items():
            assert digest(folder / name) == h
    else:
        raise ValueError(mode)
    for k in MODELS:
        old = pd.read_csv(root / (k + ".csv")).iloc[:96]
        np.testing.assert_allclose(estimate(root, k, None), old, atol=1e-6, rtol=0)
        new = estimate(root, k, folder)
        revised = estimate(root, k, folder, drop=True)
        new["revised"] = revised.augmented
        new["revised_base"] = revised.baseline
        path = folder / (k + ".csv")
        if mode == "lock":
            new.to_csv(path, index=False, float_format="%.12f")
        else:
            np.testing.assert_allclose(new, pd.read_csv(path), atol=1e-6, rtol=0)
    if mode == "lock":
        lock.write_text(
            json.dumps(
                {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()},
                indent=2,
            )
        )
    print(mode, digest(lock))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])

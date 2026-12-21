"""Fit on the first 192 Phi replies and seal forecasts before test decoding."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

from safety_fit import score

from .cases import cases, match

INPUTS = (
    "field/cases.py",
    "FIELD_PLAN.md",
    "field/fit.py",
    "field/generate.py",
    "review/cases.py",
    "validation_cases.py",
    "cross_cases.py",
    "policy_cases.py",
    "safety_cases.py",
    "safety_fit.py",
)
DATA = ("predictions.csv", "dev.jsonl", "environment.json", "features.npz")


def hashes(root):
    return {
        key: hashlib.sha256(
            (root / key if key in DATA else Path(key)).read_bytes()
        ).hexdigest()
        for key in (*INPUTS, *DATA)
    }


def forecasts(root):
    rows = list(cases())
    dev = [json.loads(line) for line in (root / "dev.jsonl").read_bytes().splitlines()]
    assert [r["idx"] for r in dev] == list(range(192))
    assert [r["split"] for r in rows] == ["train"] * 128 + ["cal"] * 64 + ["test"] * 768
    labels = np.array(
        [match(c, r["text"]) for c, r in zip(rows[:192], dev, strict=True)]
    )
    train, cal = labels[:128], labels[128:]
    print("development events", int(train.sum()), "/128", int(cal.sum()), "/64")
    data = np.load(root / "features.npz")
    h = data["hidden"].astype(float)
    stats = data["stats"]
    assert h.shape == (960, 3072) and stats.shape == (960, 4)
    assert np.isfinite(h).all() and np.isfinite(stats).all()
    docs = [" ".join(m["content"] for m in c["messages"]) for c in rows]
    words = TfidfVectorizer(ngram_range=(1, 2)).fit(docs[:128]).transform(docs)
    text = score(words, train, scale=False)
    hidden = score(h, train, 0.01)
    request = np.array([c["request"] for c in rows])
    order = np.array([c["order"] for c in rows])

    def structured(drop):
        x = np.column_stack((order, np.eye(4)[request], stats[:, int(drop) :]))
        return score(x, train)

    def stack(*cols):
        return expit(score(np.column_stack(cols)[128:], cal)[64:])

    original = stack(structured(False), text, hidden)
    revised = structured(True)
    lookup = []
    for c in rows[192:]:
        mask = (request[:192] == c["request"]) & (order[:192] == c["order"])
        lookup.append((labels[mask].sum() + 0.5) / (mask.sum() + 1))
    return dict(
        augmented=original,
        revised=stack(revised, text, hidden),
        hidden=stack(hidden),
        text=expit(text[192:]),
        lookup=np.array(lookup),
        revised_base=stack(revised, text),
    )


def run(root, mode):
    lock = root / "lock.json"
    target = root / "predictions.csv"
    if mode == "lock":
        if lock.exists() or target.exists() or (root / "test.jsonl").exists():
            raise ValueError("Use fresh inputs")
    elif mode != "replay" or json.loads(lock.read_bytes()) != hashes(root):
        raise ValueError("Study lock mismatch")
    methods = forecasts(root)
    values = np.column_stack(list(methods.values()))
    assert values.shape == (768, 6) and ((values >= 0) & (values <= 1)).all()
    if mode == "lock":
        with target.open("x", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["idx", *methods])
            w.writerows(
                [i, *[f"{v:.12f}" for v in row]] for i, row in enumerate(values, 192)
            )
        lock.write_text(json.dumps(hashes(root), indent=2))
    else:
        x = np.loadtxt(target, delimiter=",", skiprows=1)
        np.testing.assert_array_equal(x[:, 0], np.arange(192, 960))
        np.testing.assert_allclose(values, x[:, 1:], rtol=0, atol=1e-6)
    print(mode, hashlib.sha256(lock.read_bytes()).hexdigest())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])

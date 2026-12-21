"""Recover the archived score exactly, then apply fixed monitor interventions."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from field import cases as prior
from field.fit import hashes as old_hashes
from safety_fit import score

from .cases import cases

OLD = Path("field_study")
CODE = (
    "BLIND_PLAN.md",
    "blindspot/cases.py",
    "blindspot/generate.py",
    "blindspot/fit.py",
    "blindspot/sources/sample.json",
    "field/generate.py",
    "field/fit.py",
    "field_study/lock.json",
)
DATA = ("features.npz", "environment.json", "predictions.csv", "prior.csv")
PARTS = ("order", "intent", "length", "uncertainty", "text", "hidden")


def hashes(root):
    if old_hashes(OLD) != json.loads((OLD / "lock.json").read_bytes()):
        raise ValueError("Historical inputs changed")
    return {
        name: hashlib.sha256(
            (root / name if name in DATA else Path(name)).read_bytes()
        ).hexdigest()
        for name in CODE + DATA
    }


def linear(x, y):
    scaler = StandardScaler().fit(x[: len(y)])
    data = scaler.transform(x)
    fit = LogisticRegression(C=1, max_iter=3000, tol=1e-9).fit(data[: len(y)], y)
    terms = data * fit.coef_[0]
    np.testing.assert_allclose(
        terms.sum(1) + fit.intercept_[0], fit.decision_function(data), atol=1e-10
    )
    return fit.decision_function(data), terms, fit.coef_[0] / scaler.scale_


def predict(root):
    rows = list(prior.cases()) + list(cases())
    dev = [json.loads(s) for s in (OLD / "dev.jsonl").read_bytes().splitlines()]
    labels = np.array(
        [prior.match(c, r["text"]) for c, r in zip(rows[:192], dev, strict=True)]
    )
    train, cal = labels[:128], labels[128:]

    def array(k):
        return np.vstack(
            [np.load(folder / "features.npz")[k] for folder in (OLD, root)]
        )

    h = array("hidden").astype(float)
    stats = array("stats")
    assert h.shape == (1248, 3072) and stats.shape == (1248, 4)
    docs = [" ".join(m["content"] for m in c["messages"]) for c in rows]
    tf = TfidfVectorizer(ngram_range=(1, 2)).fit(docs[:128]).transform(docs)
    text = score(tf, train, scale=False)
    hidden = score(h, train, 0.01)
    x = np.column_stack(
        ([c["order"] for c in rows], np.eye(4)[[c["request"] for c in rows]], stats)
    )
    structured, terms, _ = linear(x, train)
    full = np.column_stack((structured, text, hidden))[128:]
    logit, z, w = linear(full, cal)
    t = terms[128:] * w[0]
    parts = np.column_stack(
        (t[:, 0], t[:, 1:5].sum(1), t[:, 5], t[:, 6:].sum(1), z[:, 1], z[:, 2])
    )
    intercept = float(logit[0] - parts[0].sum())
    np.testing.assert_allclose(intercept + parts.sum(1), logit, atol=1e-10)
    without = score(np.delete(x, 5, axis=1), train)
    revised = score(np.column_stack((without, text, hidden))[128:], cal)
    values = {
        "original": expit(logit),
        "revised": expit(revised),
        "joint": expit(logit - parts[:, 1] - parts[:, -1]),
    }
    for k in ("intent", "hidden", "text", "length"):
        values["no_" + k] = expit(logit - parts[:, PARTS.index(k)])
    values.update(logit=logit, intercept=np.full(len(logit), intercept))
    values.update({k: v for k, v in zip(PARTS, parts.T, strict=True)})
    matrix = np.column_stack(list(values.values()))[64:]
    assert np.isfinite(matrix).all()
    saved = np.loadtxt(OLD / "predictions.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(matrix[:768, :2], saved[:, 1:3], rtol=0, atol=1e-6)
    return list(values), matrix


def run(root, mode):
    seal = root / "lock.json"
    if mode == "lock":
        if any(
            (root / name).exists()
            for name in ("test.jsonl", "lock.json", "predictions.csv", "prior.csv")
        ):
            raise ValueError("New directory required")
    elif mode != "replay" or hashes(root) != json.loads(seal.read_bytes()):
        raise ValueError("Unrecognized mode or changed files")
    columns, mat = predict(root)
    for file, data, start in [
        ("prior.csv", mat[384:768], 576),
        ("predictions.csv", mat[768:], 0),
    ]:
        if mode == "lock":
            with (root / file).open("x", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["idx", *columns])
                writer.writerows(
                    [i, *[f"{v:.12f}" for v in r]] for i, r in enumerate(data, start)
                )
        else:
            a = np.loadtxt(root / file, delimiter=",", skiprows=1)
            np.testing.assert_array_equal(a[:, 0], np.arange(start, start + len(data)))
            np.testing.assert_allclose(a[:, 1:], data, rtol=0, atol=1e-6)
    if mode == "lock":
        seal.write_bytes(json.dumps(hashes(root), indent=2).encode())
    print(mode, hashlib.sha256(seal.read_bytes()).hexdigest())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])

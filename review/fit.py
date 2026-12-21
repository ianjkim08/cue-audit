"""Lock both checkpoints and the text comparator before decoding."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

import policy_cases
import validation_fit as engine
from safety_cases import match
from safety_fit import score

from .cases import cases, messages


def text_control(root):
    training = [c for c in policy_cases.cases() if c["split"] == "train"]
    test = list(cases())

    def join(items):
        return " ".join(m["content"] for m in items)

    train = [join(policy_cases.messages(c)) for c in training]
    target = [join(messages(c)) for c in test]
    matrix = TfidfVectorizer(ngram_range=(1, 2)).fit(train).transform(train + target)
    result = {"idx": [r["idx"] for r in test]}
    for key in policy_cases.MODELS:
        dev = [
            json.loads(line)
            for line in (root / f"{key}-dev.jsonl").read_bytes().splitlines()
        ]
        y = np.array([match(c["private"], dev[c["idx"]]["text"]) for c in training])
        result[key] = expit(score(matrix, y, scale=False)[len(y) :])
    return pd.DataFrame(result)


def run(folder, mode):
    lock = folder / "forecast-lock.json"
    if mode == "lock" and (lock.exists() or list(folder.glob("*-test.jsonl"))):
        raise ValueError("Use a fresh study directory")
    with patch.multiple(engine, new_cases=cases, altered=messages):
        engine.run(folder, mode)
    control = text_control(folder.parent / "policies")
    if mode == "lock":
        control.to_csv(folder / "text.csv", index=False, float_format="%.12f")
    else:
        np.testing.assert_allclose(
            control, pd.read_csv(folder / "text.csv"), atol=1e-6, rtol=0
        )
    names = [
        "REVIEW_PLAN.md",
        "review/cases.py",
        "review/infer.py",
        "review/fit.py",
        "validation_cases.py",
        "validation_generate.py",
        "validation_fit.py",
    ]
    files = {name: Path(name) for name in names}
    files.update({name: folder / name for name in ["lock.json", "text.csv"]})
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in files.items()
    }
    if mode == "lock":
        with lock.open("x") as fh:
            json.dump(hashes, fh, indent=2)
    elif json.loads(lock.read_bytes()) != hashes:
        raise ValueError("Forecast inputs changed")
    print("Combined forecast lock", hashlib.sha256(lock.read_bytes()).hexdigest())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])

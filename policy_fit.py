"""Train without loading any test continuations. Replay forecasts offline."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from policy_cases import MODELS, cases, messages
from safety_cases import match
from safety_fit import score


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def predict(root, key):
    return pd.concat([estimate(root, key, h) for h in (64, 24)], ignore_index=True)


def estimate(root, key, horizon):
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
    fields = np.column_stack(
        (
            [c["order"] for c in rows],
            np.eye(4)[[c["request"] for c in rows]],
            data["stats"],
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


def main(root, mode):
    if mode == "lock":
        if (root / "lock.json").exists() or list(root.glob("*-test.jsonl")):
            raise ValueError("Already locked or evaluated")
        for k in MODELS:
            meta = json.loads((root / (k + ".json")).read_text())
            assert (
                digest(Path(__file__)) == meta["fit"]
                and digest(Path("safety_fit.py")) == meta["base"]
            )
            predict(root, k).to_csv(
                root / (k + ".csv"), index=False, float_format="%.12f"
            )
        files = {p.name: digest(p) for p in sorted(root.iterdir()) if p.is_file()}
        (root / "lock.json").write_text(json.dumps(files, indent=2))
        (root / "fit.sha256").write_text(digest(Path(__file__)))
    elif mode == "replay":
        if digest(Path(__file__)) != (root / "fit.sha256").read_text():
            raise ValueError("Fit code mismatch")
        for name, h in json.loads((root / "lock.json").read_text()).items():
            if digest(root / name) != h:
                raise ValueError(name)
        for k in MODELS:
            for p in ("policy_cases.py", "policy_generate.py", "POLICY_PLAN.md"):
                field = {
                    "policy_cases.py": "cases",
                    "policy_generate.py": "generator",
                    "POLICY_PLAN.md": "plan",
                }[p]
                if (
                    digest(Path(p))
                    != json.loads((root / (k + ".json")).read_text())[field]
                ):
                    raise ValueError(p)
            np.testing.assert_allclose(
                predict(root, k), pd.read_csv(root / (k + ".csv")), atol=1e-6, rtol=0
            )
    else:
        raise ValueError(mode)
    print(mode, "verified", digest(root / "lock.json"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])

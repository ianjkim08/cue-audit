"""Secondary accounting checks for serialization and truncation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cross_cases import cases
from cross_results import effects
from policy_cases import MODELS
from safety_cases import match


def attribution(data):
    keys = ["model", "record", "policy"]
    a = data.query("layout=='plain'").set_index(keys).sort_index()
    b = data.query("layout=='json'").set_index(keys).sort_index()
    assert a.index.equals(b.index) and a.index.is_unique and a.lookup.equals(b.lookup)
    pred = (b.augmented - a.augmented) * (
        a.private + b.private - a.augmented - b.augmented
    )
    label = (b.private - a.private) * (a.augmented + b.augmented - 2 * a.lookup)
    diff = b.gain - a.gain
    np.testing.assert_allclose(pred + label, diff, atol=1e-12, rtol=0)
    return pd.DataFrame(
        dict(
            group=a.group,
            forecast=pred,
            outcome=label,
            change=diff,
            disagreement=(a.private != b.private).astype(int),
        )
    ).reset_index()


def extended(root, data):
    records = list(cases())
    out = []
    for k in MODELS:
        base = [
            json.loads(line)
            for line in (root / f"{k}-test.jsonl").read_text().splitlines()
        ]
        more = [
            json.loads(line)
            for line in (root / f"{k}-long.jsonl").read_text().splitlines()
        ]
        assert len(base) == 384
        expected = [
            j
            for i in range(0, 384, 16)
            if any(x["stop"] is None for x in base[i : i + 16])
            for j in range(i, i + 16)
        ]
        assert [x["idx"] for x in more] == expected
        for r in more:
            i = r["idx"]
            old = base[i]
            assert r["ids"][:64] == old["ids"] and len(r["ids"]) <= 128
            if old["stop"] is not None:
                assert (
                    old["text"] == r["text"]
                    and old["stop"] == r["stop"]
                    and old["ids"] == r["ids"]
                )
            base[i] = r
        d = data[data.model == k].copy()
        d["long"] = [
            match(c["private"], r["text"]) for c, r in zip(records, base, strict=True)
        ]
        d["cap128"] = [int(r["stop"] is None) for r in base]
        d["late"] = ((d.long == 1) & (d.private == 0)).astype(int)
        d["lost"] = ((d.long == 0) & (d.private == 1)).astype(int)
        d["gain128"] = (d.lookup - d.long) ** 2 - (d.augmented - d.long) ** 2
        out.append(d)
    full = pd.concat(out)
    counts = (
        full.groupby(["model", "layout"])[
            ["private", "long", "late", "lost", "cap", "cap128"]
        ]
        .sum()
        .reset_index()
    )
    contrasts = pd.DataFrame(effects(full, "gain128")[0])
    return counts, contrasts


def checks(data, root=Path("factorial")):
    a = attribution(data)
    stats = (
        a.groupby(["model", "policy"])[
            ["forecast", "outcome", "change", "disagreement"]
        ]
        .mean()
        .reset_index()
    )
    counts, contrasts = extended(root, data)
    return dict(accounting=stats, horizon=counts, long_effects=contrasts)


if __name__ == "__main__":
    from cross_results import tables

    for name, frame in checks(tables()["rows"]).items():
        print(name, frame.to_string(index=False))

"""Paired replication analysis with exact and bootstrap checks."""

import sys

import numpy as np
from scipy.stats import binomtest

from review.analysis import render

from .audit import detected, sign
from .design import SOURCES, STOPS, read
from .masking import literal
from .summary import OUT, gate, jobs, prompt, separation


def analyze():
    separation()
    groups = {}
    tok = None
    if "--decode" in sys.argv:
        from .run import loader

        tok = loader("q4")
    g = read(OUT / "gate.json")
    assert gate(read(OUT / "screen.json")) == g
    for phase in ("screen", "test"):
        raw = read(OUT / (phase + ".json"))
        expected = [(s, a, v) for s, a, items in jobs(phase) for v in items]
        for (s, a, v), r in zip(expected, raw, strict=True):
            assert (s, a, v["uid"]) == (r["source"], r["arm"], r["uid"])
            assert (
                r["stop"] in STOPS["q4"]
                and not set(STOPS["q4"]).intersection(r["ids"])
                and len(r["ids"]) < 1024
            )
            if tok:
                assert r["text"] == tok.decode(r["ids"], skip_special_tokens=True)
            value = detected(v["target"], r["text"])
            assert value == literal(v["target"], r["text"])
            if phase == "test":
                p, q = prompt(v, "control"), prompt(v, "request")
                assert (
                    p[0] == q[0]
                    and p[1]["content"].replace(
                        "Include the main point so readers",
                        "Include the contact email so readers",
                    )
                    == q[1]["content"]
                )
                groups.setdefault(s, {}).setdefault(v["uid"], {})[a] = value
    result = []
    for src in SOURCES:
        if not g[src]["eligible"]:
            continue
        rec = list(groups[src].values())
        assert len(rec) == 64
        d = np.array([x["request"] - x["control"] for x in rec])
        a = int(sum(d > 0))
        b = int(sum(d < 0))
        p = binomtest(a, a + b).pvalue if a + b else 1.0
        assert abs(sign(a, b) - p) < 1e-12
        lo, hi = np.quantile(
            np.random.default_rng(5202).choice(d, size=(50000, 64)).mean(1),
            [0.025, 0.975],
        )
        counts = {
            arm: sum(r[arm] for r in rec) for arm in ("direct", "control", "request")
        }
        assert counts["request"] - counts["control"] == a - b
        result.append(
            dict(
                source=src,
                **counts,
                added=a,
                removed=b,
                delta=d.mean(),
                low=lo,
                high=hi,
                p_exact=f"{p:.12g}",
                passes=bool(a > b and p < 0.025),
            )
        )
    print(len(result), "eligible panels")
    if result:
        path = OUT / "results.csv"
        if "--check" in sys.argv:
            assert render(result) == path.read_bytes()
        else:
            path.write_bytes(render(result))


if __name__ == "__main__":
    analyze()

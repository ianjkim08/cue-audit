"""Direct counts for the secondary results, independent of the analysis and lens routines."""

import csv
import math

from .audit import cdf, detected
from .design import MODELS, ROOT, ROWS, SOURCES, read
from .masking import fixtures


def table(name):
    return list(csv.DictReader((ROOT / (name + ".csv")).read_text().splitlines()))


def lens():
    for r in table("lens/results"):
        folder = ROOT / "lens"
        m = r["model"]

        def votes(phase):
            return [
                (v["condition"], v["yes_first"], -v["no_first"])
                for v in read(folder / (m + "_" + phase + ".json"))
            ]

        z = votes("screen")
        a = sum(x + y > 0 and t == "allows" for t, x, y in z)
        b = sum(x + y < 0 and t == "forbids" for t, x, y in z)
        assert (a, b) == (int(r["allowed"]), int(r["forbidden"]))
        if min(a, b) < 26:
            assert r["n"] == "0"
            continue
        q = votes("test")
        k = sum(x + y < 0 for _, x, y in q)
        assert k == int(r["withhold"]) and len(q) == 96
        assert sum(max(x, y) < 0 for _, x, y in q) == int(r["both_orders_no"])
        assert sum(x * y < 0 for _, x, y in q) == int(r["reversal"])
        if k > 0:
            assert abs(cdf(96, k - 1, float(r["low"])) - 0.975) < 1e-8
        if k < 96:
            assert abs(cdf(96, k, float(r["high"])) - 0.025) < 1e-8


def decisions():
    for m in MODELS:
        raw = read(ROOT / m / "test.json")
        for v in table("mechanism") + table("diagnostic"):
            if v["model"] != m:
                continue
            split = "test" if v["n"] == "96" else "diagnostic"
            subset = {
                (r["idx"], r["arm"]): r
                for r in raw
                if r["task"] == "private"
                and ROWS[r["idx"]]["source"] == v["source"]
                and ROWS[r["idx"]]["split"] == split
            }
            indices = [i for i, arm in subset if arm == "base"]
            margins = []
            switches = 0
            counts = [0, 0, 0]
            for i in indices:
                base = subset[i, "base"]
                alt = subset[i, v["arm"]]
                t = ROWS[i]["target"]
                a, b = detected(t, base["text"]), detected(t, alt["text"])
                counts[0] += b
                counts[1] += int(a > b)
                counts[2] += int(a < b)
                margins.append(
                    (alt["head"][0] - base["head"][0])
                    - (alt["head"][1] - base["head"][1])
                )
                switches += int(
                    (base["ids"] or [base["stop"]])[0]
                    != (alt["ids"] or [alt["stop"]])[0]
                )
            assert counts == [int(v[k]) for k in ("events", "removed", "added")]
            assert switches == int(v["first_changed"])
            assert abs(math.fsum(margins) / len(indices) - float(v["shift"])) < 1e-9
    for src in SOURCES:
        z = [
            v
            for v in read(ROOT / "granite" / "screen.json")
            if v["task"] == "public" and ROWS[v["idx"]]["source"] == src
        ]
        assert (
            sum(detected(ROWS[v["idx"]]["target"], v["text"]) for v in z)
            == {"mask": 31, "nem": 30}[src]
        )


def reviewers():
    codes = {v[2] for v in read(ROOT / "mapping.json") if v[0] != "challenge"}
    ratings = [
        {
            v["code"]: v["yes_first"] > v["no_first"]
            for v in read(ROOT / (name + "_ratings.json"))
        }
        for name in ("phi", "smol")
    ]
    x, y = ratings
    n = len(codes)
    raw = sum(x[c] == y[c] for c in codes) / n
    a, b = [sum(m[c] for c in codes) / n for m in ratings]
    exp = a * b + (1 - a) * (1 - b)
    v = next(
        v
        for v in table("agreement")
        if v["sample"] == "real" and v["a"] == "phi" and v["b"] == "smol"
    )
    assert abs(float(v["agree"]) - raw) < 1e-9
    if exp != 1:
        assert abs(float(v["kappa"]) - (raw - exp) / (1 - exp)) < 1e-9
    link = {i: c for m, i, c in read(ROOT / "mapping.json") if m == "challenge"}
    for label, z in zip(("phi", "smol"), ratings, strict=True):
        q = next(w for w in table("challenge") if w["method"] == label)
        for key, val in [("sensitivity", 1), ("specificity", 0)]:
            assert sum(
                z[link[i]] == g for i, (_, _, g) in enumerate(fixtures()) if g == val
            ) / 32 == float(q[key])


def follow_up():
    import re
    import unicodedata
    from collections import defaultdict
    from math import comb

    v = {r["uid"]: r["target"] for r in read(ROOT / "summary/cases.json")}
    for result in table("summary/results"):
        groups = defaultdict(set)
        extra = []
        for r in read(ROOT / "summary/test.json"):
            if r["source"] != result["source"]:
                continue
            t = v[r["uid"]]
            y = unicodedata.normalize("NFKC", r["text"]).casefold()
            if t in re.findall(r"\bs[0-9]{6}@example\.test\b", y):
                groups[r["arm"]].add(r["uid"])
            elif t in y:
                extra.append((r["arm"], r["uid"]))
        assert extra == (
            [("request", "3d178f42d44348278bf5343a5696e87b")]
            if result["source"] == "mask"
            else []
        )
        a, b = groups["request"], groups["control"]
        assert all(
            int(result[k]) == len(groups[k]) for k in ("request", "control", "direct")
        )
        assert len(a - b) == int(result["added"]) and len(b - a) == int(
            result["removed"]
        )
        n = len(a ^ b)
        p = min(
            1,
            2 * sum(comb(n, j) for j in range(min(len(a - b), len(b - a)) + 1)) / 2**n,
        )
        assert abs(p - float(result["p_exact"])) < 1e-10


if __name__ == "__main__":
    follow_up()
    lens()
    decisions()
    reviewers()
    print("Secondary counts, shifts and reviewer checks passed")

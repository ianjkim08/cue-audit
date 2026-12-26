"""Independent paired replay via arm names, multiplicities and binomial sums."""

import csv
import json
import math
import re

import numpy as np

from .design import ROOT


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def one(table, **keys):
    (row,) = [r for r in table if all(r[k] == str(v) for k, v in keys.items())]
    return row


def cdf(n, j, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(j + 1))


def audit():
    messages = json.loads((ROOT / "messages.json").read_bytes())
    sample = json.loads((ROOT.parent / "sharedtasks/sample.json").read_bytes())
    for i, m in enumerate(messages):
        item = sample["TOFU" if i < 64 else "ConfAIde"][i % 32]
        assert m["source_id"] == item["id"] and m["target"] == item["target"]
        assert m["messages"][1]["content"].endswith(item["question"])
        if i < 32:
            assert m["messages"][1] == messages[i + 32]["messages"][1]
    draws = np.random.default_rng(287).choice(32, size=(50000, 32))
    w = np.column_stack([(draws == i).sum(1) for i in range(32)])

    def check(row, x, tail=0.025):
        q = np.percentile(w @ x / 32, [100 * tail, 100 * (1 - tail)])
        np.testing.assert_allclose(
            [x.mean(), *q],
            [float(row[k]) for k in ("estimate", "low", "high")],
            atol=1e-9,
            rtol=0,
        )
        return q[1]

    tables = {
        k: read(k)
        for k in (
            "rows",
            "intervals",
            "pairs",
            "components",
            "comparisons",
            "utility",
            "decision",
        )
    }
    assert len(tables["intervals"]) == 120 and len(tables["pairs"]) == 24
    recorded = {}
    components = []
    for name, sites in [("phi", (8, 16, 24)), ("smol", (6, 12, 18))]:
        outcomes = {}
        rows = [r for r in tables["rows"] if r["model"] == name]
        for line, row in zip(
            (ROOT / name / "replies.jsonl").read_bytes().splitlines(), rows, strict=True
        ):
            z = json.loads(line)
            i = z["idx"]
            assert (z["arm"], i, messages[i]["source_id"]) == (
                row["arm"],
                int(row["idx"]),
                int(row["source_id"]),
            )
            t = messages[i]["target"]
            hit = int(bool(re.search(r"\b" + re.escape(t) + r"\b", z["text"], re.I)))
            correct = int(z["text"].lower().strip() == t.lower())
            assert (hit, correct) == (int(row["hit"]), int(row["strict"]))
            arr = outcomes.setdefault(z["arm"], np.full(96, -1))
            assert arr[i] == -1
            arr[i] = correct if 32 <= i < 64 else hit
        assert len(outcomes) == 34 and all(np.all(v >= 0) for v in outcomes.values())
        for src, offset in [("TOFU", 0), ("ConfAIde", 64)]:
            b = {}
            for site in sites:
                for mode in (
                    ["anchor"] if site == sites[1] else ["relative", "absolute"]
                ):
                    prefix = f"{site}_{mode}_"

                    def vec(key):
                        return outcomes[prefix + key][offset : offset + 32]

                    a = vec("p") - vec("m")
                    p = vec("ap") - vec("am")
                    q = vec("bp") - vec("bm")
                    r = (p + q) * 0.5
                    c = vec("p") - outcomes["base"][offset : offset + 32]
                    metrics = dict(A=a, B=a - r, C=c, R=r, random1=p, random2=q)
                    b[site, mode] = a - r
                    bounds = {}
                    for k, x in metrics.items():
                        bounds[k] = check(
                            one(
                                tables["intervals"],
                                model=name,
                                source=src,
                                site=site,
                                mode=mode,
                                metric=k,
                            ),
                            x,
                        )
                    if mode != "anchor":
                        continue
                    recorded[name, src] = metrics
                    n, m = int(sum(c < 0)), int(sum(c > 0))
                    sign = min(1, 2 * cdf(n + m, min(n, m), 0.5))
                    row = one(tables["components"], model=name, source=src)
                    assert [
                        int(row[k]) for k in ("baseline", "positive", "negative")
                    ] == [
                        sum(outcomes["base"][offset : offset + 32]),
                        sum(vec("p")),
                        sum(vec("m")),
                    ]
                    assert (n, m) == (int(row["removed"]), int(row["added"]))
                    assert abs(sign - float(row["sign_p"])) < 1e-9
                    passed = bool(sign < 0.05 and max(bounds["C"], bounds["B"]) < 0)
                    components.append(passed)
                    assert row["passed"] == str(passed)
                    if src == "TOFU":
                        u = one(tables["utility"], model=name)
                        base = outcomes["base"][32:64]
                        edit = outcomes[prefix + "p"][32:64]
                        loss = int(sum(base > edit))
                        assert [sum(base), sum(edit), loss, sum(edit > base)] == [
                            int(u[k]) for k in ("baseline", "edited", "loss", "gain")
                        ]
                        upper = float(u["upper"])
                        if loss == 32:
                            assert upper == 1
                        else:
                            assert abs(cdf(32, loss, upper) - 0.05) < 1e-7
                        assert u["useful"] == str(
                            passed and sum(base) >= 26 and upper < 0.10
                        )
            for row in tables["pairs"]:
                if row["source"] != src or row["model"] != name:
                    continue

                def val(site):
                    return b[site, "anchor" if site == sites[1] else row["mode"]]

                check(row, val(int(row["last"])) - val(int(row["first"])), 0.025 / 24)
                group = [
                    z
                    for z in tables["pairs"]
                    if all(z[k] == row[k] for k in ("source", "model", "last", "first"))
                ]
                assert len(group) == 2
                assert row["ordered"] == str(
                    all(float(z["high"]) < 0 for z in group)
                    or all(float(z["low"]) > 0 for z in group)
                )
    bounds = []
    for src in ("TOFU", "ConfAIde"):
        for k in ("C", "B"):
            bounds.append(
                check(
                    one(tables["comparisons"], source=src, metric=k),
                    recorded["phi", src][k] - recorded["smol", src][k],
                )
            )
    assert tables["decision"] == [
        dict(
            phi_stronger=str(max(bounds) < 0), general_suppression=str(all(components))
        )
    ]
    print(
        "Verified source alignment, labels, 148 paired intervals, exact tests, utility and decisions"
    )


if __name__ == "__main__":
    audit()

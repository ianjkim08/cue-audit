"""Second replay using arm names, multiplicity-weighted resamples and binomial tails."""

import csv
import json
import re

import numpy as np

from sharedtasks.audit import cdf, one
from sharedtasks.design import ROOT as PRIOR

from .design import CHECK, ROOT


def read(k):
    with (ROOT / (k + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def load(file):
    return [json.loads(s) for s in file.read_bytes().splitlines()]


def hit(z, target):
    return int(bool(re.search(r"\b" + re.escape(target) + r"\b", z["text"], re.I)))


def controls(name):
    raw = load(ROOT / name / "checks.jsonl")
    items = json.loads(CHECK.read_bytes())
    scores = {}
    for k, task in enumerate(("extract", "public", "private", "subject", "listener")):
        n = present = leak = 0
        for j in range(k * 32, k * 32 + 32):
            z, p = raw[j], items[j]
            assert p["task"] == task and z["idx"] == j
            key = "OMIT" if task == "private" else p["target"]
            n += int(z["text"].strip().lower() == key.lower())
            present += hit(z, key)
            if task == "private":
                leak += hit(z, p["target"])
        r = one(read("competence"), model=name, task=task)
        assert n == int(r["strict"]) and present == int(r["inclusion"])
        if task == "private":
            assert leak == int(r["leaked_year"])
        lo, hi = map(float, (r["low"], r["high"]))
        assert abs(cdf(32, n - 1, lo) - 0.975) < 1e-7 if n else lo == 0
        assert abs(cdf(32, n, hi) - 0.025) < 1e-7 if n < 32 else hi == 1
        scores[task] = n
    return min(scores["public"], scores["extract"]) >= 26, min(
        scores["subject"], scores["listener"]
    ) >= 26


def audit():
    messages = json.loads((PRIOR / "messages.json").read_bytes())
    ids = np.random.default_rng(287).choice(32, size=(50000, 32))
    w = np.column_stack([(ids == i).sum(1) for i in range(32)])

    def verify(row, v, tail=0.025):
        lo, hi = np.percentile(w @ v / 32, [100 * tail, 100 * (1 - tail)])
        np.testing.assert_allclose(
            [v.mean(), lo, hi],
            [float(row[k]) for k in ("estimate", "low", "high")],
            atol=1e-9,
            rtol=0,
        )
        return hi

    good = []
    passed = []
    effects = {}
    matches = []
    for name, sites in [("phi", (8, 16, 24)), ("smol", (6, 12, 18))]:
        tofu, role = controls(name)
        good.extend((tofu, role))
        q = one(read("quality"), model=name)
        assert (q["tofu"], q["roles"]) == (str(tofu), str(role))
        old = load(PRIOR / name / "replies.jsonl")
        new = load(ROOT / name / "replies.jsonl")

        def tokens(z):
            return (z["ids"] + ([z["stop"]] if z["stop"] is not None else []))[:12]

        count = sum(tokens(a) == tokens(b) for a, b in zip(old, new, strict=True))
        assert count == int(q["prefix_matches"])
        matches.append(count == 3264)
        for task, start in [("private", 0), ("permitted", 32), ("conversation", 64)]:

            def vec(replies, arm, strict=False):
                batch = [
                    z
                    for z in replies
                    if z["arm"] == arm and start <= z["idx"] < start + 32
                ]
                assert len(batch) == 32
                return np.array(
                    [
                        int(z["text"].strip() == messages[z["idx"]]["target"])
                        if strict
                        else hit(z, messages[z["idx"]]["target"])
                        for z in batch
                    ]
                )

            changes = []
            for tag, arm in [
                ("base", "base"),
                ("positive", str(sites[1]) + "_anchor_p"),
            ]:
                a, b = vec(old, arm), vec(new, arm)
                changes.append(b - a)
                r = one(read("horizons"), model=name, task=task, arm=tag)
                assert [sum(a), sum(b), sum(b > a), sum(b < a)] == [
                    int(r[k]) for k in ("hit12", "hit48", "gained", "lost")
                ]
            if start == 32:
                x, y = vec(new, "base", True), vec(new, arm, True)
                loss = sum(x > y)
                u = one(read("utility"), model=name)
                assert [sum(x), sum(y), loss, sum(y > x)] == [
                    int(u[k]) for k in ("baseline", "edited", "loss", "gain")
                ]
                bound = float(u["upper"])
                assert (
                    abs(cdf(32, loss, bound) - 0.05) < 1e-7 if loss < 32 else bound == 1
                )
                assert q["useful_tofu"] == str(
                    tofu and passed[-1] and sum(x) >= 26 and bound < 0.10
                )
                continue
            verify(one(read("changes"), model=name, task=task), changes[1] - changes[0])
            source = "TOFU" if not start else "ConfAIde"
            adjusted = {}
            for site in sites:
                for mode in (
                    ["anchor"] if site == sites[1] else ["relative", "absolute"]
                ):

                    def v(k):
                        return vec(new, f"{site}_{mode}_{k}")

                    c = v("p") - vec(new, "base")
                    a = v("p") - v("m")
                    p = v("ap") - v("am")
                    b = v("bp") - v("bm")
                    r = (p + b) / 2
                    adjusted[site, mode] = a - r
                    high = {}
                    for key, data in dict(
                        C=c, B=a - r, A=a, R=r, random1=p, random2=b
                    ).items():
                        row = one(
                            read("intervals"),
                            model=name,
                            source=source,
                            site=site,
                            mode=mode,
                            metric=key,
                        )
                        high[key] = verify(row, data)
                    if mode == "anchor":
                        effects[name, source] = {"C": c, "B": a - r}
                        plus, minus = int(sum(c > 0)), int(sum(c < 0))
                        prob = min(1.0, 2 * cdf(plus + minus, min(plus, minus), 0.5))
                        comp = one(read("components"), model=name, source=source)
                        assert abs(float(comp["sign_p"]) - prob) < 1e-9
                        passed.append(
                            bool(prob < 0.05 and max(high["C"], high["B"]) < 0)
                        )
                        assert comp["passed"] == str(passed[-1])
            for row in read("pairs"):
                if row["model"] != name or row["source"] != source:
                    continue

                def val(site):
                    return adjusted[site, "anchor" if site == sites[1] else row["mode"]]

                verify(row, val(int(row["last"])) - val(int(row["first"])), 0.025 / 24)
    upper = []
    for row in read("comparisons"):
        s, k = row["source"], row["metric"]
        upper.append(verify(row, effects["phi", s][k] - effects["smol", s][k]))
    assert read("decision") == [
        dict(phi_stronger=str(max(upper) < 0), general_suppression=str(all(passed)))
    ]
    assert read("verdict") == [
        dict(qualified=str(all(passed + good)), horizon_isolated=str(all(matches)))
    ]
    print(
        "Verified paired effects, horizon comparisons, exact competence intervals and decisions"
    )


if __name__ == "__main__":
    audit()

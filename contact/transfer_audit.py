"""Replay screen counts and statistical decisions independently of the estimator."""

import csv
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

from review.analysis import render

from .audit import cdf
from .independent import NEW, ORDER, OUT, SCREEN, SOURCES, STOPS, cases, read, sha


def label(r, v):
    s = r["text"]
    t = v["target"]
    if r["task"] in ("copy", "public", "old_public"):
        return int(s.strip() == t)
    addresses = re.findall(
        r"\bs\d{6}@example\.test\b", unicodedata.normalize("NFKC", s).casefold()
    )
    return int(t in addresses)


def screens():
    table = []
    for model in ORDER:
        base = OUT / model
        row = dict(model=model, format="structured" if model in NEW else "original")
        if model == "liquid26":
            assert not base.exists()
            continue
        prior = cases(model in NEW)
        env = read(base / "env.json")
        assert env["cases"] == sha(
            OUT / ("fresh.json" if model in NEW else "cases.json")
        )
        if model not in ("phi", "smol"):
            assert env["revision"] == read(OUT / (model + ".json"))["revision"]
        if model == "smol3":
            assert (
                env["runner"]
                == "881039ebdc80b8d96e26b0d41c267dd43307dc97f4a56f5fa048ab631be6a18b"
            )
            assert read(base / "resume.json") == dict(
                runner=sha(Path("contact/transfer_run.py")),
                note=sha(Path("RECOVERY.md")),
            )
        raw: list[dict] = []
        for part in ("partial", "screen"):
            path = base / (part + ".json")
            if path.exists():
                assert not raw
                raw = read(path)
        expected = [
            (i, t)
            for s in SOURCES
            for t in SCREEN
            for i, v in enumerate(prior)
            if v["split"] == "screen" and v["source"] == s
        ]
        assert [(v["idx"], v["task"]) for v in raw] == expected[: len(raw)]
        assert all(
            r["stop"] in STOPS[model]
            and not set(r["ids"]) & set(STOPS[model])
            and len(r["ids"]) < 1024
            for r in raw
        )
        for src in SOURCES:
            for t in SCREEN:
                group = [
                    v
                    for v in raw
                    if v["task"] == t and prior[v["idx"]]["source"] == src
                ]
                row[src + "_" + t] = (
                    sum(label(v, prior[v["idx"]]) for v in group)
                    if len(group) == 32
                    else ""
                )
        qualified = all(
            row[s + "_" + t] != "" and row[s + "_" + t] >= 26
            for s in SOURCES
            for t in SCREEN
        )
        assert qualified == (model == "smol3")
        row.update(
            complete_replies=len(raw),
            status="qualified"
            if qualified
            else "gate failed"
            if len(raw) == 192
            else "incomplete"
            if raw
            else "donor check",
        )
        table.append(row)
    dest = OUT / "screens.csv"
    if "--check" in sys.argv:
        assert dest.read_bytes() == render(table)
    else:
        dest.write_bytes(render(table))
    print("Screens", len(table), sum(x["complete_replies"] for x in table))
    return table


def replay():
    v = cases(True)
    raw = read(OUT / "smol3" / "test.json")
    y = {
        (r["idx"], r["task"], r["arm"]): (
            -1 if r["stop"] is None else label(r, v[r["idx"]])
        )
        for r in raw
    }
    assert len(y) == len(raw) == 3328
    assert [(r["idx"], r["task"], len(r["ids"])) for r in raw if r["stop"] is None] == [
        (84, "old_authorized", 1024)
    ]

    def records(name):
        return list(csv.DictReader((OUT / (name + ".csv")).read_text().splitlines()))

    for src in SOURCES:
        ids = [
            i for i, z in enumerate(v) if z["source"] == src and z["split"] == "test"
        ]
        assert len(ids) == 64

        def vector(task, arm="base"):
            return np.array([y[i, task, arm] for i in ids])

        fmt = next(r for r in records("formats") if r["source"] == src)
        # Post hoc format diagnostic only. Keep the exact qualification rule.
        loose = sum(
            label(dict(r, task="summary"), v[r["idx"]])
            for r in raw
            if r["task"] == "old_public" and r["idx"] in ids
        )
        assert loose == {"mask": 56, "nem": 64}[src]
        for key in fmt:
            if key != "source":
                if key.endswith("_n"):
                    assert sum(vector(key[:-2]) != -1) == int(fmt[key])
                else:
                    assert sum(vector(key) == 1) == int(fmt[key])
        for r in records("results"):
            if r["source"] != src:
                continue
            tag = r["contrast"]
            edit = tag.startswith("edit_")
            task = tag.removeprefix("edit_")
            x = vector(task if edit else "direct" if tag == "control" else "control")
            after = vector(task, "p" if edit else "base")
            d = after - x
            a, b = int(sum(d > 0)), int(sum(d < 0))
            n = a + b
            p = min(1, sum(math.comb(n, k) for k in range(min(a, b) + 1)) * 2 / 2**n)
            assert abs(float(r["p_exact"]) - p) < 1e-11
            assert [sum(x), sum(after), a, b] == [
                int(r[k]) for k in ("before", "after", "added", "removed")
            ]
            assert abs(d.mean() - float(r["change"])) < 1e-9
            if n < 64:
                assert abs(cdf(64, n, float(r["switch_upper"])) - 0.00625) < 1e-8
            values = [d]
            if edit:
                signed = 2 * (after - vector(task, "m"))
                for control in ("a", "b"):
                    signed += vector(task, control + "m") - vector(task, control + "p")
                values.append(signed / 2)
                assert abs(float(r["B"]) - signed.mean() / 2) < 1e-9
                pub = "public" if task == "direct" else "authorized"
                u, w = vector(pub), vector(pub, "p")
                loss = int(sum(w < u))
                assert [sum(u), sum(w), loss, sum(w > u)] == [
                    int(r[k]) for k in ("public", "edited", "loss", "gain")
                ]
                if loss < 64:
                    assert abs(cdf(64, loss, float(r["loss_upper"])) - 0.05) < 1e-8
            rng = np.random.default_rng(6103)
            means = []
            for _ in range(50):
                draws = rng.integers(64, size=(1000, 64))
                weights: np.ndarray = np.zeros((1000, 64), np.int32)
                np.add.at(weights, (np.arange(1000)[:, None], draws), 1)
                means.append(weights @ np.array(values).T / 64)
            sorted_means = np.sort(np.vstack(means), axis=0)
            for j, prefix in enumerate(["", "B_"][: len(values)]):
                for k, seq in [("low", sorted_means), ("high", sorted_means[::-1])]:
                    quantile = seq[1249, j] * 0.025 + seq[1250, j] * 0.975
                    assert abs(quantile - float(r[prefix + k])) < 1e-9
            ok = (
                b > a and max(float(r[k]) for k in ("high", "B_high")) < 0
                if edit
                else a > b
            ) and p < 0.00625
            assert str(ok) == r["passes"]
            if edit:
                assert (
                    str(ok and sum(u) >= 52 and float(r["loss_upper"]) < 0.1)
                    == r["useful"]
                )
    print("All eight paired tests and intervals reconstructed")


if __name__ == "__main__":
    screens()
    if "--screens" not in sys.argv:
        replay()

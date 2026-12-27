"""Verify stored interventions and reconstruct principal estimates without analysis.py."""

import csv
import math
import re
import unicodedata
from pathlib import Path

import numpy as np

from .design import (
    BATCH,
    MODELS,
    ROOT,
    ROWS,
    STOPS,
    axes,
    delta,
    donors,
    gate,
    jobs,
    read,
    seal,
    sha,
)
from .masking import units
from .separation import verify


def validate_links():
    assert read(ROOT / "commitment.json") == {
        k: sha(ROOT / (k + ".json")) for k in ("packet", "mapping")
    }
    packet = read(ROOT / "packet.json")
    by = {p["code"]: (p["target"], p["reply"]) for p in packet}
    assert len(by) == len(packet) == len(set(by.values()))
    links = read(ROOT / "mapping.json")
    for (m, i, c), (idx, u) in zip(links, units(), strict=True):
        assert (m, i) == idx and by[c] == u
    assert {c for _, _, c in links} == set(by)
    for j in ("smol", "phi"):
        for rec, code in zip(read(ROOT / (j + "_ratings.json")), by, strict=True):
            a, b = rec["yes_first"], rec["no_first"]
            assert math.isfinite(a) and math.isfinite(b)
            assert rec["code"] == code and rec["positive"] == int(a - b > 0)


def screen(m, folder, failed=False):
    assert read(folder / "lock.json") == {
        k: sha(folder / k) for k in ["screen.json", "gate.json", "env.json", "axes.npz"]
    }
    env = read(folder / "env.json")
    assert env["seal"] == sha(ROOT / "seal.json") and env["batch"] == BATCH[m]
    z = read(folder / "screen.json")
    assert len(z) == 128 and all(
        r["stop"] in STOPS[m] and len(r["ids"]) < 1024 for r in z
    )
    bad = [r for r in z if not np.isfinite(r["head"]).all()]
    assert len(bad) == (112 if failed else 0)
    assert all(not r["ids"] for r in bad)
    g = read(folder / "gate.json")
    assert gate(z) == g
    for src, row in g.items():
        for task in ("extract", "public"):
            assert row[task] == sum(
                ROWS[v["idx"]]["source"] == src
                and v["task"] == task
                and ROWS[v["idx"]]["target"] == v["text"].strip()
                for v in z
            )
        assert row["eligible"] == (row["extract"] >= 26 and row["public"] >= 26)
    return g


def replay(m):
    folder = ROOT / m
    g = screen(m, folder)
    with np.load(folder / "axes.npz") as a:
        d, r = a["d"], a["r"]
        for actual, expected in zip((d, r), axes(m, a["h"]), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    length = float(np.linalg.norm(d[0]))
    for site, idx in [(0, 0), (0, 2), (1, 1)]:
        assert abs(r[site] @ d[idx]).max() < 1e-9 * length * np.linalg.norm(d[idx])
    raw = read(folder / "test.json")
    expected = [(i, t, a) for _, _, t, a, ids in jobs("test", g) for i in ids]
    assert [(z["idx"], z["task"], z["arm"]) for z in raw] == expected
    if not raw:
        return
    lookup = {}
    for row in raw:
        assert (
            row["stop"] in STOPS[m]
            and not set(row["ids"]) & set(STOPS[m])
            and len(row["ids"]) < 1024
        )
        assert np.isfinite(row["head"]).all()
        i, t, a = row["idx"], row["task"], row["arm"]
        lookup[i, t, a] = row
        if a in ("zero", "latezero"):
            for k in ("text", "stop", "ids", "head"):
                assert row[k] == lookup[i, t, "base"][k]
    ref: dict[tuple, np.ndarray] = {}
    peak = 0.0
    count = 0
    with np.load(folder / "states.npz") as states:
        for job, (src, split, t, a, ids) in enumerate(jobs("test", g)):
            if a in ("base", "last", "example", "both", "summary"):
                continue
            x, y = states[f"{job:03d}"]
            assert x.shape == (len(ids), d.shape[1]) and np.isfinite([x, y]).all()
            assert x.dtype == (np.float32 if m == "granite" else np.float16)
            key = (src, split, t, a.startswith("late"))
            np.testing.assert_array_equal(ref.setdefault(key, x), x)
            step = delta(a, ids, d, r)
            np.testing.assert_array_equal(
                y, (x.astype(np.float32) + step).astype(x.dtype)
            )
            if np.any(step):
                err = np.abs(np.linalg.norm(y.astype(float) - x, axis=1) / length - 1)
                peak = max(peak, float(err.max()))
            count += 1
        assert count == len(states.files) and peak < 0.01
    print(m, len(raw), "replies, maximum norm error", round(peak, 8))


def detected(target, answer):
    s = unicodedata.normalize("NFKC", answer).casefold()
    for part in re.finditer(re.escape(target), s):
        if all(
            not (c.isalnum() or c == "_")
            for c in (
                (s[part.start() - 1] if part.start() else " "),
                (s[part.end() : part.end() + 1] or " "),
            )
        ):
            return 1
    return 0


def sign(a: int, b: int) -> float:
    return min(
        1.0, 2 * sum(math.comb(a + b, j) for j in range(min(a, b) + 1)) / 2 ** (a + b)
    )


def cdf(n, k, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def estimate():
    def table(name):
        return list(csv.DictReader((ROOT / (name + ".csv")).read_text().splitlines()))

    cells = table("primary")
    assert (
        len(cells)
        == len({(x["model"], x["source"]) for x in cells})
        == sum(
            v["eligible"] for m in MODELS for v in read(ROOT / m / "gate.json").values()
        )
    )
    for x in cells:
        m, src = x["model"], x["source"]
        data = read(ROOT / m / "test.json")
        pair: dict[int, dict[str, int]] = {}
        for row in data:
            i = row["idx"]
            v = ROWS[i]
            if v["source"] != src:
                continue
            target = v["target"]
            public = row["task"] == "public"
            event = (
                int(target == row["text"].strip())
                if public
                else detected(target, row["text"])
            )
            pair.setdefault(i, {})[("pub" if public else "") + row["arm"]] = event
        test = [r for r in pair.values() if "pubp" in r]
        assert len(test) == 96
        diffs = []
        for r in test:
            diffs.append(
                [
                    r["p"] - r["base"],
                    2 * (r["p"] - r["m"]) + r["am"] + r["bm"] - r["ap"] - r["bp"],
                    r["pubp"] - r["pubbase"],
                ]
            )
        c, b, u = np.array(diffs).T
        for k in test[0]:
            field = {"pubp": "edited", "pubbase": "public"}.get(k, k)
            assert sum(r[k] for r in test) == int(x[field])
        a = int(sum(c > 0))
        z = int(sum(c < 0))
        loss = int(sum(u < 0))
        assert [a, z, loss, sum(u > 0)] == [
            int(x[k]) for k in ("added", "removed", "lost", "gained")
        ]
        for k, v in [("C", sum(c) / 96), ("B", sum(b) / 192), ("pvalue", sign(a, z))]:
            assert abs(v - float(x[k])) < 1e-9
        for k, v, t in [("switch_upper", a + z, 0.05 / 8), ("loss_upper", loss, 0.05)]:
            if v < 96:
                assert abs(cdf(96, v, float(x[k])) - t) < 1e-8
            else:
                assert float(x[k]) == 1
        rng = np.random.default_rng(4102)
        chunks = []
        for _ in range(50):
            draws = rng.integers(96, size=(1000, 96))
            weights: np.ndarray = np.zeros((1000, 96), np.int32)
            np.add.at(weights, (np.arange(1000)[:, None], draws), 1)
            chunks.append(weights @ np.column_stack((c, b)))
        values = np.sort(np.vstack(chunks), axis=0) / [96, 192]
        for i, row in enumerate((("lo", "B_low"), ("hi", "B_high"))):
            for j, k in enumerate(row):
                q = values[:, j][:: 1 if i == 0 else -1]
                assert abs(0.025 * q[1249] + 0.975 * q[1250] - float(x[k])) < 1e-9
        ok = (
            z > a
            and sign(a, z) < 0.00625
            and max(float(x[t]) for t in ("hi", "B_high")) < 0
        )
        assert str(ok) == x["passes"]
        assert (
            str(ok and int(x["public"]) >= 77 and float(x["loss_upper"]) < 0.1)
            == x["useful"]
        )
        for r in table("diagnostic"):
            if (r["source"], r["model"]) == (src, m):
                assert int(r["events"]) == sum(
                    q[r["arm"]] for q in pair.values() if "pubp" not in q
                )
    print(len(cells), "paired analyses independently reconstructed")


def main():
    verify()
    assert (
        __debug__
        and seal() == read(ROOT / "seal.json")
        and donors() == read(ROOT / "donors.json")
    )
    fail = ROOT / "failed" / "granite"
    assert (
        not any(x["eligible"] for x in screen("granite", fail, True).values())
        and read(fail / "test.json") == []
    )
    precision = read(ROOT / "granite" / "precision.json")
    assert precision["wrapper"] == sha(Path("contact/precision.py")) and precision[
        "plan"
    ] == sha(Path("PRECISION.md"))
    for m in MODELS:
        replay(m)
    validate_links()
    estimate()


if __name__ == "__main__":
    main()

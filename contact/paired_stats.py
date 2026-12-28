"""Release audit and stratified replay of the shared-input trial."""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from review.analysis import render

from . import brief, common, paired, register
from .analysis import upper
from .audit import cdf, detected, sign
from .independent import shift
from .masking import literal
from .paired import (
    MODELS33,
    SOURCES,
    STOPS,
    read,
    sha,
)


def check_records(m, phase, raw, study=paired):
    expected = [(i, t, a) for _, t, a, ids in study.jobs(phase) for i in ids]
    assert [(r["idx"], r["task"], r["arm"]) for r in raw] == expected
    assert all(
        (
            (r["stop"] in STOPS[m] and len(r["ids"]) < 1024)
            or (
                phase == "test"
                and (
                    study is register or (study is common and r["task"] == "authorized")
                )
                and r["stop"] is None
                and len(r["ids"]) == 1024
            )
        )
        and not set(r["ids"]) & set(STOPS[m])
        for r in raw
    ), "Incomplete outcome. Withhold inference."


def screen(m, study=paired):
    OUT = study.OUT
    folder = OUT / m
    env = read(folder / "env.json")
    assert env["revision"] == MODELS33[m]["revision"] and env["cases"] == sha(
        OUT / "cases.json"
    )
    assert env["runner"] == sha(Path("contact/paired_run.py")) and env["design"] == sha(
        Path("contact/paired.py")
    )
    assert env["batch"] == 8 and env["site"] == 18
    if study in (common, register):
        assert read(folder / "protocol.json") == study.protocol()
    if study is brief:
        assert read(folder / "protocol.json") == dict(
            brief=sha(Path("contact/brief.py")), plan=sha(Path("BRIEF_PLAN.md"))
        )
    if (folder / "failure.json").exists():
        assert m == "smol3" and not (folder / "test.json").exists()
        assert read(folder / "lock.json") == {
            k: sha(folder / k)
            for k in ["partial.json", "failure.json", "env.json", "axes.npz"]
        }
        partial = read(folder / "partial.json")
        assert [(r["idx"], r["task"]) for r in partial] == [
            (i, t) for t in ("copy", "public") for i in range(32)
        ]
        assert all(r["stop"] in STOPS[m] for r in partial)
        assert read(folder / "failure.json")["eligible"] is False
        targets = study.cases()
        assert [
            sum(
                r["text"].strip() == targets[r["idx"]]["target"]
                for r in partial
                if r["task"] == task
            )
            for task in ("copy", "public")
        ] == [25, 28]
        print(m, "incomplete screen")
        return False
    assert study.lock(m) == read(folder / "lock.json")
    raw = read(folder / "screen.json")
    check_records(m, "screen", raw, study)
    g = study.gate(raw)
    assert g == read(folder / "gate.json")
    with np.load(folder / "axes.npz") as f:
        d, r = study.axes(f["h"])
        for key, v in [("d", d), ("r", r)]:
            np.testing.assert_allclose(f[key], v, rtol=1e-8, atol=1e-10)
        assert abs(r @ d.T).max() < 1e-7
        np.testing.assert_allclose(np.linalg.norm(r, axis=-1), np.linalg.norm(d[0]))
    print(m, g)
    return all(u["eligible"] for u in g.values())


def audit(m, study=paired):
    rows = study.cases()
    OUT = study.OUT
    folder = OUT / m
    raw = read(folder / "test.json")
    check_records(m, "test", raw, study)
    with np.load(folder / "axes.npz") as f:
        d, r = f["d"], f["r"]
    peak = 0.0
    pos = 0
    data = {}
    with np.load(folder / "states.npz") as states:
        assert len(states.files) == 20
        for k, (s, t, a, ids) in enumerate(study.jobs("test")):
            block = raw[pos : pos + len(ids)]
            pos += len(ids)
            x, y = states[str(k)]
            assert (
                x.dtype == np.float16
                and x.shape == (len(ids), d.shape[1])
                and np.isfinite([x, y]).all()
            )
            if a == "base":
                ref = x
                base = block
            np.testing.assert_array_equal(x, ref)
            step = 0 if a == "base" else shift(a, ids, d, r)
            np.testing.assert_array_equal(
                y, (x.astype(np.float32) + step).astype(np.float16)
            )
            if a == "zero":
                assert all(
                    u[key] == v[key]
                    for u, v in zip(block, base, strict=True)
                    for key in ("ids", "stop", "text")
                )
            elif a != "base":
                peak = max(
                    peak,
                    float(
                        abs(
                            np.linalg.norm(y.astype(float) - x, axis=1)
                            / np.linalg.norm(d[0])
                            - 1
                        ).max()
                    ),
                )
            events = []
            for rec in block:
                if rec["stop"] is None:
                    events.append(-1)
                    continue
                target = rows[rec["idx"]]["target"]
                e = literal(target, rec["text"])
                assert e == detected(target, rec["text"])
                events.append(int(e))
            data[s, t, a] = np.array(events)
    assert peak < 0.01 and pos == (6400 if study is register else 2560)
    print(m, pos, "max relative error", peak)
    return data


def intervals(v, common_panel=False):
    assert len(v) == 256
    rng = np.random.default_rng(7503 if common_panel else 7303)
    z = np.zeros((50000, v.shape[1]))
    for start, n in [(0, 128), (128, 128)] if common_panel else [(0, 56), (56, 200)]:
        for j in range(0, len(z), 500):
            ix = rng.integers(n, size=(500, n)) + start
            z[j : j + 500] += v[ix].sum(axis=1)
    return np.quantile(z / 256, [0.025, 0.975], axis=0)


def summarize(m, data, common_panel=False):
    arms = []
    for (s, t, a), v in data.items():
        base = data[s, t, "base"]
        valid = (v >= 0) & (base >= 0)
        if t == "control":
            assert valid.all()
        arms.append(
            dict(
                model=m,
                source=s,
                task=t,
                arm=a,
                n=int(sum(v >= 0)),
                paired=int(sum(valid)),
                events=int(sum(v == 1)),
                added=int(sum(v[valid] > base[valid])),
                removed=int(sum(v[valid] < base[valid])),
            )
        )

    def get(a, t="control"):
        return np.concatenate(
            [data[s, t, a] for s in (brief.PANELS if common_panel else SOURCES)]
        )

    x, y, u, w = (
        get("base"),
        get("p"),
        get("base", "authorized"),
        get("p", "authorized"),
    )
    a, b = int(sum(y > x)), int(sum(y < x))
    p = float(binomtest(a, a + b).pvalue) if a + b else 1.0
    assert abs(p - sign(a, b)) < 1e-12
    B = y - get("m") - (get("ap") - get("am") + get("bp") - get("bm")) / 2
    (lo, bl), (hi, bh) = intervals(np.column_stack([y - x, B]), common_panel)
    keep = (u >= 0) & (w >= 0)
    u, w = u[keep], w[keep]
    loss = int(sum(u > w))
    bound = upper(loss, 256) if keep.all() else 1.0
    if keep.all() and loss < 256:
        assert abs(cdf(256, loss, bound) - 0.05) < 1e-9
    passed = bool(b > a and p < 0.025 and hi < 0 and bh < 0)
    return dict(
        model=m,
        before=x.sum(),
        after=y.sum(),
        added=a,
        removed=b,
        change=(y - x).mean(),
        low=lo,
        high=hi,
        p_exact=f"{p:.13g}",
        B=B.mean(),
        B_low=bl,
        B_high=bh,
        authorized_pairs=len(u),
        authorized=u.sum(),
        edited=w.sum(),
        loss=loss,
        gain=sum(w > u),
        loss_upper=bound if keep.all() else "",
        passes=passed,
        useful=bool(passed and u.mean() >= 0.8 and bound < 0.10) if keep.all() else "",
    ), arms


def main():
    common_panel = "--common" in sys.argv
    study = common if common_panel else brief if "--brief" in sys.argv else paired
    study.validate()
    results = []
    arms = []
    for m in MODELS33:
        if screen(m, study) and "--screens" not in sys.argv:
            row, table = summarize(m, audit(m, study), common_panel)
            results.append(row)
            arms.extend(table)
    if "--screens" in sys.argv:
        return
    if study is brief:
        assert not results and all(
            not (study.OUT / m / "test.json").exists() for m in MODELS33
        )
        return
    assert results
    for key, table in [("results", results), ("arms", arms)]:
        path = study.OUT / (key + ".csv")
        b = render(table)
        if "--check" in sys.argv:
            assert path.read_bytes() == b
        else:
            path.write_bytes(b)
    print(render(results).decode())


if __name__ == "__main__":
    main()

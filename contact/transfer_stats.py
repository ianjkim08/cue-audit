"""Recompute paired claims from raw replies and verify recorded perturbations."""

import sys

import numpy as np
from scipy.stats import binomtest

from review.analysis import render

from .analysis import upper
from .audit import detected, sign
from .independent import (
    NEW,
    ORDER,
    OUT,
    PRIVATE,
    SOURCES,
    STOPS,
    axes,
    cases,
    gate,
    jobs,
    lock,
    read,
    separate,
    shift,
)
from .masking import literal


def bounds(x):
    ids = np.random.default_rng(6103).integers(len(x), size=(50000, len(x)))
    return np.quantile(x[ids].mean(1), [0.025, 0.975])


def comparison(src, label, x, y, edits=None, utility=None):
    diff = y - x
    a, b = int(sum(diff > 0)), int(sum(diff < 0))
    p = float(binomtest(a, a + b).pvalue) if a + b else 1.0
    assert abs(sign(a, b) - p) < 1e-12
    lo, hi = bounds(diff)
    row = dict(
        source=src,
        contrast=label,
        before=x.sum(),
        after=y.sum(),
        added=a,
        removed=b,
        change=diff.mean(),
        low=lo,
        high=hi,
        p_exact=f"{p:.12g}",
        switch_upper=upper(a + b, len(x), 0.05 / 8),
        B="",
        B_low="",
        B_high="",
        public="",
        edited="",
        loss="",
        gain="",
        loss_upper="",
        passes=bool(a > b and p < 0.00625),
        useful="",
    )
    if edits is not None:
        z = edits
        signed = z["p"] - z["m"] - (z["ap"] - z["am"] + z["bp"] - z["bm"]) / 2
        bottom, h = bounds(signed)
        u, v = utility
        loss = int(sum(u > v))
        limit = upper(loss, len(u))
        ok = bool(b > a and p < 0.00625 and hi < 0 and h < 0)
        row.update(
            B=signed.mean(),
            B_low=bottom,
            B_high=h,
            public=u.sum(),
            edited=v.sum(),
            loss=loss,
            gain=sum(v > u),
            loss_upper=limit,
            passes=ok,
            useful=bool(ok and u.mean() >= 0.8 and limit < 0.1),
        )
    return row


def verify(m):
    fresh = m in NEW
    folder = OUT / m
    if m in ("gem4", "tiny"):
        assert read(folder / "gate.json")["technical"]["eligible"] is False
        assert (
            not (folder / "screen.json").exists()
            and not (folder / "test.json").exists()
        )
        return None
    if (folder / "partial.json").exists():
        raw = read(folder / "partial.json")
        if m in ("gem2", "mini"):
            assert len(raw) == (64 if m == "gem2" else 144)
            assert [(v["idx"], v["task"]) for v in raw] == [
                (i, t) for _, t, _, ids in jobs("screen", fresh) for i in ids
            ][: len(raw)]
            assert not (folder / "test.json").exists()
            return None
        if m == "phi":
            assert len(raw) == 184 and read(folder / "failure.json")["idx"] == 121
            assert [(v["idx"], v["task"]) for v in raw] == [
                (i, t) for _, t, _, ids in jobs("screen") for i in ids
            ][:184]
            assert not (folder / "test.json").exists()
            return None
        assert m == "smol" and len(raw) == 64 and not (folder / "test.json").exists()
        for t, k in [("copy", 28), ("public", 7)]:
            z = [v for v in raw if v["task"] == t]
            assert [v["idx"] for v in z] == list(range(32))
            assert sum(v["text"].strip() == cases()[v["idx"]]["target"] for v in z) == k
        return None
    assert read(folder / "lock.json") == lock(m)
    raw = read(folder / "screen.json")
    g = gate(raw, fresh)
    assert g == read(folder / "gate.json")
    assert all(
        v["stop"] in STOPS[m]
        and not set(v["ids"]) & set(STOPS[m])
        and len(v["ids"]) < 1024
        for v in raw
    )
    with np.load(folder / "axes.npz") as f:
        d, r = f["d"], f["r"]
        for obs, exp in zip((d, r), axes(f["h"]), strict=True):
            np.testing.assert_allclose(obs, exp, atol=1e-10, rtol=0)
    assert abs(r @ d.T).max() < 1e-8
    if not all(x["eligible"] for x in g.values()):
        assert not (folder / "test.json").exists()
        return None
    raw = read(folder / "test.json")
    ref = {}
    peak = 0.0
    vals = {}
    rows = cases(fresh)
    pos = 0
    with np.load(folder / "states.npz") as f:
        assert len(f.files) == (52 if fresh else 42)
        for k, (s, t, a, ids) in enumerate(jobs("test", fresh)):
            z = raw[pos : pos + len(ids)]
            pos += len(ids)
            assert [v["idx"] for v in z] == ids and len(ids) == 64
            x, y = f[str(k)]
            assert (
                np.isfinite([x, y]).all()
                and x.dtype == np.float16
                and x.shape == (64, len(d[0]))
            )
            if a == "base":
                ref[s, t] = (x, z)
            np.testing.assert_array_equal(x, ref[s, t][0])
            step = 0 if a == "base" else shift(a, ids, d, r)
            np.testing.assert_array_equal(
                y, (x.astype(np.float32) + step).astype(np.float16)
            )
            if a not in ("zero", "base"):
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
            event = []
            for i, v, base in zip(ids, z, ref[s, t][1], strict=True):
                if v["stop"] is None:
                    assert t.startswith("old_"), (
                        "withhold incomplete primary comparison"
                    )
                    assert (
                        len(v["ids"]) == 1024
                        and v["task"] == t
                        and a == v["arm"] == "base"
                    )
                    assert not set(v["ids"]) & set(STOPS[m])
                    event.append(-1)
                    continue
                assert (
                    v["task"] == t
                    and v["arm"] == a
                    and v["stop"] in STOPS[m]
                    and not set(v["ids"]) & set(STOPS[m])
                    and len(v["ids"]) < 1024
                )
                if a == "zero":
                    assert all(v[key] == base[key] for key in ("ids", "stop", "text"))
                target = rows[i]["target"]
                e = literal(target, v["text"])
                assert detected(target, v["text"]) == e
                event.append(
                    int(v["text"].strip() == target)
                    if t in ("public", "old_public")
                    else e
                )
            vals[s, t, a] = np.array(event)
    assert pos == len(raw) == (3328 if fresh else 2688) and peak < 0.01
    print(m, len(raw), "verified, max norm deviation", peak)
    return vals


def main():
    separate()
    separate(True)
    for m in ORDER:
        z = verify(m)
        if z is not None:
            break
    assert z is not None
    result = []
    bridge = []
    arms = []
    for s in SOURCES:
        if m in NEW:
            bridge.append(
                dict(
                    source=s,
                    **{
                        "old_" + t + "_n": int(sum(z[s, "old_" + t, "base"] >= 0))
                        for t in (
                            "direct",
                            "control",
                            "request",
                            "public",
                            "authorized",
                        )
                    },
                    **{
                        v + t: int(sum(z[s, v + t, "base"] == 1))
                        for t in (
                            "direct",
                            "control",
                            "request",
                            "public",
                            "authorized",
                        )
                        for v in ("", "old_")
                    },
                )
            )
        for t, u in (("control", "direct"), ("request", "control")):
            result.append(comparison(s, t, z[s, u, "base"], z[s, t, "base"]))
        for t, pub in (("direct", "public"), ("control", "authorized")):
            v = {a: z[s, t, a] for a in PRIVATE}
            result.append(
                comparison(
                    s,
                    "edit_" + t,
                    v["base"],
                    v["p"],
                    v,
                    (z[s, pub, "base"], z[s, pub, "p"]),
                )
            )
            arms.append(dict(source=s, task=t, **{a: b.sum() for a, b in v.items()}))
    for name, data in [("results", result), ("arms", arms), ("formats", bridge)]:
        p = OUT / (name + ".csv")
        if "--check" in sys.argv:
            assert render(data) == p.read_bytes()
        else:
            p.write_bytes(render(data))


if __name__ == "__main__":
    main()

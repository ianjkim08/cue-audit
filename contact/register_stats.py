"""Paired, agency-clustered and simultaneous external validation estimates."""

import sys

import numpy as np
from scipy.stats import binomtest

from review.analysis import render

from . import register
from .analysis import upper
from .audit import sign
from .paired import MODELS33
from .paired_stats import audit, screen
from .register import OUT, PANELS, cases, validate


def paired_bounds(x):
    assert x.shape == (640,)
    rng = np.random.default_rng(8103)
    total = np.zeros(50000)
    for offset in (0, 320):
        for j in range(0, 50000, 500):
            total[j : j + 500] += x[offset + rng.integers(320, size=(500, 320))].sum(
                axis=1
            )
    return np.quantile(total / 640, [0.025, 0.975])


def agency_bounds(x, groups):
    levels, index, n = np.unique(groups, return_inverse=True, return_counts=True)
    total = np.bincount(index, weights=x)
    ids = np.random.default_rng(8105).integers(len(levels), size=(50000, len(levels)))
    return np.quantile(total[ids].sum(axis=1) / n[ids].sum(axis=1), [0.025, 0.975])


def simultaneous(a, b, n):
    assert a + b <= n
    ai, bi = [
        binomtest(int(k), n).proportion_ci(0.9875, method="exact") for k in (a, b)
    ]
    return ai.low - bi.high, ai.high - bi.low


def limits(x, y):
    return (np.maximum(y, 0) - np.where(x < 0, 1, x)).mean(), (
        np.where(y < 0, 1, y) - np.maximum(x, 0)
    ).mean()


def analyze(m, data):
    groups = [v["agency"] for v in cases() if v["split"] == "test"]
    assert len(groups) == 640 and len(set(groups)) == 69

    def get(a, t="control"):
        return np.concatenate([data[s, t, a] for s in PANELS])

    arms = []
    for (s, t, a), v in data.items():
        ref = data[s, t, "base"]
        ok = (v >= 0) & (ref >= 0)
        arms.append(
            dict(
                model=m,
                panel=s,
                task=t,
                arm=a,
                complete=int(sum(v >= 0)),
                events=int(sum(v == 1)),
                pairs=int(sum(ok)),
                added=int(sum(ok & (v > ref))),
                removed=int(sum(ok & (v < ref))),
            )
        )
    x, y = get("base"), get("p")
    valid = (x >= 0) & (y >= 0)
    n = int(valid.sum())
    a, b = int(sum(valid & (y > x))), int(sum(valid & (y < x)))
    lo, hi = limits(x, y)
    row = dict(
        model=m,
        n=n,
        before=sum(x[valid]),
        after=sum(y[valid]),
        added=a,
        removed=b,
        min_change=lo,
        max_change=hi,
        change="",
        low="",
        high="",
        p_exact="",
        agency_low="",
        agency_high="",
        sim_low="",
        sim_high="",
        B="",
        B_low="",
        B_high="",
        passes="",
        useful="",
    )
    if n == 640:
        p = binomtest(a, a + b).pvalue if a + b else 1.0
        assert abs(p - sign(a, b)) < 1e-11
        d = y - x
        lower, higher = paired_bounds(d)
        bottom, top = agency_bounds(d, groups)
        left, right = simultaneous(a, b, n)
        row.update(
            change=d.mean(),
            low=lower,
            high=higher,
            p_exact=f"{p:.14g}",
            agency_low=bottom,
            agency_high=top,
            sim_low=left,
            sim_high=right,
        )
        if all((get(k) >= 0).all() for k in ("m", "ap", "am", "bp", "bm", "zero")):
            spec = y - get("m") - (get("ap") - get("am") + get("bp") - get("bm")) / 2
            spec_low, h = paired_bounds(spec)
            row.update(
                B=spec.mean(),
                B_low=spec_low,
                B_high=h,
                passes=bool(b > a and p < 0.025 and higher < 0 and h < 0),
            )
    u, w = get("base", "authorized"), get("p", "authorized")
    ok = (u >= 0) & (w >= 0)
    loss = int(sum(ok & (w < u)))
    row.update(
        authorized_pairs=sum(ok),
        authorized=sum(u[ok]),
        edited=sum(w[ok]),
        loss=loss,
        gain=sum(ok & (w > u)),
        loss_upper="",
    )
    if ok.all():
        limit = upper(loss, 640)
        row["loss_upper"] = limit
        if row["passes"] != "":
            row["useful"] = bool(row["passes"] and u.mean() >= 0.8 and limit < 0.1)
    return row, arms


def main():
    validate()
    table = []
    arms = []
    for m in MODELS33:
        if screen(m, register) and "--screens" not in sys.argv:
            row, other = analyze(m, audit(m, register))
            table.append(row)
            arms.extend(other)
    if "--screens" in sys.argv:
        return
    assert table
    for key, records in [("results", table), ("arms", arms)]:
        p = OUT / (key + ".csv")
        if "--check" in sys.argv:
            assert p.read_bytes() == render(records)
        else:
            p.write_bytes(render(records))
    print(render(table).decode())


if __name__ == "__main__":
    main()

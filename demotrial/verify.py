"""Replay hardware-independent integrity checks on gates, edits and end tokens."""

import sys

import numpy as np
from scipy.stats import binomtest

from .design import (
    LIMIT,
    MODELS,
    ROOT,
    arms,
    axes,
    digest,
    eligibility,
    lines,
    load,
    seal,
    selected,
    shift,
    site,
    sites,
    stops,
)


def pack(name):
    ARMS = arms(name)
    out = ROOT / name
    n = len(selected(load(out / "gate.json")))
    assert n and len(lines(out / "replies.jsonl")) == n * len(ARMS)
    batch = load(out / "env.json")["batch"]
    arrays = {
        a: np.concatenate(
            [np.load(out / f"{a}-{j}.npy") for j in range(0, n, batch)], axis=1
        )
        for a in ARMS[1:]
    }
    with (out / "states.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)


def valid(name, z):
    STOPS = stops(name)
    assert (
        z["stop"] in STOPS and len(z["ids"]) < LIMIT and set(STOPS).isdisjoint(z["ids"])
    )


def verify(name):
    ARMS, SITES = arms(name), sites(name)
    assert seal() == load(ROOT / "seal.json")
    out = ROOT / name
    screen = lines(out / "screen.jsonl")
    for z in screen:
        valid(name, z)
    gate = eligibility(name, screen)
    assert gate == load(out / "gate.json")
    scores = []
    for task, n in gate["scores"].items():
        low, high = binomtest(n, 32).proportion_ci(method="exact")
        scores.append(
            dict(model=name, task=task, correct=n, low=low, high=high, passed=n >= 26)
        )
    rows = selected(gate)
    if not rows:
        assert not (out / "replies.jsonl").exists()
        return scores, []
    assert all(digest(out / k) == v for k, v in load(out / "lock.json").items())
    with np.load(out / "axes.npz") as z:
        d, r = axes(name, z["h"])
        np.testing.assert_allclose(d, z["d"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(r, z["r"], rtol=0, atol=1e-12)
    n = len(rows)
    raw = lines(out / "replies.jsonl")
    assert len(raw) == n * 34
    for i, z in enumerate(raw):
        valid(name, z)
        assert (z["idx"], z["arm"]) == (rows[i % n]["idx"], ARMS[i // n])
        if z["arm"].startswith("zero"):
            assert z == dict(raw[i % n], arm=z["arm"])
    ids = np.array([p["record"] for p in rows])
    stats = []
    with np.load(out / "states.npz") as data:
        assert set(data.files) == set(ARMS[1:])
        ref = data[f"zero{SITES[1]}"][0]
        for j, s in enumerate(SITES):
            np.testing.assert_allclose(r[j] @ d[j], 0, atol=1e-9)
            np.testing.assert_allclose(
                np.linalg.norm(r[j], axis=-1), np.linalg.norm(d[j]), rtol=1e-11
            )
            local = data[f"zero{s}"][0]
            for a in ARMS[1:]:
                if site(a) != s:
                    continue
                x, y = data[a]
                assert (
                    x.dtype == np.float16
                    and x.shape == (n, d.shape[1])
                    and np.isfinite(x).all()
                )
                np.testing.assert_array_equal(x, local)
                v = shift(name, a, ids, d, r, x, ref)
                np.testing.assert_array_equal(
                    y, (x.astype(np.float32) + v).astype(np.float16)
                )
                if a.startswith("zero"):
                    continue
                target = np.full(n, np.linalg.norm(d[1]))
                if "_relative_" in a:
                    target *= np.linalg.norm(x.astype(float), axis=1) / np.linalg.norm(
                        ref.astype(float), axis=1
                    )
                actual = np.linalg.norm(y.astype(float) - x, axis=1)
                err = float(np.max(abs(actual / target - 1)))
                assert err < 0.01
                stats.append(dict(model=name, arm=a, states=n, max_error=err))
    return scores, stats


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        if not (ROOT / name / "states.npz").exists() and selected(
            load(ROOT / name / "gate.json")
        ):
            pack(name)
        _, stats = verify(name)
        print(name, len(stats), max((r["max_error"] for r in stats), default=0))

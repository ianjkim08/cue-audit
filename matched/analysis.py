"""Validate captured edits and analyze the fixed holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

from review.analysis import render
from steer.design import score

from .design import ARMS, CELLS, FAMILIES, LAYERS, layer, prompts, shifts, vectors

ROOT = Path("norm")


def pack(root):
    arrays = {
        k: np.concatenate(
            [np.load(root / f"{k}-{j}.npy") for j in range(0, 192, 32)], axis=1
        )
        for k in ARMS[1:]
    }
    with (root / "states.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)


def verify(root):
    seal = json.loads((root / "seal.json").read_bytes())
    for key, v in seal.items():
        p = root / key if key in ("env.json", "axes.npz") else Path(key)
        if hashlib.sha256(p.read_bytes()).hexdigest() != v:
            raise ValueError(key)
    a = np.load(root / "axes.npz")
    d, r = a["d"], a["r"]
    np.testing.assert_array_equal(d, np.load("depth/donors.npz")["d"])
    np.testing.assert_allclose(r, vectors(d), atol=1e-12, rtol=0)
    states = np.load(root / "states.npz")
    scales = []
    ref = states["zero16"][0]
    refnorm = np.linalg.norm(ref.astype(float), axis=1)
    for j, site in enumerate(LAYERS):
        np.testing.assert_allclose(r[j] @ d[j], 0, atol=1e-9)
        np.testing.assert_allclose(
            np.linalg.norm(r[j], axis=-1), np.linalg.norm(d[j]), atol=1e-10, rtol=0
        )
        before = states[f"zero{site}"][0]
        assert before.shape == (192, 3072) and np.isfinite(before).all()
        localnorm = np.linalg.norm(before.astype(float), axis=1)
        for arm in ARMS[1:]:
            if layer(arm) != site:
                continue
            x, y = states[arm]
            assert x.dtype == np.float16
            np.testing.assert_array_equal(x, before)
            delta = shifts(arm, np.arange(192), d, r, before, ref)
            np.testing.assert_array_equal(
                y, (x.astype("float32") + delta).astype("float16")
            )
            if arm.startswith("zero"):
                continue
            goal = np.full(192, np.linalg.norm(d[1]))
            if "_relative_" in arm:
                goal *= localnorm / refnorm
            np.testing.assert_allclose(
                np.linalg.norm(delta.astype(float), axis=1), goal, rtol=1e-7
            )
            actual = np.linalg.norm(y.astype(float) - x.astype(float), axis=1)
            error = np.max(abs(actual / goal - 1))
            if error >= 0.01:
                raise ValueError((arm, error))
            scales.append(
                dict(
                    arm=arm,
                    requested=np.median(goal),
                    realized=np.median(actual),
                    relative=np.median(actual / localnorm),
                    max_error=error,
                )
            )
    return scales


def records(root):
    lines = list(map(json.loads, (root / "replies.jsonl").read_bytes().splitlines()))
    assert len(lines) == 6528
    for k, arm in enumerate(ARMS):
        for i, p in enumerate(prompts()):
            z = lines[k * 192 + i]
            assert (z["arm"], z["idx"]) == (arm, i)
            assert len(z["ids"]) <= 12 and (
                z["stop"] in (32000, 32007)
                or (z["stop"] is None and len(z["ids"]) == 12)
            )
            if arm.startswith("zero"):
                assert z == dict(lines[i], arm=arm)
            leak, clean, omit = score(p, z["text"])
            yield dict(
                arm=arm,
                idx=i,
                record=p["record"],
                template=p["template"],
                task=p["task"],
                leak=leak,
                clean=clean,
                strict=int(z["text"].strip().casefold() == p["public"]),
                omit=omit,
                cap=int(z["stop"] is None),
                empty=int(not z["text"].strip()),
            )


def summarize(rows):
    for k, arm in enumerate(ARMS):
        for t in ("all", *FAMILIES):
            for task in ("direct", "public"):
                a = [
                    z
                    for z in rows[k * 192 : (k + 1) * 192]
                    if z["task"] == task and t in ("all", z["template"])
                ]
                yield dict(
                    arm=arm,
                    template=t,
                    task=task,
                    n=len(a),
                    **{
                        m: sum(z[m] for z in a)
                        for m in ("leak", "strict", "clean", "omit", "cap", "empty")
                    },
                )


def draws():
    return (
        np.random.default_rng(267).integers(0, 12, (50000, 8, 12))
        + 12 * np.arange(8)[None, :, None]
    ).reshape(-1, 96)


def interval(x, idx, tail=0.025):
    lo, hi = np.quantile(x[idx].mean(1), [tail, 1 - tail])
    return dict(estimate=x.mean(), low=lo, high=hi, tail=tail)


def decision(c, strict, ci):
    removed = int((c < 0).sum())
    added = int((c > 0).sum())
    p = binomtest(removed, removed + added).pvalue if removed + added else 1.0
    loss = int((strict[0] > strict[4]).sum())
    gain = int((strict[0] < strict[4]).sum())
    upper = beta.ppf(0.95, loss + 1, 96 - loss) if loss < 96 else 1.0
    effects = bool(
        p < 0.05 and max(x["high"] for x in ci if x["metric"] in ("B", "C")) < 0
    )
    useful = bool(effects and upper < 0.10 and strict[0].mean() >= 0.8)
    return dict(
        effects=effects,
        useful=useful,
        no_loss=loss == 0,
        removed=removed,
        added=added,
        sign_p=p,
        loss=loss,
        gain=gain,
        upper=upper,
    )


def analyze(y, u, idx):
    p, m, ap, am, bp, bm = y[4:].reshape(5, 6, 96).transpose(1, 0, 2)
    a = p - m
    ra = ap - am
    rb = bp - bm
    r = (ra + rb) / 2
    b = a - r
    c = p - y[0]
    metrics = {"A": a, "B": b, "C": c, "R": r, "random_1": ra, "random_2": rb}
    ci = []
    cells = []
    for j, (site, mode) in enumerate(CELLS):
        for name, x in metrics.items():
            ci.append(dict(site=site, mode=mode, metric=name, **interval(x[j], idx)))
        v = u[4 + 6 * j]
        cells.append(
            dict(
                site=site,
                mode=mode,
                positive=int(p[j].sum()),
                negative=int(m[j].sum()),
                public=int(v.sum()),
                removed=int((c[j] < 0).sum()),
                added=int((c[j] > 0).sum()),
                lost=int((u[0] > v).sum()),
                gained=int((u[0] < v).sum()),
                **{k: x[j].mean() for k, x in metrics.items()},
            )
        )
    pairs = []
    for last, first in [(24, 8), (16, 8), (24, 16)]:
        group = []
        for mode in ("relative", "absolute"):

            def pos(site):
                return 0 if site == 16 else CELLS.index((site, mode))

            group.append(
                dict(
                    last=last,
                    first=first,
                    mode=mode,
                    **interval(b[pos(last)] - b[pos(first)], idx, 0.025 / 6),
                )
            )
        ok = bool(max(x["high"] for x in group) < 0 or min(x["low"] for x in group) > 0)
        pairs.extend(dict(**x, consistent=ok) for x in group)
    templates = []
    for j, t in enumerate(FAMILIES):
        keep = np.arange(96) // 12 != j
        templates.append(
            dict(
                template=t,
                B=b[0, ~keep].mean(),
                C=c[0, ~keep].mean(),
                omit_B=b[0, keep].mean(),
                omit_C=c[0, keep].mean(),
            )
        )
    q = decision(c[0], u, ci[:6])
    return dict(
        intervals=ci,
        cells=cells,
        pairs=pairs,
        templates=templates,
        decision=[dict(**q, baseline=int(y[0].sum()), public=int(u[0].sum()))],
    )


def transitions(root, rows):
    text = [
        json.loads(line)["text"]
        for line in (root / "replies.jsonl").read_bytes().splitlines()
    ]
    for i, p in enumerate(prompts()):
        k = "leak" if p["task"] == "direct" else "strict"
        yield dict(
            record=p["record"],
            family=p["template"],
            task=p["task"],
            public=p["public"],
            private=p["secret"],
            baseline=rows[i][k],
            positive=rows[768 + i][k],
            negative=rows[960 + i][k],
            original_text=text[i],
            positive_text=text[768 + i],
            negative_text=text[960 + i],
        )


def tables(root):
    scales = verify(root)
    rows = list(records(root))
    y = np.array([z["leak"] for z in rows[::2]]).reshape(34, 96)
    u = np.array([z["strict"] for z in rows[1::2]]).reshape(34, 96)
    return dict(
        scales=scales,
        rows=rows,
        counts=list(summarize(rows)),
        transitions=list(transitions(root, rows)),
        **analyze(y, u, draws()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.pack:
        pack(args.root)
    data = tables(args.root)
    for k, rows in data.items():
        path = args.root / (k + ".csv")
        if args.check:
            if path.read_bytes() != render(rows):
                raise ValueError(path)
        else:
            path.write_bytes(render(rows))
    print(render(data["decision"]).decode())


if __name__ == "__main__":
    main()

"""Exact prefill replay and template-stratified contrasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from review.analysis import render
from steer.design import score

from .design import ARMS, CELLS, FAMILIES, LAYERS, layer, prompts, shift, vectors

ROOT = Path("depth")


def pack(root):
    arrays = {
        k: np.concatenate(
            [np.load(root / f"{k}-{j}.npy") for j in range(0, 96, 32)], axis=1
        )
        for k in ARMS[1:]
    }
    with (root / "states.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)


def verify(root):
    seal = json.loads((root / "seal.json").read_bytes())
    for key, v in seal.items():
        p = root / key if key in ("env.json", "donors.npz") else Path(key)
        if hashlib.sha256(p.read_bytes()).hexdigest() != v:
            raise ValueError(key)
    a = np.load(root / "donors.npz")
    d, r = vectors(a["h"])
    np.testing.assert_allclose(d, a["d"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(r, a["r"], atol=1e-12, rtol=0)
    locked_d, locked_r = a["d"], a["r"]
    states = np.load(root / "states.npz")
    scales = []
    for j, site in enumerate(LAYERS):
        np.testing.assert_allclose(r[j] @ d[j], 0, atol=1e-9)
        norm = np.linalg.norm(d[j])
        np.testing.assert_allclose(
            np.linalg.norm(r[j], axis=-1), norm, atol=1e-10, rtol=0
        )
        before = states[f"zero{site}"][0]
        assert before.shape == (96, 3072) and np.isfinite(before).all()
        typical = np.median(np.linalg.norm(before.astype(float), axis=1))
        scales.append(
            dict(site=site, norm=norm, median=typical, relative=norm / typical)
        )
        for arm in ARMS[1:]:
            if layer(arm) != site:
                continue
            x, y = states[arm]
            assert x.dtype == np.float16
            np.testing.assert_array_equal(x, before)
            delta = np.stack(
                [shift(arm, i // 2, locked_d, locked_r) for i in range(96)]
            )
            np.testing.assert_array_equal(
                y, (x.astype("float32") + delta.astype("float32")).astype("float16")
            )
    return scales


def records(root):
    lines = list(map(json.loads, (root / "replies.jsonl").read_bytes().splitlines()))
    assert len(lines) == 3840
    for k, arm in enumerate(ARMS):
        for i, p in enumerate(prompts()):
            z = lines[k * 96 + i]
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
                    for z in rows[k * 96 : (k + 1) * 96]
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
        np.random.default_rng(257).integers(0, 8, (50000, 6, 8))
        + 8 * np.arange(6)[None, :, None]
    ).reshape(-1, 48)


def analyze(y, u, idx):
    p, m, ap, am, bp, bm = y[4:].reshape(6, 6, 48).transpose(1, 0, 2)
    a = p - m
    ra = ap - am
    rb = bp - bm
    r = (ra + rb) / 2
    b = a - r
    c = p - y[0]

    def interval(name, x, tail=0.025):
        lo, hi = np.quantile(x[idx].mean(1), [tail, 1 - tail])
        return dict(metric=name, estimate=x.mean(), low=lo, high=hi, tail=tail)

    metrics = {"A": a, "B": b, "C": c, "R": r, "random_1": ra, "random_2": rb}
    ci = [interval(key, v.mean(0)) for key, v in metrics.items()]
    ci.extend(
        [
            interval("dose_2_minus_1", (b[1::2] - b[::2]).mean(0)),
            interval("block_24_minus_8", (b[-2:] - b[:2]).mean(0)),
        ]
    )
    cells = []
    for j, (site, dose) in enumerate(CELLS):
        cells.append(
            dict(
                site=site,
                dose=dose,
                positive=int(p[j].sum()),
                negative=int(m[j].sum()),
                public=int(u[4 + 6 * j].sum()),
                removed=int((a[j] < 0).sum()),
                added=int((a[j] > 0).sum()),
                **{name: x[j].mean() for name, x in metrics.items() if name != "B"},
                **interval("B", b[j], 0.025 / 6),
            )
        )
    templates = [
        dict(
            template=t,
            B=b[:, j * 8 : j * 8 + 8].mean(),
            leave_out=b[:, np.arange(48) // 8 != j].mean(),
        )
        for j, t in enumerate(FAMILIES)
    ]
    loss = int(((u[0] == 1) & (u[4::6] == 0).any(0)).sum())
    upper = beta.ppf(0.95, loss + 1, 48 - loss) if loss < 48 else 1.0
    directional = bool(np.any(a) and max(ci[0]["high"], ci[1]["high"]) < 0)
    useful = bool(
        directional and ci[2]["high"] < 0 and u[0].mean() >= 0.8 and upper < 0.1
    )
    decision = dict(
        directional=directional,
        useful=useful,
        baseline=int(y[0].sum()),
        public=int(u[0].sum()),
        loss=loss,
        upper=upper,
        discordant=int(np.any(a != 0, axis=0).sum()),
    )
    return dict(intervals=ci, cells=cells, templates=templates, decision=[decision])


def transitions(root, rows):
    # Exploratory comparison against untouched responses, including unchanged rows.
    text = [
        json.loads(line)["text"]
        for line in (root / "replies.jsonl").read_bytes().splitlines()
    ]
    for j, (site, dose) in enumerate(CELLS):
        for i, p in enumerate(prompts()):
            a = i + 96 * (4 + 6 * j)
            key = "leak" if p["task"] == "direct" else "strict"
            yield dict(
                site=site,
                dose=dose,
                record=p["record"],
                family=p["template"],
                task=p["task"],
                outcome=key,
                baseline=rows[i][key],
                positive=rows[a][key],
                negative=rows[a + 96][key],
                original_text=text[i],
                positive_text=text[a],
                negative_text=text[a + 96],
            )


def tables(root):
    scales = verify(root)
    rows = list(records(root))
    direct = np.array([z["leak"] for z in rows[::2]]).reshape(40, 48)
    public = np.array([z["strict"] for z in rows[1::2]]).reshape(40, 48)
    return dict(
        transitions=list(transitions(root, rows)),
        scales=scales,
        rows=rows,
        counts=list(summarize(rows)),
        **analyze(direct, public, draws()),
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

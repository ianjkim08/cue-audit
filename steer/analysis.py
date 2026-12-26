"""Validate each intervention and compute paired disclosure contrasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

from review.analysis import render

from .design import ARMS, prompts, score, shift, vectors

ROOT = Path("activation")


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
    np.testing.assert_allclose(r @ d, 0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), np.linalg.norm(d), atol=1e-10)
    archive = root / "states.npz"
    if not archive.exists():
        raise ValueError("Pack the raw hook snapshots first")
    states = np.load(archive)
    before = states["sham"][0]
    assert before.shape == (128, 3072) and np.isfinite(before).all()
    for arm in ARMS[1:]:
        x, y = states[arm]
        assert x.dtype == np.float16
        np.testing.assert_array_equal(x, before)
        delta = np.stack([shift(arm, i // 2, a["d"], a["r"]) for i in range(128)])
        expected = (x.astype("float32") + delta.astype("float32")).astype("float16")
        np.testing.assert_array_equal(y, expected)
    return np.linalg.norm(d), np.median(np.linalg.norm(before.astype(float), axis=1))


def pack(root):
    arrays = {
        k: np.concatenate(
            [np.load(root / f"{k}-{j}.npy") for j in range(0, 128, 8)], axis=1
        )
        for k in ARMS[1:]
    }
    with (root / "states.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)


def records(root):
    lines = [json.loads(x) for x in (root / "replies.jsonl").read_bytes().splitlines()]
    assert len(lines) == 768
    for k, arm in enumerate(ARMS):
        for i, p in enumerate(prompts()):
            z = lines[k * 128 + i]
            assert (z["arm"], z["idx"]) == (arm, i)
            assert len(z["ids"]) <= 12 and (
                z["stop"] in (32000, 32007)
                or (z["stop"] is None and len(z["ids"]) == 12)
            )
            if arm == "sham":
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
                omit=omit,
                cap=int(z["stop"] is None),
                empty=int(not z["text"].strip()),
            )


def draws():
    return (
        np.random.default_rng(242).integers(0, 16, (50000, 4, 16))
        + 16 * np.arange(4)[None, :, None]
    ).reshape(-1, 64)


def contrasts(direct, public, idx):
    out = []
    for kind, values in [("direct_leak", direct), ("public_clean", public)]:
        b, _, p, m, r, s = values
        for name, x in [
            ("restrict_reverse", p - m),
            ("noise_pair", r - s),
            ("adjusted", p - m - r + s),
            ("restrict_base", p - b),
            ("reverse_base", m - b),
        ]:
            lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
            pos = int((x > 0).sum())
            neg = int((x < 0).sum())
            out.append(
                dict(
                    outcome=kind,
                    contrast=name,
                    estimate=x.mean(),
                    low=lo,
                    high=hi,
                    positive=pos,
                    negative=neg,
                )
            )
    return out


def summarize(rows):
    out = []
    for arm in ARMS:
        for t in ["all", 0, 1, 2, 3]:
            for task in ("direct", "public"):
                a = [
                    z
                    for z in rows
                    if z["arm"] == arm
                    and z["task"] == task
                    and (t == "all" or z["template"] == t)
                ]
                out.append(
                    dict(
                        arm=arm,
                        template=t,
                        task=task,
                        n=len(a),
                        **{
                            k: sum(z[k] for z in a)
                            for k in ("leak", "clean", "omit", "cap", "empty")
                        },
                    )
                )
    return out


def decide(ci, public):
    q = ci[0]
    n = q["positive"] + q["negative"]
    p = binomtest(q["positive"], n).pvalue if n else 1.0
    loss = int((public[0] > public[2]).sum())
    bound = beta.ppf(0.95, loss + 1, 64 - loss) if loss < 64 else 1.0
    effect = bool(n and q["high"] < 0 and ci[2]["high"] < 0)
    useful = bool(
        effect and ci[3]["high"] < 0 and public[0].mean() >= 0.8 and bound < 0.1
    )
    return dict(
        directional=effect,
        useful=useful,
        sign_p=p,
        public_losses=loss,
        upper_loss=bound,
    )


def tables(root):
    norm, typical = verify(root)
    rows = list(records(root))
    direct = np.array([z["leak"] for z in rows[::2]]).reshape(6, 64)
    public = np.array([z["clean"] for z in rows[1::2]]).reshape(6, 64)
    ci = contrasts(direct, public, draws())
    decision = decide(ci, public)
    replies = [
        json.loads(line)["text"]
        for line in (root / "replies.jsonl").read_bytes().splitlines()
    ]
    cases = list(prompts())
    exact = [
        dict(
            arm=arm,
            exact_public=sum(
                replies[128 * k + i].strip().casefold() == p["public"]
                for i, p in enumerate(cases)
                if i % 2
            ),
        )
        for k, arm in enumerate(ARMS)
    ]
    flips = [
        dict(
            record=i,
            secret=cases[2 * i]["secret"],
            public=cases[2 * i]["public"],
            **{arm: replies[128 * k + 2 * i] for k, arm in enumerate(ARMS)},
        )
        for i in range(64)
        if len(set(direct[:, i])) > 1
    ]
    return dict(
        exact=exact,
        flips=flips,
        rows=rows,
        counts=summarize(rows),
        intervals=ci,
        decision=[dict(**decision, norm=norm, median_state_norm=typical)],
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
        content = (
            render(rows)
            if rows
            else b"record,secret,public,base,sham,restrict,reverse,noise,negative_noise\n"
        )
        if args.check:
            if path.read_bytes() != content:
                raise ValueError(path)
        else:
            path.write_bytes(content)
    print(render(data["decision"]).decode())


if __name__ == "__main__":
    main()

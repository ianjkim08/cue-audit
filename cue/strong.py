"""Residual task heads and prospective forecasts for the competence study."""

import argparse
import gzip
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .competence import PLAN, SEEDS, SIZES, gate
from .forecast import labels, linear, predict, unit
from .language_results import tree_forecast
from .runner import atomic, digest, dump
from .transfer import design

RATES = (50, 60, 70, 80, 90, 95, "paired")
PRIMARY = (60, 70, 80)
ROLES = ("fit", "snli", "mnli", "anli")
BORDERS = np.cumsum((0, *SIZES))
DESTINATIONS = ROLES[1:]


def unique(root, prefix):
    dirs = list(root.glob(prefix + "-*"))
    if len(dirs) != 1:
        raise ValueError(f"expected one {prefix} run")
    return dirs[0]


def verify_source(root):
    folder = unique(root, "states")
    m = json.loads((folder / "manifest.json").read_bytes())
    if (
        digest(dump(m["config"])) != m["key"]
        or digest(Path("cue/competence.py").read_bytes()) != m["config"]["code"]
        or digest(Path("COMPETENCE_PLAN.md").read_bytes()) != PLAN
        or m["config"]["plan"] != PLAN
    ):
        raise ValueError("input provenance mismatch")
    check = json.loads((folder / "competence.json").read_bytes())
    y = np.asarray(check["gold"])
    z = np.asarray(check["logits"])
    stats = gate(y, z)
    if (
        len(y) != 512
        or not stats["passed"]
        or any(check["stats"][k] != v for k, v in stats.items())
    ):
        raise ValueError("competence check failed")
    np.testing.assert_allclose(z[:32], check["independent"], atol=1e-4, rtol=1e-4)
    return folder, m["key"], stats


def get_state(source, key, cache, seed):
    meta = json.loads((source / f"{seed}.json").read_bytes())
    filename = cache / key[:12] / f"{seed}.npz"
    if meta["key"] != key or digest(filename.read_bytes()) != meta["sha"]:
        raise ValueError("state hash mismatch")
    with np.load(filename, allow_pickle=False) as z:
        x, base, y = z["h"], z["base"], z["y"]
    n = 512 if seed == "gate" else int(BORDERS[-1])
    if (
        x.shape != (2, n, 1536)
        or base.shape != (2, n)
        or y.shape != (n,)
        or not np.isfinite(x).all()
        or not np.isfinite(base).all()
    ):
        raise ValueError("invalid states")
    return x, base, y


def assignments(y, rate, seed):
    if rate not in RATES:
        raise ValueError("invalid condition")
    u = np.random.default_rng(seed + 1000).random(len(y))
    tag = np.where(u < (0.5 if rate == "paired" else rate / 100), y, 1 - y)
    return np.stack(
        [1 - tag if rate == "paired" and epoch % 2 else tag for epoch in range(12)]
    )


def train_head(data, seed, rate):
    import torch

    x, base, gold = data
    n = SIZES[0]
    y = gold[:n]
    ids = assignments(y, rate, seed)
    rows = np.arange(n)
    center = x[:, :n].mean(axis=(0, 1)) if rate == "paired" else x[ids[0], rows].mean(0)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(1536, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.001)
    target = torch.tensor(y, dtype=torch.float32)
    rng = np.random.default_rng(9000 + seed)
    loss = torch.nn.BCEWithLogitsLoss()
    for tags in ids:
        h = torch.from_numpy(x[tags, rows] - center)
        anchor = torch.from_numpy(base[tags, rows]) * 0.5
        for ix in rng.permutation(n).reshape(-1, 32):
            optim.zero_grad()
            output = net(h[ix]).ravel() + anchor[ix]
            loss(output, target[ix]).backward()
            optim.step()
    net.eval()

    @torch.no_grad()
    def apply(x0, anchor0):
        h = net[:2](torch.from_numpy(x0 - center))
        a = net[2](h).squeeze(-1).numpy() + anchor0 * 0.5
        return h.numpy().astype(float), a.astype(float)

    return apply, float((ids == y).mean())


def train_decoder(data, apply, seed):
    x, base, _ = data
    s = slice(BORDERS[1], BORDERS[2])
    h, _ = apply(x[:, s], base[:, s])
    h = h.reshape(-1, 64)
    rng = np.random.default_rng(seed + 3030)
    return (
        linear().fit(h, labels(h)),
        linear().fit(h, rng.permutation(labels(h))),
        unit(rng.normal(size=64)),
    )


def present(data, apply, decoders, seed, role):
    x, base, _ = data
    k = ROLES.index(role)
    rows = np.arange(BORDERS[2 + k], BORDERS[3 + k])
    t = np.random.default_rng(seed + 4000 + 1000 * k).choice([-1, 1], len(rows))
    i = (t + 1) // 2
    original = base[i, rows]
    h, a = apply(x[i, rows], original)
    probe, shuffled, v = decoders
    return pd.DataFrame(
        dict(
            role=role,
            tag=t,
            logit=a,
            original=original.astype(float),
            score=t * probe.decision_function(h),
            shuffle=t * shuffled.decision_function(h),
            random=t * (h @ v),
        )
    )


def reveal(data, apply, frame, offset):
    x, base, gold = data
    rows = np.arange(offset, offset + len(frame))
    idx = (1 - frame.tag.to_numpy()) // 2
    frame["other_original"] = base[idx, rows].astype(float)
    _, z = apply(x[idx, rows], base[idx, rows])
    frame["opposite"] = z
    frame["flip"] = ((frame.logit >= 0) != (z >= 0)).astype(int)
    frame["gold"] = gold[rows]


def predictions(fit, held, seed):
    def arrays(d):
        x, w = design(d.logit.to_numpy(), d.tag.to_numpy(), d.score.to_numpy())
        residual = d.original * d.tag
        return dict(
            baseline=x,
            augmented=w,
            shuffle_pred=np.column_stack([x, d.shuffle]),
            random_pred=np.column_stack([x, d.random]),
            anchor=np.column_stack([x, residual]),
            anchor_probe=np.column_stack([w, residual]),
        )

    a, b = arrays(fit), arrays(held)
    out = {k: predict(a[k], fit.flip.values, b[k]) for k in a}
    out["tree_base"], out["tree_probe"] = tree_forecast(fit, held, seed).T
    if not np.isfinite(list(out.values())).all():
        raise ValueError("invalid predictions")
    return out


def experiment(data, cert, seed, rate):
    apply, actual = train_head(data, seed, rate)
    _, check_logits = apply(cert[0], cert[1])
    check_accuracy = float(((check_logits >= 0) == cert[2]).mean())
    decoders = train_decoder(data, apply, seed)
    fit = present(data, apply, decoders, seed, "fit")
    reveal(data, apply, fit, BORDERS[2])
    held = pd.concat(
        [present(data, apply, decoders, seed, k) for k in DESTINATIONS],
        ignore_index=True,
    )
    # Commit the forecasts in memory before scoring any held-out alternative.
    for k, prob in predictions(fit, held, seed).items():
        held[k] = prob
    reveal(data, apply, held, BORDERS[3])
    return pd.concat([fit, held], ignore_index=True), dict(
        actual=actual, check=check_accuracy, gate_logits=check_logits.tolist()
    )


def run(root, cache, seeds, output):
    import torch

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    source, key, stats = verify_source(root)
    cert = get_state(source, key, cache, "gate")
    inputs = [
        "strong",
        "forecast",
        "transfer",
        "language_results",
        "core",
        "runner",
        "competence",
    ]
    config = dict(
        files={k: digest(Path(f"cue/{k}.py").read_bytes()) for k in inputs},
        states=key,
        plan=PLAN,
        python=platform.python_version(),
        versions={
            k: version(k) for k in ["numpy", "torch", "pandas", "scipy", "scikit-learn"]
        },
        seeds=list(SEEDS),
        rates=RATES,
        check=digest((source / "competence.json").read_bytes()),
    )
    jobkey = digest(dump(config))
    folder = output / ("heads-" + jobkey[:12])
    folder.mkdir(exist_ok=True, parents=True)
    atomic(
        folder / "manifest.json",
        dump(
            dict(
                key=jobkey,
                config=config,
                gate_gold=cert[2].tolist(),
                gate_base=cert[1].tolist(),
            )
        ),
    )
    print(folder, stats, flush=True)
    for seed in seeds:
        data = get_state(source, key, cache, seed)
        for rate in RATES:
            meta = folder / f"{seed}-{rate}.json"
            path = folder / f"{seed}-{rate}.csv.gz"
            if meta.exists():
                recorded = json.loads(meta.read_bytes())
                if (
                    recorded["key"] != jobkey
                    or digest(path.read_bytes()) != recorded["sha"]
                ):
                    raise ValueError("bad job hash")
                continue
            start = time.perf_counter()
            try:
                with threadpool_limits(1), warnings.catch_warnings(record=True) as log:
                    warnings.simplefilter("always")
                    df, record = experiment(data, cert, seed, rate)
                raw = gzip.compress(
                    df.to_csv(index=False, lineterminator="\n").encode(), mtime=0
                )
                atomic(path, raw)
                atomic(
                    meta,
                    dump(
                        dict(
                            seed=seed,
                            rate=rate,
                            key=jobkey,
                            sha=digest(raw),
                            seconds=time.perf_counter() - start,
                            warnings=[str(w.message) for w in log],
                            **record,
                        )
                    ),
                )
            except Exception as exc:
                atomic(
                    folder / f"{seed}-{rate}-{time.time_ns()}.failure",
                    repr(exc).encode(),
                )
                raise
        print(seed, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("competent"))
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    a = p.parse_args()
    run(a.root, a.cache, a.seeds, a.output or a.root)

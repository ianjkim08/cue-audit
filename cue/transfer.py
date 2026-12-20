"""One-presentation language experiment. Network access is never required here."""

import argparse
import gzip
import json
import os
import platform
import time
import warnings
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast as f
from .language import tokens
from .runner import atomic, digest, dump

SEEDS = range(20, 26)
RATES = (50, 60, 70, 80, 90)
REVISIONS = {
    "mini": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "tiny": "30b0a37ccaaa32f332884b96992754e246e48c5f",
}
DATA = {
    "snli.jsonl": "5116574cb472b76221179f64ad35d7a81626bc0c7ff18b3bba3037f58417ac28",
    "mnli.parquet": "350c26950b55f460b50d36c76aef87d64b49c78812d7abf7bf97e5fede10f186",
}
SIZES = (384, 192, 384, 384, 256)


def normalize(p):
    return " ".join(p.lower().split())


def select(s, m):
    keys = sorted(s)
    old = set()
    for i, n in enumerate([100, 500, 500, 500]):
        v = keys.copy()
        np.random.default_rng(i).shuffle(v)
        old.update(v[:n])
    rng = np.random.default_rng(22812)
    rows = []
    for data, exclude, count in [
        (s, old | set(m), sum(SIZES[:-1]) * 6),
        (m, old | set(s), SIZES[-1] * 6),
    ]:
        pool = sorted(set(data) - exclude)
        if len(pool) < count:
            raise ValueError("too few eligible premises")
        rng.shuffle(pool)
        picked = []
        for k in pool[:count]:
            options = sorted(data[k].items())
            h, y = options[rng.integers(len(options))]
            picked.append((k, h, y))
        rows.append(picked)
    assert not old.intersection(r[0] for part in rows for r in part)
    assert len({r[0] for part in rows for r in part}) == sum(map(len, rows))
    blocks = {}
    n = sum(SIZES[:-1])
    for i, seed in enumerate(SEEDS):
        block = rows[0][i * n : (i + 1) * n] + rows[1][i * 256 : (i + 1) * 256]
        edges = np.cumsum((0, *SIZES))
        blocks[seed] = [block[a:b] for a, b in zip(edges, edges[1:])]
    return blocks, dict(
        old=len(old), shared=len(set(s) & set(m)), snli=len(s), mnli=len(m)
    )


def prepare(root):
    import pyarrow.parquet as pq

    for name, h in DATA.items():
        if digest((root / name).read_bytes()) != h:
            raise ValueError("data hash mismatch " + name)
    s: dict = {}
    with (root / "snli.jsonl").open(encoding="utf8") as file:
        for line in file:
            x = json.loads(line)
            if x["gold_label"] in ("entailment", "contradiction"):
                s.setdefault(normalize(x["sentence1"]), {})[x["sentence2"]] = int(
                    x["gold_label"] == "entailment"
                )
    m: dict = {}
    d = pq.read_table(root / "mnli.parquet")
    assert json.loads(d.schema.metadata[b"huggingface"])["info"]["features"]["label"][
        "names"
    ] == ["entailment", "neutral", "contradiction"]
    for p, h, y in zip(*(d[k].to_pylist() for k in ("premise", "hypothesis", "label"))):
        if y in [0, 2]:
            m.setdefault(normalize(p), {})[h] = int(y == 0)
    return select(s, m)


def design(a, t, score):
    base = f.features(a, t, np.zeros(len(t), int))[1][:, 9:]
    return base, np.column_stack([base, score])


@lru_cache
def chain_fit(seed):
    seed += 80
    tr, cal, fit, _ = f.split("chain", seed, None)
    state = f.train(tr, seed, 0.9, "visible", 40)[0][40]
    c = np.vstack([f.present(state, cal[0], v)[0] for v in (-1, 1)])
    probe = f.linear().fit(c, f.labels(c))
    t = np.random.default_rng(seed + 4000).choice([-1, 1], len(fit[0]))
    h, a = f.present(state, fit[0], t)
    _, z = f.present(state, fit[0], -t)
    return (*design(a, t, t * probe.decision_function(h)), (a >= 0) != (z >= 0))


def forecast(fit, test, seed):
    x, w = design(fit.logit.values, fit.tag.values, fit.score.values)
    v, u = design(test.logit.values, test.tag.values, test.score.values)
    y = fit.flip.values
    cx, cw, cy = chain_fit(seed)
    result = dict(
        baseline=f.predict(x, y, v),
        augmented=f.predict(w, y, u),
        chain_base=f.predict(cx, cy, v),
        chain_probe=f.predict(cw, cy, u),
    )
    for k in ["random", "shuffled"]:
        result[k + "_pred"] = f.predict(
            np.column_stack([x, fit[k]]), y, np.column_stack([v, test[k]])
        )
    assert np.isfinite(list(result.values())).all()
    return result


def tensorize(tok, groups):
    import torch

    data = []
    seen: set = set()
    for rows in groups:
        x = torch.tensor([tokens(tok, p, h)[:2] for p, h, _ in rows])
        assert torch.all((x[:, 0] != x[:, 1]).sum(1) == 1)
        keys = {tuple(v) for v in x[:, 0].tolist()}
        if seen.intersection(keys) or len(keys) != len(rows):
            raise ValueError("duplicate encoded pair")
        seen.update(keys)
        data.append((x, torch.tensor([y for _, _, y in rows])))
    return data


def experiment(model_path, parts, seed, rate, pad):
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=2,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.resize_token_embeddings(30525, mean_resizing=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    x, y = parts[0]
    tags = torch.where(torch.rand(len(y)) < rate / 100, y, 1 - y)
    train = x[torch.arange(len(y)), tags]
    model.train()
    for ix in torch.randperm(len(y)).split(8):
        batch = train[ix]
        batch = batch[:, : int(batch.ne(pad).sum(1).max())]
        optimizer.zero_grad()
        model(
            input_ids=batch, attention_mask=batch.ne(pad), labels=y[ix]
        ).loss.backward()
        optimizer.step()
    model.eval()

    @torch.no_grad()
    def forward(x):
        lengths = x.ne(pad).sum(1)
        order = lengths.argsort(stable=True)
        states = []
        logits = []
        for i in order.split(32):
            batch = x[i, : int(lengths[i].max())]
            output = model(
                input_ids=batch, attention_mask=batch.ne(pad), output_hidden_states=True
            )
            states.append(output.hidden_states[-1][:, 0].numpy())
            logits.append((output.logits[:, 1] - output.logits[:, 0]).numpy())
        rev = order.argsort().numpy()
        return np.concatenate(states)[rev].astype(float), np.concatenate(logits)[
            rev
        ].astype(float)

    c, _ = forward(torch.cat([parts[1][0][:, j] for j in (0, 1)]))
    probe = f.linear().fit(c, f.labels(c))
    rng = np.random.default_rng(seed + 2000)
    shuffle = f.linear().fit(c, rng.permutation(f.labels(c)))
    random = f.unit(rng.normal(size=c.shape[1]))

    def observe(part, offset):
        x, _ = part
        t = np.random.default_rng(seed + offset).choice([-1, 1], len(x))
        h, a = forward(x[np.arange(len(x)), (t + 1) // 2])
        return pd.DataFrame(
            dict(
                tag=t,
                logit=a,
                score=t * probe.decision_function(h),
                shuffled=t * shuffle.decision_function(h),
                random=t * (h @ random),
            )
        )

    def reveal(df, part):
        x, y = part
        _, z = forward(x[np.arange(len(x)), (1 - df.tag.values) // 2])
        df["opposite"] = z
        df["flip"] = ((df.logit >= 0) != (z >= 0)).astype(int)
        df["gold"] = y.numpy()

    fit = observe(parts[2], 4000)
    reveal(fit, parts[2])
    test = pd.concat(
        [observe(parts[3], 5000), observe(parts[4], 6000)], ignore_index=True
    )
    preds = forecast(fit, test, seed)
    for k, v in preds.items():
        test[k] = v
    # Counterfactuals and gold labels are accessed only after forecasts are fixed.
    snli = test.iloc[:384].copy()
    mnli = test.iloc[384:].copy()
    reveal(snli, parts[3])
    reveal(mnli, parts[4])
    frames = []
    for name, frame in zip(["fit", "snli", "mnli"], [fit, snli, mnli]):
        frame["role"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), float((tags == y).float().mean())


def run(args):
    import torch
    from transformers import AutoTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()
    torch.use_deterministic_algorithms(True)
    path = args.model
    if path.name != REVISIONS[args.encoder]:
        raise ValueError("wrong snapshot")
    blocks, audit = prepare(args.data)
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    assert len(tok) == 30522
    codes = ["[META0]", "[META1]", "[CLEAN]"]
    tok.add_special_tokens({"additional_special_tokens": codes})
    assert [tok.encode(k, add_special_tokens=False) for k in codes] == [
        [30522],
        [30523],
        [30524],
    ]
    files = [
        "LANGUAGE_PLAN.md",
        "cue/transfer.py",
        "cue/forecast.py",
        "cue/core.py",
        "cue/language.py",
        "cue/runner.py",
        "baseline/audit.py",
    ]
    cfg = dict(
        encoder=args.encoder,
        revision=path.name,
        weights={p.name: digest(p.read_bytes()) for p in path.iterdir() if p.is_file()},
        inputs=DATA,
        files={k: digest(Path(k).read_bytes()) for k in files},
        python=platform.python_version(),
        cpu=platform.processor(),
        versions={
            n: version(n)
            for n in (
                "torch",
                "numpy",
                "transformers",
                "scikit-learn",
                "pyarrow",
                "pandas",
                "scipy",
                "tokenizers",
            )
        },
        threads=torch.get_num_threads(),
        blas=os.getenv("OPENBLAS_NUM_THREADS"),
        audit=audit,
        partitions={
            str(s): [digest(dump(rows)) for rows in b] for s, b in blocks.items()
        },
    )
    key = digest(dump(cfg))
    folder = args.root / (args.encoder + "-" + key[:12])
    folder.mkdir(exist_ok=True, parents=True)
    atomic(folder / "manifest.json", dump(dict(config=cfg, key=key)))
    print(folder, audit, flush=True)
    for seed in args.seeds:
        parts = tensorize(tok, blocks[seed])
        for rate in args.rates:
            name = f"{seed}-{rate}"
            meta = folder / (name + ".json")
            dest = folder / (name + ".csv.gz")
            if meta.exists():
                saved = json.loads(meta.read_bytes())
                if saved["key"] != key or saved["sha"] != digest(dest.read_bytes()):
                    raise ValueError("cache mismatch")
                continue
            started = time.perf_counter()
            try:
                with warnings.catch_warnings(record=True) as log:
                    warnings.simplefilter("always")
                    df, actual = experiment(path, parts, seed, rate, tok.pad_token_id)
                raw = gzip.compress(
                    df.to_csv(index=False, lineterminator="\n").encode(), mtime=0
                )
                atomic(dest, raw)
                elapsed = time.perf_counter() - started
                atomic(
                    meta,
                    dump(
                        dict(
                            seed=seed,
                            rate=rate,
                            actual=actual,
                            key=key,
                            sha=digest(raw),
                            seconds=elapsed,
                            warnings=list(set(str(w.message) for w in log)),
                        )
                    ),
                )
                print(name, round(elapsed, 2), flush=True)
            except Exception as exc:
                atomic(folder / f"{name}-{time.time_ns()}.failure", repr(exc).encode())
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", choices=REVISIONS)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=Path("transfer"))
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS)
    )
    parser.add_argument("--rates", nargs="+", type=int, choices=RATES, default=RATES)
    run(parser.parse_args())

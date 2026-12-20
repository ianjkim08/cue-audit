"""Build disjoint extra SNLI fit blocks and unused mismatched MultiNLI blocks."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .competence import FILES, REV, SEEDS, encode, infer, partitions
from .runner import atomic, digest, dump
from .strong import verify_source
from .transfer import normalize, select


def groups(path):
    import pyarrow.parquet as pq

    d = pq.read_table(path, columns=["premise", "hypothesis", "label"])
    g: dict = {}
    for p, h, y in zip(*(d[k].to_pylist() for k in ("premise", "hypothesis", "label"))):
        if y in (0, 2):
            g.setdefault(normalize(p), {})[h] = (p, int(y == 0))
    return g


def split(data):
    old, _ = partitions(data)
    prior = {normalize(r[0]) for block in old.values() for r in block}
    s = groups(data / "snli.parquet")
    m = groups(data / "mnli.parquet")
    dest = groups(data / "mismatched.parquet")
    blocks, _ = select(s, m)
    previous = {r[0] for parts in blocks.values() for part in parts for r in part}
    keys = sorted(s)
    for i, n in enumerate((100, 500, 500, 500)):
        v = keys.copy()
        np.random.default_rng(i).shuffle(v)
        previous.update(v[:n])
    if len(previous) != 11196:
        raise ValueError("unexpected historical sample")
    rng = np.random.default_rng(314159)

    def draw(g, excluded, n):
        pool = sorted(set(g) - excluded)
        if len(pool) < n * 12:
            raise ValueError("insufficient premises")
        rng.shuffle(pool)
        result = []
        for k in pool[: n * 12]:
            opts = sorted(g[k].items())
            h, (p, y) = opts[rng.integers(len(opts))]
            result.append((p, h, y))
        return result

    fit = draw(s, previous | prior | set(dest) | set(m), 896)
    test = draw(dest, previous | prior | set(s) | set(m), 144)
    if len({normalize(k) for k, _, _ in fit + test}) != 12480:
        raise ValueError("overlap")
    return {
        seed: fit[i * 896 : (i + 1) * 896] + test[i * 144 : (i + 1) * 144]
        for i, seed in enumerate(SEEDS)
    }


def extract(data, cache, source):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder, key, _ = verify_source(source)
    config = json.loads((folder / "manifest.json").read_bytes())["config"]
    model_path = data / REV
    for name, sha in config["models"].items():
        if digest((model_path / name).read_bytes()) != sha:
            raise ValueError(name)
    blocks = split(data)
    cache.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True
    ).eval()
    for seed, rows in blocks.items():
        started = time.perf_counter()
        cfg = dict(
            plan=digest(Path("SIZE_PLAN.md").read_bytes()),
            code=digest(Path(__file__).read_bytes()),
            source=key,
            inputs=FILES,
            rows=digest(dump(rows)),
            ids=[digest(normalize(p).encode()) for p, _, _ in rows],
        )
        meta = cache / f"{seed}.json"
        file = cache / f"{seed}.npz"
        if meta.exists():
            old = json.loads(meta.read_bytes())
            if old["config"] != cfg or old["sha"] != digest(file.read_bytes()):
                raise ValueError("stale cache")
            continue
        a, b = [encode(tok, rows, t) for t in ("A", "B")]
        if any(
            x[1] != 250 or y[1] != 387 or x[:1] + x[2:] != y[:1] + y[2:]
            for x, y in zip(a, b)
        ):
            raise ValueError("non-tag change")
        z = infer(model, a + b, True).reshape(2, len(rows), -1)
        np.savez(
            file,
            h=z[:, :, 3:],
            base=z[:, :, 1] - z[:, :, 0],
            y=np.array([y for _, _, y in rows]),
        )
        elapsed = time.perf_counter() - started
        atomic(
            meta, dump(dict(config=cfg, sha=digest(file.read_bytes()), seconds=elapsed))
        )
        print(seed, elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path("competent"))
    args = p.parse_args()
    extract(args.data, args.cache, args.source)

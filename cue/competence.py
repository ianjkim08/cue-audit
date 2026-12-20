"""Validate the pretrained model and cache frozen single-presentation states outside the release."""

import argparse
import json
import platform
import time
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import numpy as np

from .runner import atomic, digest, dump

REV = "b14d131f9d32668a5e6a982729b57ff6ed5dfcbd"
PLAN = "5929d39d9b2ba2e2085c975b77613aa12427fbe4e28050e12d148f6a8b24b393"
SEEDS = range(40, 52)
SIZES = (160, 64, 128, 128, 128, 96)
FILES = {
    "snli": "ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620",
    "mnli": "350c26950b55f460b50d36c76aef87d64b49c78812d7abf7bf97e5fede10f186",
    "snli-validation": "00f5ed8deaed007fef3022f0215b287efbab815b1bb31ac3f3ff4f4129d41ffe",
    "snli-test": "4696deda851c4d2385f26b58f2e13f9ed9f08ea7b42a3f4c2b97a9d08448878c",
    "mismatched": "6b0e1231cebedd255000a7d1732af37ad0500902239db625e231ed77c0c8f2f8",
    "test_r1": "c4a3d304c4671941d6bad5a07632a79713c5a1be485ccf75b81b6df93f61045e",
    "test_r2": "df5daccdd5623cfcaa34be0100721783485f4181a42796b1d0ac0cd7601e7acb",
    "test_r3": "3232c4217979da00b2cd6ed97d099a8a8edf04530193ea52e3c8d69190de92a2",
}
SAMPLES = (0, 0, 3200, 3072, 1536, 384, 384, 384)


def partitions(data):
    import pyarrow.parquet as pq

    rng = np.random.default_rng(17821)
    seen: set = set()
    chosen = {}
    counts = {}
    for (name, sha), n in zip(FILES.items(), SAMPLES):
        path = data / (name + ".parquet")
        if digest(path.read_bytes()) != sha:
            raise ValueError("input hash mismatch " + name)
        table = pq.read_table(path, columns=["premise", "hypothesis", "label"])
        mapping = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"][
            "label"
        ]["names"]
        if mapping != ["entailment", "neutral", "contradiction"]:
            raise ValueError("unexpected labels")
        grouped: dict = {}
        for p, h, k in zip(
            *[table[v].to_pylist() for v in ("premise", "hypothesis", "label")]
        ):
            if k not in (0, 2):
                continue
            key = " ".join(p.lower().split())
            grouped.setdefault(key, {})[h] = (p, h, int(k == 0))
        keys = sorted(set(grouped) - seen)
        seen.update(grouped)
        counts[name] = [len(grouped), len(keys), n]
        if not n:
            continue
        if len(keys) < n:
            raise ValueError("insufficient premises")
        rng.shuffle(keys)
        rows = []
        for k in keys[:n]:
            options = sorted(grouped[k].values())
            rows.append(options[rng.integers(len(options))])
        chosen[name] = rows
    val = chosen["snli-validation"]
    blocks = {"gate": val[:512]}
    for i, s in enumerate(SEEDS):
        rows = (
            val[512 + i * 224 : 512 + (i + 1) * 224]
            + chosen["snli-test"][i * 256 : (i + 1) * 256]
            + chosen["mismatched"][i * 128 : (i + 1) * 128]
        )
        for j in (1, 2, 3):
            rows += chosen[f"test_r{j}"][i * 32 : (i + 1) * 32]
        blocks[str(s)] = rows
    keys = [" ".join(p.lower().split()) for b in blocks.values() for p, _, _ in b]
    if len(keys) != len(set(keys)) or len(keys) != 512 + len(SEEDS) * sum(SIZES):
        raise ValueError("premise overlap")
    return blocks, counts


def wilson(hits, n):
    if not 0 <= hits <= n or not n:
        raise ValueError("invalid binomial counts")
    z = 1.959963984540054
    p = hits / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def gate(y, logits):
    if (
        set(np.unique(y)) != {0, 1}
        or logits.shape != (len(y), 3)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("bad gate inputs")
    correct = (logits[:, 1] >= logits[:, 0]) == y
    recalls = [float(correct[y == i].mean()) for i in [0, 1]]
    ci = wilson(int(correct.sum()), len(y))
    return dict(
        n=len(y),
        hits=int(correct.sum()),
        accuracy=float(correct.mean()),
        ci=ci,
        recalls=recalls,
        balanced=float(np.mean(recalls)),
        native=float((logits.argmax(1) == y).mean()),
        passed=bool(correct.mean() >= 0.80 and ci[0] > 0.75 and min(recalls) >= 0.70),
    )


def encode(tok, rows, tag):
    front = "" if tag is None else tag + ": "
    return tok(
        [front + p for p, _, _ in rows],
        [h for _, h, _ in rows],
        truncation=True,
        max_length=128,
        return_attention_mask=False,
    )["input_ids"]


def infer(model, ids, states):
    import torch

    idx = np.argsort(list(map(len, ids)), kind="stable")
    result = []
    with torch.inference_mode():
        for start in range(0, len(idx), 16):
            seq = [ids[i] for i in idx[start : start + 16]]
            batch = torch.tensor([x + [1] * (len(seq[-1]) - len(x)) for x in seq])
            out = model(
                input_ids=batch, attention_mask=batch.ne(1), output_hidden_states=states
            )
            if states:
                h = out.hidden_states[-1][:, :2].flatten(1)
                result.append(torch.cat([out.logits, h], dim=1).numpy())
            else:
                result.append(out.logits.numpy())
    return np.concatenate(result)[idx.argsort()]


def check(model, tok, rows, folder):
    import torch

    start = time.perf_counter()
    y = np.array([r[-1] for r in rows])
    logits = infer(model, encode(tok, rows, None), False)
    stats = gate(y, logits)
    # Unsorted, unpadded, separate tokenization and explicit classifier invocation.
    other = []
    with torch.inference_mode():
        for p, h, _ in rows[:32]:
            pair = tok(p, h, truncation=True, max_length=128, return_tensors="pt")
            state = model.roberta(**pair).last_hidden_state
            other.append(model.classifier(state)[0].numpy())
    np.testing.assert_allclose(logits[:32], other, rtol=1e-4, atol=1e-4)
    np.testing.assert_equal(logits[:32].argmax(1), np.argmax(other, axis=1))
    stats.update(
        max_error=float(np.abs(logits[:32] - other).max()),
        seconds=time.perf_counter() - start,
    )
    raw = dump(
        dict(
            gold=y.tolist(),
            logits=logits.tolist(),
            independent=np.asarray(other).tolist(),
            stats=stats,
        )
    )
    atomic(folder / "competence.json", raw)
    print(stats, flush=True)
    if not stats["passed"]:
        raise ValueError("failed competence gate")


def extract(data, model_path, cache, root):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if (
        model_path.name != REV
        or digest(Path("COMPETENCE_PLAN.md").read_bytes()) != PLAN
    ):
        raise ValueError("plan or revision mismatch")
    blocks, counts = partitions(data)
    cfg = dict(
        plan=PLAN,
        code=digest(Path(__file__).read_bytes()),
        revision=REV,
        inputs=FILES,
        counts=counts,
        blocks={n: digest(dump(rows)) for n, rows in blocks.items()},
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        models={
            p.name: digest(p.read_bytes()) for p in model_path.iterdir() if p.is_file()
        },
        versions={
            k: version(k)
            for k in [
                "torch",
                "numpy",
                "transformers",
                "scikit-learn",
                "pyarrow",
                "tokenizers",
            ]
        },
    )
    key = digest(dump(cfg))
    folder = root / ("states-" + key[:12])
    folder.mkdir(exist_ok=True, parents=True)
    cache = cache / key[:12]
    cache.mkdir(exist_ok=True, parents=True)
    atomic(folder / "manifest.json", dump(dict(key=key, config=cfg)))
    print(folder, counts, flush=True)
    torch.use_deterministic_algorithms(True)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model_path, **opts)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, use_safetensors=True, **opts
    ).eval()
    if tok.pad_token_id != 1 or [
        model.config.id2label[i].lower() for i in range(3)
    ] != ["contradiction", "entailment", "neutral"]:
        raise ValueError("unexpected model")
    if not (folder / "competence.json").exists():
        check(model, tok, blocks["gate"], folder)
    if not json.loads((folder / "competence.json").read_bytes())["stats"]["passed"]:
        raise ValueError("gate failed")
    for name, rows in blocks.items():
        dest = cache / (name + ".npz")
        meta = folder / (name + ".json")
        if meta.exists() and dest.exists():
            if digest(dest.read_bytes()) != json.loads(meta.read_bytes())["sha"]:
                raise ValueError("corrupt states")
            continue
        start = time.perf_counter()
        a, b = [encode(tok, rows, t) for t in ["A", "B"]]
        for x, z in zip(a, b):
            if x[1] != 250 or z[1] != 387 or x[2:] != z[2:] or x[0] != z[0]:
                raise ValueError("non-tag tokens changed")
        v = infer(model, a + b, True).reshape(2, len(rows), -1)
        buf = BytesIO()
        np.savez(
            buf,
            h=v[:, :, 3:],
            base=v[:, :, 1] - v[:, :, 0],
            y=np.array([r[-1] for r in rows]),
        )
        atomic(dest, buf.getvalue())
        elapsed = time.perf_counter() - start
        atomic(
            meta,
            dump(
                dict(
                    key=key,
                    n=len(rows),
                    sha=digest(buf.getvalue()),
                    seconds=elapsed,
                    at_limit=sum(len(x) == 128 for x in a),
                )
            ),
        )
        print(name, len(rows), round(elapsed, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("competent"))
    args = p.parse_args()
    extract(args.data, args.model, args.cache, args.root)

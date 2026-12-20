"""Pinned, disjoint SICK holdout and model-specific paired states."""

import argparse
import csv
import io
import json
import random
import re
import time
import zipfile
from pathlib import Path

import numpy as np

from .competence import FILES, REV, SEEDS, encode, gate, partitions
from .runner import atomic, digest, dump
from .size_data import split

PLAN = "002dbd044562450fdb15d218fe21a863d04b7612dc06f5f37a071202d5f5274e"
BERT = "cfa538a0fddbbd978fefe8966c1aeff7ad409c90"
SICK = "da272af924399fc2de4889ed55383e38822c10d16c4a949a89d597d09a0b7912"
MODEL = {
    "config.json": "d6d658b44d7260410d8aa3f6cd585016656dfe57dd57855c070f86ddcb257385",
    "model.safetensors": "16d47e5948c7076ecfe8b9d343c0d1474cd600f18405c40cfcf183605787af41",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "b14aa6b1f8966dc2fdb598f7c1371c6bcfc9a2072773aab2c51830ca02dc2bd1",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def canonical(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def select(records, seen, count=1296):
    random.Random(3701).shuffle(records)
    used: set = set()
    rows = []
    audit = []
    for r in records:
        if r["entailment_label"] == "NEUTRAL":
            continue
        a, b, c, d = [
            r["sentence_" + k] for k in ("A", "B", "A_original", "B_original")
        ]
        keys = list(map(canonical, [a, b, c, d]))
        if set(keys) & used or set(keys[:2]) & seen:
            continue
        used.update(keys)
        rows.append((a, b, int(r["entailment_label"] == "ENTAILMENT")))
        audit.append(
            dict(
                pair=int(r["pair_ID"]),
                split=r["SemEval_set"],
                strict=not bool(set(keys) & seen),
                hashes=[digest(k.encode()) for k in keys],
            )
        )
        if len(rows) == count:
            return rows, audit
    raise ValueError("insufficient SICK families")


def destination(data):
    import pyarrow.parquet as pq

    seen: set = set()
    for stem, sha in FILES.items():
        f = data / (stem + ".parquet")
        if digest(f.read_bytes()) != sha:
            raise ValueError(stem)
        for col in ["premise", "hypothesis"]:
            seen.update(
                map(canonical, pq.read_table(f, columns=[col])[col].to_pylist())
            )
    archive = data / "SICK.zip"
    if digest(archive.read_bytes()) != SICK:
        raise ValueError("SICK digest")
    with zipfile.ZipFile(archive) as z:
        return select(
            list(
                csv.DictReader(io.StringIO(z.read("SICK.txt").decode()), delimiter="\t")
            ),
            seen,
        )


def forward(model, ids, pad, order):
    import torch

    idx = np.argsort(list(map(len, ids)), kind="stable")
    results = []
    with torch.inference_mode():
        for i in range(0, len(ids), 16):
            seq = [ids[j] for j in idx[i : i + 16]]
            x = torch.tensor([s + [pad] * (len(seq[-1]) - len(s)) for s in seq])
            out = model(
                input_ids=x, attention_mask=x.ne(pad), output_hidden_states=True
            )
            h = out.hidden_states[-1][:, :2].flatten(1)
            results.append(torch.cat([out.logits[:, order], h], 1).numpy())
    return np.concatenate(results)[idx.argsort()]


def extract(data, cache, root, source):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if digest(Path("REPLICATION_PLAN.md").read_bytes()) != PLAN:
        raise ValueError("plan")
    cache.mkdir(exist_ok=True, parents=True)
    root.mkdir(exist_ok=True, parents=True)
    torch.use_deterministic_algorithms(True)
    dest, audit = destination(data)
    old, _ = partitions(data)
    extra = split(data)
    original = json.loads(next(source.glob("states-*/manifest.json")).read_bytes())[
        "config"
    ]
    for name, rev, files, order in [
        ("bert", BERT, MODEL, [2, 0, 1]),
        ("roberta", REV, original["models"], [0, 1, 2]),
    ]:
        directory = data / rev
        if any(digest((directory / k).read_bytes()) != v for k, v in files.items()):
            raise ValueError("weights")
        tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).eval()
        if [model.config.id2label[i].lower() for i in order] != [
            "contradiction",
            "entailment",
            "neutral",
        ]:
            raise ValueError("label order")
        pad = tok.pad_token_id

        def run(rows, tag=None):
            return forward(model, encode(tok, rows, tag), pad, order)

        cert = old["gate"]
        z = run(cert)[:, :3]
        stats = gate(np.array([r[2] for r in cert]), z)
        independent = []
        with torch.inference_mode():
            for a, b, _ in cert[:32]:
                pair = tok(a, b, truncation=True, max_length=128, return_tensors="pt")
                if name == "bert":
                    h = model.distilbert(**pair).last_hidden_state[:, 0]
                    logits = model.classifier(torch.relu(model.pre_classifier(h)))
                else:
                    logits = model.classifier(model.roberta(**pair).last_hidden_state)
                independent.append(logits[0, order].numpy())
        np.testing.assert_allclose(z[:32], independent, atol=1e-4, rtol=1e-4)
        np.testing.assert_array_equal(z[:32].argmax(1), np.argmax(independent, axis=1))
        print(name, stats, flush=True)
        info = dict(
            plan=PLAN,
            code=digest(Path(__file__).read_bytes()),
            revision=rev,
            files=files,
            archive=SICK,
            inputs=FILES,
            audit=audit,
            gate_gold=[r[-1] for r in cert],
            gate_logits=z.tolist(),
            independent=np.array(independent).tolist(),
            raw=run(dest)[:, :3].tolist(),
            gold=[r[-1] for r in dest],
            stats=stats,
            torch=torch.__version__,
            threads=torch.get_num_threads(),
        )
        atomic(root / f"{name}.json", dump(info))
        blocks = {}
        if name == "bert":
            blocks["gate"] = cert
            for seed in SEEDS:
                blocks[str(seed)] = old[str(seed)][:352] + extra[seed]
        blocks["sick"] = dest
        for label, rows in blocks.items():
            start = time.perf_counter()
            file = cache / f"{name}-{label}.npz"
            meta = root / f"{name}-{label}.json"
            key = digest(dump([info["code"], PLAN, rev, rows]))
            if meta.exists() and file.exists():
                prev = json.loads(meta.read_bytes())
                if prev["key"] != key or prev["sha"] != digest(file.read_bytes()):
                    raise ValueError("cache mismatch")
                continue
            a, b = [encode(tok, rows, t) for t in ("A", "B")]
            if any(
                x[1] == y[1] or x[:1] + x[2:] != y[:1] + y[2:] for x, y in zip(a, b)
            ):
                raise ValueError("prefix")
            v = forward(model, a + b, pad, order).reshape(2, len(rows), -1)
            np.savez(
                file,
                h=v[:, :, 3:],
                base=v[:, :, 1] - v[:, :, 0],
                y=np.array([r[-1] for r in rows]),
            )
            seconds = time.perf_counter() - start
            atomic(
                meta,
                dump(
                    dict(
                        key=key,
                        sha=digest(file.read_bytes()),
                        n=len(rows),
                        seconds=seconds,
                        ids=[a[0][1], b[0][1]],
                    )
                ),
            )
            print(label, seconds, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("replication"))
    p.add_argument("--source", type=Path, default=Path("competent"))
    args = p.parse_args()
    extract(args.data, args.cache, args.root, args.source)

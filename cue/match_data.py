"""Construct the previously unused XNLI holdout and cache paired embeddings."""

import argparse
import csv
import io
import json
import random
import time
import zipfile
from pathlib import Path

import numpy as np

from .competence import FILES, encode
from .replica_data import SICK, canonical, forward
from .runner import atomic, digest, dump

PLAN = "19cdd3c08741086749aa1f61148daf3aa247c1f8845d1c51ebe59ab52710df75"
SHA = "8f0fd1e105091e0f11cd37f9b2bc382f16de9949aa9471e1366b2605ba037167"
URL = "https://huggingface.co/datasets/facebook/xnli/resolve/b8dd5d7af51114dbda02c0e3f6133f332186418e/en/test-00000-of-00001.parquet"


def sample(records, seen, n=1536):
    order = list(enumerate(records))
    random.Random(61337).shuffle(order)
    rows = []
    audit = []
    for i, x in order:
        if x["label"] not in (0, 2):
            continue
        a, b = x["premise"], x["hypothesis"]
        keys = [canonical(s) for s in (a, b)]
        if not all(keys) or keys[0] == keys[1] or seen.intersection(keys):
            continue
        seen.update(keys)
        rows.append((a, b, int(x["label"] == 0)))
        audit.append([i, *[digest(k.encode()) for k in keys]])
        if len(rows) == n:
            return rows, audit
    raise ValueError("insufficient unique pairs")


def holdout(data):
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
    z = data / "SICK.zip"
    f = data / "xnli-en.parquet"
    if digest(z.read_bytes()) != SICK or digest(f.read_bytes()) != SHA:
        raise ValueError("input hash")
    with zipfile.ZipFile(z) as archive:
        for r in csv.DictReader(
            io.StringIO(archive.read("SICK.txt").decode()), delimiter="\t"
        ):
            seen.update(
                canonical(r["sentence_" + k])
                for k in ("A", "B", "A_original", "B_original")
            )
    table = pq.read_table(f)
    if json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"][
        "names"
    ] != ["entailment", "neutral", "contradiction"]:
        raise ValueError("class order")
    return sample(table.to_pylist(), seen)


def extract(data, cache, root, source):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if digest(Path("MATCH_PLAN.md").read_bytes()) != PLAN:
        raise ValueError("plan")
    torch.use_deterministic_algorithms(True)
    cache.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    rows, audit = holdout(data)
    manifest = dict(
        plan=PLAN,
        xnli=SHA,
        inputs=FILES,
        sick=SICK,
        rows=digest(dump(rows)),
        ids=audit,
        gold=[r[2] for r in rows],
        code=digest(Path(__file__).read_bytes()),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
    )
    atomic(root / "manifest.json", dump(manifest))
    print("Holdout", len(rows), sum(manifest["gold"]), flush=True)
    for name, order in [("bert", [2, 0, 1]), ("roberta", [0, 1, 2])]:
        info = json.loads((source / f"{name}.json").read_bytes())
        folder = data / info["revision"]
        if any(
            digest((folder / k).read_bytes()) != v for k, v in info["files"].items()
        ):
            raise ValueError("checkpoint")
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).eval()
        if [model.config.id2label[i].lower() for i in order] != [
            "contradiction",
            "entailment",
            "neutral",
        ]:
            raise ValueError("model labels")
        a, b = [encode(tok, rows, t) for t in ("A", "B")]
        if any(x[1] == y[1] or x[:1] + x[2:] != y[:1] + y[2:] for x, y in zip(a, b)):
            raise ValueError("non-tag difference")
        start = time.perf_counter()
        v = forward(model, a + b, tok.pad_token_id, order).reshape(2, len(rows), -1)
        path = cache / f"{name}.npz"
        np.savez(
            path,
            h=v[:, :, 3:],
            base=v[:, :, 1] - v[:, :, 0],
            y=np.asarray(manifest["gold"]),
        )
        sec = time.perf_counter() - start
        atomic(
            root / f"{name}.json",
            dump(
                dict(
                    sha=digest(path.read_bytes()),
                    manifest=digest(dump(manifest)),
                    revision=info["revision"],
                    seconds=sec,
                    limit=sum(len(x) == 128 for x in a),
                    marker=[a[0][1], b[0][1]],
                )
            ),
        )
        print(name, sec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("matched"))
    p.add_argument("--source", type=Path, default=Path("replication"))
    args = p.parse_args()
    extract(args.data, args.cache, args.root, args.source)

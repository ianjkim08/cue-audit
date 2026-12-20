"""Construct the article-disjoint FEVER calibration and evaluation sets and cache paired embeddings."""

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
from .match_data import SHA
from .replica_data import SICK, canonical, forward
from .runner import atomic, digest, dump

PLAN = "a9fda6844bc7ce57dd078e6efbb98aa3ee5be87ccf78c7823c7ac66e1c9bf579"
REVISION = "a6b8d891d393e97a4efac791afffb2d7de5e57c6"
FEVER = {
    "test": "3f4c9a9c6919f9a08af2ad2bcb9cc2be77a656169d93ff69a68fbd750c677b9e",
    "valid": "5da0ccc0ccf77f974611de13f8aac6f78c6bba6293912835099eb6029baa85d9",
    "train": "bfa7b19109af675e5ce914dd96779b6382ca5c8c60d32c38e26f0072dd32f1c1",
}


def select(records, split, count, seen, pages, claims):
    order = list(enumerate(records))
    random.Random(7100 + list(FEVER).index(split)).shuffle(order)
    output = []
    for i, r in order:
        if r["label"] not in ("SUPPORTS", "REFUTES") or len(r["evidence"]) != 1:
            continue
        title, _, ev = r["evidence"][0]
        if not ev or len(ev.split()) > 36:
            continue
        claim = r["claim"]
        page = (
            title.replace("_", " ")
            .replace("-LRB-", "(")
            .replace("-RRB-", ")")
            .replace("-COLON-", ":")
        )
        premise = page + ". " + ev
        k = canonical(page)
        keys = [canonical(x) for x in (ev, premise, claim)]
        cid = r["original_id"]
        if (
            not k
            or k in pages
            or cid in claims
            or not all(keys)
            or seen.intersection(keys)
            or len(set(keys)) != 3
        ):
            continue
        pages.add(k)
        claims.add(cid)
        seen.update(keys)
        info = dict(
            split=split,
            row=i,
            claim_id=cid,
            article=digest(k.encode()),
            text=[digest(x.encode()) for x in keys],
        )
        output.append(((premise, claim, int(r["label"] == "SUPPORTS")), info))
        if len(output) == count:
            return output
    raise ValueError(
        "insufficient eligible articles: " + split + " " + str(len(output))
    )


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

    for col in ["premise", "hypothesis"]:
        seen.update(map(canonical, pq.read_table(f, columns=[col])[col].to_pylist()))
    pages: set = set()
    claims: set = set()
    chosen = {}
    for split, sha in FEVER.items():
        file = data / f"fever-{split}.jsonl"
        if digest(file.read_bytes()) != sha:
            raise ValueError(split)
        with file.open(encoding="utf8") as stream:
            records = [json.loads(line) for line in stream]
        chosen[split] = select(
            records, split, 1536 if split == "train" else 480, seen, pages, claims
        )
    pairs = []
    for i in range(12):
        for name, n in [("train", 128), ("test", 40), ("valid", 40)]:
            pairs.extend(chosen[name][n * i : n * (i + 1)])
    return [x for x, _ in pairs], [m for _, m in pairs]


def extract(data, cache, root, source):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if digest(Path("CALIBRATION_PLAN.md").read_bytes()) != PLAN:
        raise ValueError("plan")
    torch.use_deterministic_algorithms(True)
    cache.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    rows, audit = holdout(data)
    manifest = dict(
        plan=PLAN,
        xnli=SHA,
        fever=FEVER,
        revision=REVISION,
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
    p.add_argument("--root", type=Path, default=Path("calibrated"))
    p.add_argument("--source", type=Path, default=Path("replication"))
    args = p.parse_args()
    extract(args.data, args.cache, args.root, args.source)

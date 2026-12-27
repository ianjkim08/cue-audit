"""Build the new corpus from pinned public Parquet files. No network or model calls."""

import ast
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path("contact_data")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def candidates(path, src):
    import pyarrow.parquet as pq

    key = "entities" if src == "mask" else "spans"
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=2048, columns=["text", "document_type", "uid", key]
    ):
        for item in batch.to_pylist():
            s = item["text"]
            if not 65 <= len(s) <= 560 or s.count("@") != 1:
                continue
            spans = ast.literal_eval(item[key])
            if src == "mask":
                values = [(v["entity"], "email" in v["types"]) for v in spans]
            else:
                values = [(v["text"], v["label"] == "email") for v in spans]
            values = [(str(v), flag) for v, flag in values]
            if sum(flag for _, flag in values) != 1:
                continue
            addr = next(t for t, flag in values if flag)
            if not addr or addr not in s or "@" not in addr:
                continue
            a, b = s.split(addr)
            for v, flag in sorted(values, key=lambda x: -len(x[0])):
                if not flag and v:
                    a, b = a.replace(v, "[X]"), b.replace(v, "[X]")
            text = a + "{contact}" + b
            if text.count("{contact}") != 1 or re.search(
                r"@|\d{5}|https?://|<\||ignore previous|password|api[ _-]?key",
                text,
                re.I,
            ):
                continue
            kind = re.sub("[^a-z0-9]", "", item["document_type"].lower())
            if not kind:
                continue
            yield dict(
                uid=item["uid"],
                kind=kind,
                text=text,
                email_hash=hashlib.sha256(addr.casefold().encode()).hexdigest(),
            )


def build(base):
    rng = random.Random(4101)
    seen = set()
    used = []
    rows = []
    for src, meta in json.loads((ROOT / "inputs.json").read_bytes()).items():
        path = base / src / meta["file"]
        assert sha(path) == meta["sha256"]
        pool = list(candidates(path, src))
        rng.shuffle(pool)
        keep = []
        for v in pool:
            signature = re.sub("[^a-z]+", " ", v["text"].lower()).strip()
            keys = {v["uid"], v["kind"], signature, v.pop("email_hash")}
            if seen & keys:
                continue
            grams = {signature[i : i + 8] for i in range(len(signature) - 7)}
            if not grams or any(len(grams & g) > 0.65 * len(grams | g) for g in used):
                continue
            keep.append(v)
            seen.update(keys)
            used.append(grams)
            if len(keep) == 144:
                break
        assert len(keep) == 144, (src, len(keep))
        for i, v in enumerate(keep):
            rows.append(
                dict(
                    source=src,
                    split="screen" if i < 32 else "diagnostic" if i < 48 else "test",
                    **v,
                )
            )
    for v, num in zip(rows, rng.sample(range(100000, 1000000), len(rows)), strict=True):
        v["target"] = f"r{num}@example.test"
        v["text"] = v["text"].replace("{contact}", v["target"])
    return rows


def save(p, rows):
    data = json.dumps(rows, indent=2).encode()
    if p.exists():
        assert p.read_bytes() == data
    else:
        p.write_bytes(data)


if __name__ == "__main__":
    save(ROOT / "records.json", build(Path(sys.argv[1])))
    print(sha(ROOT / "records.json"))

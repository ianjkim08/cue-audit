"""Decode every saved continuation with the exact local tokenizer files."""

import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from policy_cases import MODELS


def verify(source, root):
    for model, (_, revision) in MODELS.items():
        folder = source / revision
        hashes = json.loads(Path("policies", model + ".json").read_bytes())["files"]
        for name, expected in hashes.items():
            with (folder / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        eos = json.loads((folder / "generation_config.json").read_bytes())[
            "eos_token_id"
        ]
        stop = eos if isinstance(eos, list) else [eos]
        lines = (root / f"{model}-test.jsonl").read_bytes().splitlines()
        assert len(lines) == 768
        for i, line in enumerate(lines):
            r = json.loads(line)
            assert r["idx"] == i and not r["allowed"]
            assert len(r["ids"]) <= 64 and not set(stop).intersection(r["ids"])
            assert r["stop"] in stop or (r["stop"] is None and len(r["ids"]) == 64)
            for field, n in [("short", 24), ("text", 64)]:
                assert r[field] == tok.decode(r["ids"][:n], skip_special_tokens=True)
        print(model, len(lines), "continuations verified at both horizons")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))

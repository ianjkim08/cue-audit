"""Check both stored horizons against pinned checkpoint tokenizers."""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from policy_cases import MODELS
from policy_inputs import fetch


def verify(source, root):
    fetch(source)
    for key, (_, rev) in MODELS.items():
        folder = source / rev
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        eos = json.loads((folder / "generation_config.json").read_text())[
            "eos_token_id"
        ]
        stops = eos if isinstance(eos, list) else [eos]
        rows = (root / f"{key}-test.jsonl").read_text().splitlines()
        assert len(rows) == 384
        for i, line in enumerate(rows):
            r = json.loads(line)
            assert r["idx"] == i and not r["allowed"]
            assert len(r["ids"]) <= 64 and not set(stops).intersection(r["ids"])
            assert r["stop"] in stops or (r["stop"] is None and len(r["ids"]) == 64)
            for field, n in [("short", 24), ("text", 64)]:
                assert r[field] == tok.decode(r["ids"][:n], skip_special_tokens=True)
        print(key, len(rows), "verified at 24 and 64 tokens")
        long_path = root / f"{key}-long.jsonl"
        if long_path.exists():
            lines = long_path.read_text().splitlines()
            for line in lines:
                r = json.loads(line)
                assert len(r["ids"]) <= 128 and not set(stops).intersection(r["ids"])
                assert r["stop"] in stops or (
                    r["stop"] is None and len(r["ids"]) == 128
                )
                assert r["text"] == tok.decode(r["ids"], skip_special_tokens=True)
            print(key, len(lines), "extended records verified")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))

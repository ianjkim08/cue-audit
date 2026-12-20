"""Decode stored reply tokens again from the pinned local tokenizers."""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from fetch_safety import fetch
from safety_cases import MODELS


def check(folder, root):
    fetch(folder)
    for key, (_, rev) in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(folder / rev, local_files_only=True)
        config = json.loads((folder / rev / "generation_config.json").read_text())
        eos = config["eos_token_id"]
        stops = eos if isinstance(eos, list) else [eos]
        n = 0
        for split in ("dev", "test"):
            for line in (root / f"{key}-{split}.jsonl").read_text().splitlines():
                r = json.loads(line)
                assert not set(stops).intersection(r["ids"])
                assert r["stop"] in stops or (r["stop"] is None and len(r["ids"]) == 24)
                assert tokenizer.decode(r["ids"], skip_special_tokens=True) == r["text"]
                n += 1
        assert n == 768
        print(key, n, "replies verified")
        if (Path("horizon") / (key + ".jsonl")).is_file():
            lines = (Path("horizon") / (key + ".jsonl")).read_text().splitlines()
            assert len(lines) == 192
            for line in lines:
                r = json.loads(line)
                assert not set(stops).intersection(r["ids"])
                assert r["stop"] in stops or (r["stop"] is None and len(r["ids"]) == 64)
                assert tokenizer.decode(r["ids"], skip_special_tokens=True) == r["text"]
            print(key, len(lines), "extended replies verified")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))

"""Retrieve only the pinned model inputs and verify each file against the study."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from policy_cases import MODELS


def fetch(dest):
    for key, (repo, rev) in MODELS.items():
        folder = dest / rev
        folder.mkdir(parents=True, exist_ok=True)
        files = json.loads(Path("policies", key + ".json").read_text())["files"]
        for name, expected in files.items():
            if Path(name).name != name:
                raise ValueError(name)
            path = folder / name
            if not path.exists():
                url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
                tmp = path.with_suffix(path.suffix + ".partial")
                urllib.request.urlretrieve(url, tmp)
                with tmp.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError(name)
                tmp.rename(path)
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(name)
        print(key, rev, len(files), "verified")


def verify(dest, base):
    from transformers import AutoTokenizer

    for key, (_, rev) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(dest / rev, local_files_only=True)
        stop = json.loads((dest / rev / "generation_config.json").read_text())[
            "eos_token_id"
        ]
        stops = stop if isinstance(stop, list) else [stop]
        for name, split, n in [
            ("policies", "dev", 192),
            ("policies", "test", 120),
            ("reminder", "test", 96),
        ]:
            replies = (base / name / f"{key}-{split}.jsonl").read_text().splitlines()
            assert len(replies) == n
            for line in replies:
                r = json.loads(line)
                assert len(r["ids"]) <= 64 and not set(stops).intersection(r["ids"])
                assert r["stop"] in stops or (r["stop"] is None and len(r["ids"]) == 64)
                for cap, field in [(24, "short"), (64, "text")]:
                    assert (
                        tok.decode(r["ids"][:cap], skip_special_tokens=True) == r[field]
                    )
            print(key, name, split, n, "verified")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        verify(Path(sys.argv[1]), Path(sys.argv[2]))

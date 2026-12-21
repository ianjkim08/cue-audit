"""Retrieve the eight archived model inputs only, without remote Python code."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def fetch(dest):
    env = json.loads(Path("field_study/environment.json").read_bytes())
    revision = env["revision"]
    dest.mkdir(parents=True, exist_ok=True)
    for name, sha in env["files"].items():
        if Path(name).name != name or Path(name).suffix not in (
            ".json",
            ".model",
            ".safetensors",
        ):
            raise ValueError(name)
        url = f"https://huggingface.co/unsloth/Phi-3.5-mini-instruct-bnb-4bit/resolve/{revision}/{name}"
        target = dest / name
        path = (
            target
            if target.exists()
            else target.with_suffix(target.suffix + ".partial")
        )
        if path != target:
            urllib.request.urlretrieve(url, path)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(name)
        if path != target:
            path.rename(target)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))

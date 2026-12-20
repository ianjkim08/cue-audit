"""Retrieve only the pinned model inputs and verify each file against the study."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from safety_cases import MODELS


def fetch(dest):
    for key, (repo, rev) in MODELS.items():
        folder = dest / rev
        folder.mkdir(parents=True, exist_ok=True)
        files = json.loads(Path("safety", key + ".json").read_text())["files"]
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


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))

"""Screen source text against a locally supplied reference archive."""

import hashlib
import io
import json
import re
import sys
import tokenize
import zipfile
from collections import Counter
from pathlib import Path

SUFFIXES = {".py", ".md", ".ipynb", ".tmpl", ".cff", ".yml", ".yaml", ".toml"}


def streams(name, data):
    raw = data.decode("utf-8-sig")
    if name.endswith(".ipynb"):
        cells = json.loads(raw)["cells"]
        for c in cells:
            yield from streams(
                "cell.py" if c["cell_type"] == "code" else "cell.md",
                "".join(c["source"]).encode(),
            )
        return
    yield "words", 12, re.findall(r"\w+", raw.casefold())
    if name.endswith(".py"):
        tokens = tokenize.generate_tokens(io.StringIO(raw).readline)
        yield (
            "python",
            30,
            [
                t.string
                for t in tokens
                if t.string.strip() and t.type != tokenize.COMMENT
            ],
        )


def windows(name, data):
    for kind, n, seq in streams(name, data):
        for i in range(len(seq) - n + 1):
            yield kind, tuple(seq[i : i + n])


def run(path):
    index = {}
    counts = [Counter(), Counter()]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            ext = Path(name).suffix
            if ext in SUFFIXES:
                counts[0][ext] += 1
                for key in windows(name, z.read(name)):
                    index[key] = name
    hits = Counter()
    for p in sorted(Path(".").rglob("*")):
        if (
            p.suffix in SUFFIXES
            and p.is_file()
            and not any(part.startswith(".") and part != ".github" for part in p.parts)
        ):
            counts[1][p.suffix] += 1
            for key in windows(p.name, p.read_bytes()):
                if key in index:
                    pair = (p.as_posix(), index[key], key[0])
                    if not hits[pair]:
                        print(pair, " ".join(key[1])[:175])
                    hits[pair] += 1
    print(hashlib.sha256(path.read_bytes()).hexdigest(), counts, hits)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

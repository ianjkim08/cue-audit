"""Prepare the public Stanford training file for the local-only pilot."""

import json
import sys
from pathlib import Path

from .runner import atomic, digest

REVISION = "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b"
SHA = "ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620"


def prepare(source, dest):
    import pyarrow.parquet as pq

    if digest(source.read_bytes()) != SHA:
        raise ValueError("SNLI revision mismatch")
    table = pq.read_table(source)
    info = json.loads(table.schema.metadata[b"huggingface"])
    classes = info["info"]["features"]["label"]["names"]
    assert classes == ["entailment", "neutral", "contradiction"]
    rows = (
        dict(sentence1=p, sentence2=h, gold_label=classes[i])
        for p, h, i in zip(
            *(table[k].to_pylist() for k in ("premise", "hypothesis", "label"))
        )
        if i in (0, 2)
    )
    atomic(dest, b"".join((json.dumps(row) + "\n").encode() for row in rows))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))

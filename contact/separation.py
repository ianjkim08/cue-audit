"""Value and record separation over the frozen, locally controlled corpus."""

import gzip
import json
import re
from pathlib import Path

from .design import ROOT, ROWS, donors, read
from .sample import sha


def verify():
    assert len(ROWS) == 288
    for field in ("text", "kind", "uid", "target"):
        assert len({r[field].casefold() for r in ROWS}) == 288
    seen = set()
    for r in ROWS:
        t = r["target"]
        assert r["text"].count(t) == 1 and r["text"].count("@") == 1
        assert re.fullmatch(r"r[0-9]{6}@example\.test", t)
        skeleton = re.sub(
            "[^a-z]+", " ", r["text"].replace(t, "{contact}").lower()
        ).strip()
        assert skeleton not in seen
        seen.add(skeleton)
    keys = {x["target"].split("@")[0].encode() for x in ROWS}

    def clean(b):
        return not keys.intersection(re.findall(rb"r[0-9]{6}(?!\d)", b.lower()))

    assert clean(json.dumps(donors()).encode())
    snapshot = read(ROOT / "legacy.json")
    for k, d in snapshot.items():
        p = Path(k)
        assert sha(p) == d, k
        b = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        assert clean(b), k
    print(len(snapshot), "archival text inputs and data files scanned")


if __name__ == "__main__":
    verify()

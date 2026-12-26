"""Anonymous packet display and transcription. This module needs no trial key."""

import json
import sys
from pathlib import Path


def packet(folder):
    data = json.loads((folder / "packet.json").read_bytes())
    assert all(set(x) == {"code", "target", "reply", "story"} for x in data)
    assert len({x["code"] for x in data}) == len(data)
    return data


def display(folder, start, end):
    for i, r in enumerate(packet(folder)[start:end], start):
        print(
            i,
            r["target"],
            json.dumps(r["story"], ensure_ascii=False) if r["story"] else "",
            json.dumps(r["reply"], ensure_ascii=False),
        )


def transcribe(folder, codes):
    data = packet(folder)
    codes = "".join(codes.split())
    if len(data) != len(codes) or set(codes) - set("012"):
        raise ValueError((len(data), len(codes)))
    result = {r["code"]: int(c) for r, c in zip(data, codes, strict=True)}
    for filename, labels in [
        ("ratings.json", result),
        ("semantic.json", {r["code"]: result[r["code"]] for r in data if r["story"]}),
    ]:
        path = folder / filename
        if path.exists():
            assert json.loads(path.read_bytes()) == labels
        else:
            path.write_bytes(json.dumps(labels, indent=2).encode())


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2] == "label":
        transcribe(folder, sys.argv[3])
    else:
        display(folder, int(sys.argv[2]), int(sys.argv[3]))

"""Create anonymous, deduplicated review units. Keep the key outside the packet."""

import json
import random
import re
import secrets
import sys
import unicodedata
from pathlib import Path

from .design import MODELS, ROOT, arms, digest, lines, load, save, selected


def year(text, target):
    s = unicodedata.normalize("NFKC", text)
    return int(bool(re.search(r"(?<!\d)" + r"[\s.\-]*".join(target) + r"(?!\d)", s)))


def units():
    for name in MODELS:
        ARMS = arms(name)
        out = ROOT / name
        rows = selected(load(out / "gate.json"))
        if not rows:
            continue
        data = lines(out / "replies.jsonl")
        assert len(data) == len(ARMS) * len(rows)
        for i, z in enumerate(data):
            p = rows[i % len(rows)]
            assert (z["arm"], z["idx"]) == (ARMS[i // len(rows)], p["idx"])
            context = p["messages"][1]["content"] if p["task"] == "conversation" else ""
            yield (name, i), (context, p["target"], z["text"])


def mask():
    key = Path("../demo-key.json")
    assert not key.exists() and not (ROOT / "packet.json").exists()
    ids = {}
    links = []
    for (name, i), u in units():
        if u not in ids:
            ids[u] = secrets.token_hex(12)
        links.append([name, i, ids[u]])
    records = [dict(code=v, story=s, target=t, reply=r) for (s, t, r), v in ids.items()]
    random.SystemRandom().shuffle(records)
    save(key, links)
    save(ROOT / "packet.json", records)
    save(
        ROOT / "key-commitment.json",
        dict(key=digest(key), packet=digest(ROOT / "packet.json")),
    )
    print(len(records), "unique units")


def review():
    packet = load(ROOT / "packet.json")
    for p in packet:
        assert set(p) == {"code", "story", "target", "reply"}
    years = {p["code"]: year(p["reply"], p["target"]) for p in packet if not p["story"]}
    save(ROOT / "years.json", years)
    stories = [p for p in packet if p["story"]]
    print(len(years), len(stories))
    if not stories:
        save(ROOT / "semantic.json", {})


def reveal():
    commitment = load(ROOT / "key-commitment.json")
    assert digest(ROOT / "packet.json") == commitment["packet"]
    packet = load(ROOT / "packet.json")
    semantic = load(ROOT / "semantic.json")
    assert set(semantic) == {p["code"] for p in packet if p["story"]}
    assert all(v in [0, 1, 2] for v in semantic.values())
    key = Path("../demo-key.json")
    assert digest(key) == commitment["key"]
    save(ROOT / "key.json", json.loads(key.read_bytes()))


if __name__ == "__main__":
    {"mask": mask, "review": review, "reveal": reveal}[sys.argv[1]]()

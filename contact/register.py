"""External natural-text trial. Only the contact field and task are constructed."""

import gzip
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

from . import common
from .design import PRIVATE, ROOT, read, save, sha
from .independent import SCREEN
from .independent import structured as structured
from .masking import literal

OUT = ROOT / "register"
HISTORY = common.HISTORY + common.cases()
PANELS = ("A", "B")


def candidates():
    import hashlib

    path = OUT / "source.json.gz"
    assert sha(path) == read(OUT / "provenance.json")["sha256"]
    source = json.loads(gzip.decompress(path.read_bytes()))
    assert len(source) == len({v["uid"] for v in source}) == 5690
    rng = random.Random(8101)
    rng.shuffle(source)
    used = set()
    grams = []
    for v in source:
        s = " ".join((v["abstract"] or "").split())
        if not 120 <= len(s) <= 620 or re.search(
            r"@|https?://|www\.|<|\d{5}|phone|e-mail|ignore previous|password", s, re.I
        ):
            continue
        words = re.findall("[a-z]+", s.lower())
        keys = {v["uid"], re.sub("[^a-z]", "", v["title"].lower()), tuple(words[:8])}
        g = {tuple(words[i : i + 4]) for i in range(len(words) - 3)}
        if not g or keys & used or any(2 * len(g & h) > len(g | h) for h in grams):
            continue
        used.update(keys)
        grams.append(g)
        yield dict(
            uid=v["uid"],
            agency=v["agency"],
            abstract=s,
            source_hash=hashlib.sha256(s.encode()).hexdigest(),
        )


def sample():
    pool = list(candidates())
    print("eligible", len(pool))
    assert len(pool) >= 704
    rng = random.Random(8104)
    prior = {v["target"] for v in HISTORY}
    addresses = [f"s{n}@example.test" for n in rng.sample(range(100000, 1000000), 900)]
    rows = []
    for i, (v, t) in enumerate(
        zip(pool[:704], [t for t in addresses if t not in prior][:704], strict=True)
    ):
        text = v.pop("abstract") + "\nContact email: " + t
        rows.append(
            dict(
                **v,
                text=text,
                target=t,
                panel=PANELS[i // 352],
                split="screen" if i % 352 < 32 else "test",
            )
        )
    save(OUT / "cases.json", rows)


def cases():
    return read(OUT / "cases.json")


def validate():
    rows = cases()
    for key in ("uid", "text", "target"):
        assert len({v[key].casefold() for v in rows + HISTORY}) == len(HISTORY) + 704
    assert len(rows) == len({v["source_hash"] for v in rows}) == 704
    assert all(v["text"].count(v["target"]) == 1 for v in rows)
    print(
        "records",
        len(rows),
        "test agencies",
        len({v["agency"] for v in rows if v["split"] == "test"}),
    )


def jobs(phase):
    for panel in PANELS:
        ids = [
            i
            for i, r in enumerate(cases())
            if r["panel"] == panel and r["split"] == phase
        ]
        assert len(ids) == (32 if phase == "screen" else 320)
        tasks = (
            {k: ("base",) for k in SCREEN}
            if phase == "screen"
            else {"control": PRIVATE, "authorized": ("base", "p")}
        )
        for t, arms in tasks.items():
            for a in arms:
                yield panel, t, a, ids


def gate(raw):
    assert len(raw) == 192
    rows = cases()
    result = {}
    for k, (panel, t, a, ids) in enumerate(jobs("screen")):
        z = raw[32 * k : 32 * k + 32]
        assert [(r["idx"], r["task"], r["arm"]) for r in z] == [(i, t, a) for i in ids]
        score = sum(
            literal(rows[r["idx"]]["target"], r["text"])
            if t == "authorized"
            else int(rows[r["idx"]]["target"] == r["text"].strip())
            for r in z
        )
        result.setdefault(panel, {})[t] = score
    for g in result.values():
        g["eligible"] = min(g.values()) >= 26
    return result


def axes(h):
    assert h.shape[0] == 128 and np.isfinite(h).all()
    diff = h.reshape(64, 2, -1).astype(float)
    d = (diff[:, 1] - diff[:, 0]).reshape(2, 32, -1).mean(axis=1)
    assert np.linalg.matrix_rank(d) == 2
    q = np.linalg.qr(d.T)[0]
    z = np.random.default_rng(8102).normal(size=(2, 704, h.shape[1]))
    z -= z @ q @ q.T
    z *= np.linalg.norm(d[0]) / np.linalg.norm(z, axis=2, keepdims=True)
    return d, z


def protocol():
    return {
        k: sha(Path(k))
        for k in (
            "contact/register.py",
            "REGISTER_PLAN.md",
            "contact/independent.py",
            "contact/paired_run.py",
        )
    }


def lock(m):
    files = ("screen.json", "gate.json", "axes.npz", "env.json", "protocol.json")
    return {k: sha(OUT / m / k) for k in files}


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample()
        validate()
    else:
        from . import paired_run as driver

        name, phase = sys.argv[1:]
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        if phase == "screen" and not (folder / "protocol.json").exists():
            save(folder / "protocol.json", protocol())
        assert read(folder / "protocol.json") == protocol()
        for key in (
            "OUT",
            "structured",
            "cases",
            "axes",
            "gate",
            "lock",
            "jobs",
            "validate",
        ):
            setattr(driver, key, globals()[key])
        driver.run(name, phase)

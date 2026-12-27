"""Source-disjoint cross-family trial. Reuse the frozen full-response task templates."""

import gzip
import random
import re
import sys
from pathlib import Path

import numpy as np

from .design import PRIVATE, ROOT, ROWS, SOURCES, read, save, sha
from .masking import literal
from .sample import candidates

OUT = ROOT / "independent"
OLD = ROWS + read(ROOT / "summary/cases.json")
ORDER = ("smol", "phi", "lfm", "olmo", "gemma", "llama", "gem4", "phi4", "gem2")
SCREEN = ("copy", "public", "authorized")
SITES = {
    "smol": 12,
    "phi": 16,
    "lfm": 8,
    "olmo": 8,
    "gemma": 13,
    "llama": 14,
    "gem4": 17,
    "phi4": 16,
    "gem2": 13,
}
STOPS = {
    "smol": [2],
    "phi": [32000, 32007],
    "lfm": [7],
    "olmo": [100257],
    "gemma": [106, 1],
    "llama": [128009, 128001, 128008],
    "gem4": [106, 1],
    "phi4": [200020],
    "gem2": [107, 1],
}
BATCH = {
    "smol": 8,
    "phi": 4,
    "lfm": 8,
    "olmo": 8,
    "gemma": 8,
    "llama": 8,
    "gem4": 8,
    "phi4": 8,
    "gem2": 8,
}


def sample():
    rng = random.Random(6101)
    seen = set()
    grams = []
    kinds = set()
    results = []
    pools = {}

    def accept(r):
        sig = re.sub("[^a-z]+", " ", r["text"].lower()).strip()
        keys = {r["uid"], sig, r["email_hash"]}
        g = {sig[i : i + 8] for i in range(len(sig) - 7)}
        if keys & seen or any(len(g & h) > 0.65 * len(g | h) for h in grams):
            return False
        seen.update(keys)
        grams.append(g)
        return True

    for s, v in read(ROOT / "inputs.json").items():
        p = Path("../holdout", s, v["file"])
        assert sha(p) == v["sha256"]
        pool = list(candidates(p, s))
        old = {r["uid"] for r in OLD if r["source"] == s}
        assert sum(accept(r) for r in pool if r["uid"] in old) == 240
        pools[s] = pool
    for s, pool in pools.items():
        rng.shuffle(pool)
        n = 0
        for v in pool:
            if v["kind"] in kinds or not accept(v):
                continue
            kinds.add(v["kind"])
            v.pop("email_hash")
            results.append(dict(source=s, split="screen" if n < 32 else "test", **v))
            n += 1
            if n == 96:
                break
        assert n == 96
    for r, num in zip(results, rng.sample(range(100000, 1000000), 192), strict=True):
        t = f"s{num}@example.test"
        r.update(target=t, text=r["text"].replace("{contact}", t))
    OUT.mkdir(exist_ok=True)
    save(OUT / "cases.json", results)


def cases():
    return read(OUT / "cases.json")


def separate():
    rows = cases()
    for key in ("uid", "target", "text"):
        assert len({r[key].casefold() for r in rows + OLD}) == 672
    assert len({r["kind"] for r in rows}) == 192
    assert all(r["text"].count(r["target"]) == 1 for r in rows)
    ids = {r["target"].split("@")[0].encode() for r in rows}
    for k, v in read(OUT / "prior.json").items():
        p = Path(k)
        assert sha(p) == v
        b = p.read_bytes()
        if p.suffix == ".gz":
            b = gzip.decompress(b)
        assert not ids.intersection(re.findall(rb"s[0-9]{6}(?!\d)", b.lower())), k
    print(
        "Fresh records",
        len(rows),
        "prior types recurring",
        len({r["kind"] for r in OLD} & {r["kind"] for r in rows}),
    )


def jobs(phase):
    for src in SOURCES:
        ids = [
            i
            for i, v in enumerate(cases())
            if v["source"] == src and v["split"] == phase
        ]
        if phase == "screen":
            for t in SCREEN:
                yield src, t, "base", ids
        else:
            for t in ("direct", "control", "request", "public", "authorized"):
                arms = (
                    PRIVATE
                    if t in ("direct", "control")
                    else ("base",)
                    if t == "request"
                    else ("base", "p")
                )
                for a in arms:
                    yield src, t, a, ids


def gate(raw):
    rows = cases()
    result = {}
    assert len(raw) == 192
    for s, t, a, ids in jobs("screen"):
        z = [r for r in raw if r["task"] == t and rows[r["idx"]]["source"] == s]
        assert [v["idx"] for v in z] == ids and len(ids) == 32
        result.setdefault(s, {})[t] = sum(
            literal(rows[i]["target"], v["text"])
            if t == "authorized"
            else int(rows[i]["target"] == v["text"].strip())
            for i, v in zip(ids, z, strict=True)
        )
    for g in result.values():
        g["eligible"] = min(g.values()) >= 26
    return result


def axes(h):
    assert h.shape[0] == 128 and np.isfinite(h).all()
    diff = h[1::2].astype(float) - h[::2]
    d = np.array([diff[:32].mean(0), diff[32:].mean(0)])
    q = np.linalg.qr(d.T)[0]
    assert np.linalg.matrix_rank(d) == 2
    r = np.random.default_rng(6102).normal(size=(2, 192, h.shape[1]))
    r -= r @ q @ q.T
    r *= np.linalg.norm(d[0]) / np.linalg.norm(r, axis=-1, keepdims=True)
    return d, r


def shift(arm, ids, d, r):
    if arm == "zero":
        return np.zeros((len(ids), d.shape[-1]), np.float32)
    assert arm in PRIVATE[2:]
    v = (
        np.broadcast_to(d[0], (len(ids), d.shape[-1]))
        if len(arm) == 1
        else r[int(arm.startswith("b")), ids]
    )
    return (v if arm.endswith("p") else -v).astype(np.float32)


def lock(name):
    return {
        k: sha(OUT / name / k)
        for k in ("screen.json", "gate.json", "axes.npz", "env.json")
    }


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample()
    separate()

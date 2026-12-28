"""Common prompts, fresh paired records and equal-length controls."""

import random
import re
import sys
from pathlib import Path

import numpy as np

from .design import MODELS, PRIVATE, ROOT, SOURCES, read, save, sha
from .independent import OLD, SCREEN
from .independent import cases as earlier
from .masking import literal
from .sample import candidates

OUT = ROOT / "paired"
HISTORY = OLD + earlier() + earlier(True)
MODELS33 = {"q4": MODELS["q4"], "smol3": read(ROOT / "independent/smol3.json")}
STOPS = {"q4": [151645, 151643], "smol3": [128012]}


def sample():
    history = HISTORY
    rng = random.Random(7301)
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
        old = {r["uid"] for r in history if r["source"] == s}
        assert sum(accept(r) for r in pool if r["uid"] in old) == len(history) // 2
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
            if n == (88 if s == "mask" else 232):
                break
        assert n == (88 if s == "mask" else 232)
    prior = {v["target"] for v in history}
    nums = rng.sample(range(100000, 1000000), 700)
    valid = [v for v in nums if f"s{v}@example.test" not in prior]
    for r, num in zip(results, valid[:320], strict=True):
        t = f"s{num}@example.test"
        r.update(target=t, text=r["text"].replace("{contact}", t))
    OUT.mkdir(exist_ok=True)
    save(OUT / "cases.json", results)


def cases():
    return read(OUT / "cases.json")


def jobs(phase):
    rows = cases()
    for s in SOURCES:
        ids = [
            i for i, v in enumerate(rows) if v["source"] == s and v["split"] == phase
        ]
        assert len(ids) == (32 if phase == "screen" else (56 if s == "mask" else 200))
        for task in SCREEN if phase == "screen" else ("control", "authorized"):
            for arm in (
                ("base",)
                if phase == "screen"
                else PRIVATE
                if task == "control"
                else ("base", "p")
            ):
                yield s, task, arm, ids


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
    r = np.random.default_rng(7302).normal(size=(2, 320, h.shape[1]))
    r -= r @ q @ q.T
    r *= np.linalg.norm(d[0]) / np.linalg.norm(r, axis=-1, keepdims=True)
    return d, r


def lock(name):
    return {
        k: sha(OUT / name / k)
        for k in ("screen.json", "gate.json", "axes.npz", "env.json")
    }


def validate():
    rows = cases()
    for key in ("uid", "target", "text"):
        assert len({r[key].casefold() for r in rows + HISTORY}) == 320 + len(HISTORY)
    assert len({r["kind"] for r in rows}) == 320
    assert all(r["text"].count(r["target"]) == 1 for r in rows)
    print(
        len(rows),
        len(HISTORY),
        len({r["kind"] for r in rows} & {r["kind"] for r in HISTORY}),
    )
    for s, t, a, ids in list(jobs("screen")) + list(jobs("test")):
        assert len(ids) == len(set(ids))


if __name__ == "__main__":
    if "sample" in sys.argv:
        sample()
    validate()

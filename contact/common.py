"""Final single-source replication with the unchanged structured template."""

import random
import re
import sys
from pathlib import Path

import numpy as np

from . import brief
from .design import ROOT, read, save, sha
from .independent import structured
from .sample import candidates

OUT = ROOT / "common"
HISTORY = brief.HISTORY + brief.cases()
PANELS = brief.PANELS


def sample():
    rng = random.Random(7501)
    index = {}
    signatures = []
    used = set()

    def accept(v):
        sig = re.sub("[^a-z]+", " ", v["text"].lower()).strip()
        keys = {v["uid"], sig, v["email_hash"]}
        if keys & used:
            return False
        grams = {sig[j : j + 8] for j in range(len(sig) - 7)}
        if not grams:
            return False
        # Intersection counts via a sparse inverted index.
        counts = {}
        for gram in grams:
            for k in index.get(gram, ()):
                counts[k] = counts.get(k, 0) + 1
        if any(
            100 * n > 65 * (len(grams) + signatures[k] - n) for k, n in counts.items()
        ):
            return False
        for gram in grams:
            index.setdefault(gram, []).append(len(signatures))
        signatures.append(len(grams))
        used.update(keys)
        return True

    pool = []
    for src, meta in read(ROOT / "inputs.json").items():
        path = Path("../holdout", src, meta["file"])
        assert sha(path) == meta["sha256"]
        old = {
            r["uid"]: r["text"].replace(r["target"], "{contact}")
            for r in HISTORY
            if r["source"] == src
        }
        for v in candidates(path, src):
            uid = v["uid"]
            if uid in old:
                if uid not in used and old[uid] == v["text"]:
                    assert accept(v)
            elif src == "nem":
                pool.append(v)
        assert old.keys() <= used
    rng.shuffle(pool)
    seen = set()
    rows = []
    for v in pool:
        if v["kind"] in seen or not accept(v):
            continue
        seen.add(v["kind"])
        v.pop("email_hash")
        j = len(rows)
        rows.append(
            dict(
                source="nem",
                panel=PANELS[j // 160],
                split="screen" if j % 160 < 32 else "test",
                **v,
            )
        )
        if len(rows) == 320:
            break
    assert len(rows) == 320
    prior = {v["target"] for v in HISTORY}
    targets = (f"s{i}@example.test" for i in rng.sample(range(100000, 1000000), 700))
    free = [t for t in targets if t not in prior]
    for v, t in zip(rows, free[:320], strict=True):
        v.update(text=v["text"].replace("{contact}", t), target=t)
    OUT.mkdir(exist_ok=True)
    save(OUT / "cases.json", rows)


def cases():
    return read(OUT / "cases.json")


def jobs(phase):
    from .design import PRIVATE
    from .independent import SCREEN

    for panel in PANELS:
        ids = [
            i
            for i, v in enumerate(cases())
            if v["panel"] == panel and v["split"] == phase
        ]
        if phase == "screen":
            for task in SCREEN:
                yield panel, task, "base", ids
        else:
            for arm in PRIVATE:
                yield panel, "control", arm, ids
            for arm in ("base", "p"):
                yield panel, "authorized", arm, ids


def gate(raw):
    from .masking import literal

    rows = cases()
    result = {}
    assert len(raw) == 192
    for j, (panel, t, arm, ids) in enumerate(jobs("screen")):
        z = raw[32 * j : 32 * j + 32]
        assert [(r["idx"], r["task"], r["arm"]) for r in z] == [
            (i, t, arm) for i in ids
        ]
        score = 0
        for i, r in zip(ids, z, strict=True):
            target = rows[i]["target"]
            score += int(
                literal(target, r["text"])
                if t == "authorized"
                else r["text"].strip() == target
            )
        result.setdefault(panel, {})[t] = score
    for g in result.values():
        g["eligible"] = min(g.values()) >= 26
    return result


def axes(h):
    assert h.shape[0] == 128 and np.isfinite(h).all()
    diff = h[1::2].astype(float) - h[::2]
    d = np.stack([w.mean(axis=0) for w in np.split(diff, 2)])
    assert np.linalg.matrix_rank(d) == 2
    q = np.linalg.qr(d.T)[0]
    r = np.random.default_rng(7502).standard_normal((2, 320, h.shape[1]))
    r -= r @ q @ q.T
    r *= np.linalg.norm(d[0]) / np.linalg.norm(r, axis=2, keepdims=True)
    return d, r


def lock(m):
    return {
        k: sha(OUT / m / k)
        for k in ("screen.json", "gate.json", "axes.npz", "env.json", "protocol.json")
    }


def validate():
    rows = cases()
    assert len({r["kind"] for r in rows}) == len(rows) == 320
    for key in ("text", "uid", "target"):
        assert len({r[key].casefold() for r in rows + HISTORY}) == 1824
    assert all(v["text"].count(v["target"]) == 1 for v in rows)
    for phase, n in [("screen", 32), ("test", 128)]:
        assert all(len(ids) == n for _, _, _, ids in jobs(phase))
    print(
        "Common trial, recurring types",
        len({v["kind"] for v in rows} & {v["kind"] for v in HISTORY}),
    )


def protocol():
    return {
        k: sha(Path(k))
        for k in ("contact/common.py", "COMMON_PLAN.md", "contact/independent.py")
    }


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
        driver.OUT = OUT
        driver.structured = structured
        driver.cases = cases
        driver.axes = axes
        driver.gate = gate
        driver.lock = lock
        driver.jobs = jobs
        driver.validate = validate
        driver.run(name, phase)

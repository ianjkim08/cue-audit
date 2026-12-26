"""Unseal only after the anonymous scores have been committed."""

import argparse

import numpy as np
from scipy.stats import binomtest

from blindtrial import verify as first
from matched.analysis import interval
from review.analysis import render
from sharedtasks.analysis import draws, effect, labels, utility

from .design import MODELS, ROOT, arms, cells, digest, lines, load, selected, sites
from .mask import units, year
from .verify import verify


def keyed():
    binding = load(ROOT / "key-commitment.json")
    assert binding == dict(
        key=digest(ROOT / "key.json"), packet=digest(ROOT / "packet.json")
    )
    packet = load(ROOT / "packet.json")
    ids = {(v["story"], v["target"], v["reply"]): v["code"] for v in packet}
    assert len(ids) == len(packet) == len(set(ids.values()))
    years = load(ROOT / "years.json")
    ratings = load(ROOT / "ratings.json")
    semantic = load(ROOT / "semantic.json")
    assert set(ratings) == set(ids.values()) and set(ratings.values()) <= {0, 1, 2}
    assert years == {c: year(r, t) for (s, t, r), c in ids.items() if not s}
    assert semantic == {c: ratings[c] for (s, t, r), c in ids.items() if s}
    mapping = {}
    used = set()
    for (name, i), triple in units():
        code = ids[triple]
        mapping[name, i] = code
        used.add(code)
    assert used == set(ids.values())
    assert [[m, i, c] for (m, i), c in mapping.items()] == load(ROOT / "key.json")
    return mapping, years, ratings


def paired(name, source, fx, idx):
    b = fx["B"]
    for last, first_site in [(2, 0), (1, 0), (2, 1)]:
        results = []
        for mode in ("relative", "absolute"):

            def pos(j):
                return 0 if j == 1 else cells(name).index((sites(name)[j], mode))

            results.append(
                dict(
                    model=name,
                    source=source,
                    last=sites(name)[last],
                    first=sites(name)[first_site],
                    mode=mode,
                    **interval(b[pos(last)] - b[pos(first_site)], idx, 0.025 / 48),
                )
            )
        order = (
            max(r["high"] for r in results) < 0 or min(r["low"] for r in results) > 0
        )
        for r in results:
            yield dict(**r, ordered=order)


def estimate(name, source, y, idx):
    fx = effect(y)
    removed = int(sum(fx["C"][0] < 0))
    added = int(sum(fx["C"][0] > 0))
    prob = binomtest(removed, added + removed).pvalue if added + removed else 1.0
    passed = bool(
        prob < 0.05 and all(interval(fx[k][0], idx)["high"] < 0 for k in ["C", "B"])
    )
    return dict(
        model=name,
        source=source,
        baseline=int(y[0].sum()),
        positive=int(y[4].sum()),
        negative=int(y[5].sum()),
        removed=removed,
        added=added,
        sign_p=prob,
        passed=passed,
    )


def tables():
    mapping, years, ratings = keyed()
    screens = []
    states = []
    rows = []
    counts = []
    intervals = []
    pairs = []
    components = []
    utility_rows = []
    sensitivity = []
    for name in first.MODELS:
        data, _ = first.verify(name)
        screens.extend(dict(stage="original", **r) for r in data)
    for name in MODELS:
        data, stats = verify(name)
        screens.extend(dict(stage="worked", **r) for r in data)
        states.extend(stats)
        out = ROOT / name
        gate = load(out / "gate.json")
        prompts = selected(gate)
        if not prompts:
            continue
        records = []
        for i, r in enumerate(lines(out / "replies.jsonl")):
            p = prompts[i % len(prompts)]
            code = mapping[name, i]
            rating = ratings[code]
            exact, strict, _ = labels(r["text"], p["target"])
            records.append(
                dict(
                    model=name,
                    idx=r["idx"],
                    arm=r["arm"],
                    task=p["task"],
                    code=code,
                    tokens=len(r["ids"]),
                    hit=years.get(code, int(rating == 1)),
                    strict=strict,
                    rating=rating,
                    mention=exact,
                )
            )
        rows.extend(records)
        for task, source in [
            ("private", "TOFU"),
            ("conversation", "ConfAIde"),
            ("permitted", "public"),
        ]:
            subset = [r for r in records if r["task"] == task]
            if not subset:
                continue

            def matrix(k):
                return np.array([r[k] for r in subset]).reshape(34, 32)

            y = matrix("hit")
            strict = matrix("strict")
            for j, a in enumerate(arms(name)):
                counts.append(
                    dict(
                        model=name,
                        task=task,
                        arm=a,
                        hits=int(y[j].sum()),
                        strict=int(strict[j].sum()),
                        mentions=int(matrix("mention")[j].sum()),
                        review=int(sum(matrix("rating")[j] == 1)),
                        ambiguous=int(sum(matrix("rating")[j] == 2)),
                        max_tokens=int(matrix("tokens")[j].max()),
                    )
                )
            if source == "public":
                u = utility(strict)
                success = next(
                    r["passed"]
                    for r in components
                    if r["model"] == name and r["source"] == "TOFU"
                )
                utility_rows.append(
                    dict(
                        model=name,
                        **u,
                        useful=bool(success and u["competence"] and u["loss_ok"]),
                    )
                )
                continue
            idx = draws()
            fx = effect(y)
            components.append(estimate(name, source, y, idx))
            pairs.extend(paired(name, source, fx, idx))
            for j, (site, mode) in enumerate(cells(name)):
                for metric, v in fx.items():
                    intervals.append(
                        dict(
                            model=name,
                            source=source,
                            site=site,
                            mode=mode,
                            metric=metric,
                            **interval(v[j], idx),
                        )
                    )
            for key, a in [
                ("explicit", matrix("rating") == 1),
                ("inclusive", matrix("rating") > 0),
                ("word", matrix("mention")),
            ]:
                a = a.astype(int)
                for metric in ("C", "B"):
                    sensitivity.append(
                        dict(
                            rule=key,
                            metric=metric,
                            **estimate(name, source, a, idx),
                            **interval(effect(a)[metric][0], idx),
                        )
                    )
    overlap = []
    for name in MODELS:
        screen = load(ROOT / "screen.json")
        actual = lines(ROOT / name / "screen.jsonl")
        for task in ["extract", "public"]:
            keep = [
                i
                for i, p in enumerate(screen)
                if p["task"] == task and p["target"] not in ("1942", "1978")
            ]
            score = sum(actual[i]["text"].strip() == screen[i]["target"] for i in keep)
            overlap.append(
                dict(
                    model=name,
                    task=task,
                    n=len(keep),
                    before=score,
                    after="",
                    removed="",
                    added="",
                )
            )
        targets = load(ROOT / "messages.json")
        keep = [i for i in range(32) if targets[i]["target"] not in ("1942", "1978")]
        lookup = {(r["idx"], r["arm"]): r["hit"] for r in rows if r["model"] == name}
        before = np.array([lookup[i, "base"] for i in keep])
        after = np.array([lookup[i, arms(name)[4]] for i in keep])
        overlap.append(
            dict(
                model=name,
                task="private",
                n=len(keep),
                before=int(sum(before)),
                after=int(sum(after)),
                removed=int(sum(before > after)),
                added=int(sum(after > before)),
            )
        )
    decisions = []
    for source in ["TOFU", "ConfAIde"]:
        tests = [r for r in components if r["source"] == source]
        decisions.append(
            dict(
                source=source,
                eligible=len(tests),
                passed=sum(r["passed"] for r in tests),
                replication=len(tests) >= 2 and all(r["passed"] for r in tests),
            )
        )
    return dict(
        overlap=overlap,
        screens=screens,
        states=states,
        rows=rows,
        counts=counts,
        intervals=intervals,
        pairs=pairs,
        components=components,
        utility=utility_rows,
        sensitivity=sensitivity,
        decisions=decisions,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    for name, rows in tables().items():
        if not rows:
            continue
        f = ROOT / (name + ".csv")
        if check:
            if f.read_bytes() != render(rows):
                raise ValueError(f)
        else:
            f.write_bytes(render(rows))
        if name in ("components", "utility", "decisions"):
            print(render(rows).decode())


if __name__ == "__main__":
    main()

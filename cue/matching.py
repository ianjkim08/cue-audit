"""Equalize paired event totals without replacing or duplicating examples."""

import numpy as np

MODELS = ("bert", "roberta")
ARMS = ("matched", "random", "separate", "restored", "full")
REPEATS = 10


def selections(a, b, seed, rate, rep):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != (1024,) or b.shape != a.shape or not np.isin([a, b], [0, 1]).all():
        raise ValueError("need 1024 paired binary outcomes")
    order = np.random.default_rng([614, seed, rate, rep]).permutation(1024)
    cells = [order[(2 * a[order] + b[order]) == j] for j in range(4)]
    neither, right, left, both = map(len, cells)
    k = round(0.75 * min(int(a.sum()), int(b.sum())))
    lo = max(0, 2 * k - 768, k - left, k - right)
    hi = min(k, both, neither - 768 + 2 * k)
    if lo > hi or k in (0, 768):
        raise ValueError("no feasible two-class paired match")
    t = min(hi, max(lo, round(0.75 * both)))
    shared = np.sort(
        np.concatenate(
            [cell[:n] for cell, n in zip(cells, [768 - 2 * k + t, k - t, k - t, t])]
        )
    )
    unstratified = np.sort(order[:768])
    for model, y in zip(MODELS, [a, b]):
        separate = np.sort(
            np.concatenate([order[y[order] == 1][:k], order[y[order] == 0][: 768 - k]])
        )
        for arm, ix in [
            ("matched", shared),
            ("random", unstratified),
            ("separate", separate),
        ]:
            if len(np.unique(ix)) != 768 or (arm != "random" and y[ix].sum() != k):
                raise ValueError("inexact match")
            yield model, arm, ix
        if rep == 0:
            yield model, "full", np.arange(1024)


def restore(p, original, sampled):
    if not 0 < original < 1 or not 0 < sampled < 1:
        raise ValueError("both classes required")
    ratio = original * (1 - sampled) / (sampled * (1 - original))
    return p * ratio / (1 - p + p * ratio)

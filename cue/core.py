from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.special import expit
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

from baseline.audit import encode, splits, tag, unit


@lru_cache
def reserve():
    used = {tuple(p) for s in range(10) for a in splits(s) for p in a if p[0] < p[-1]}
    free = np.array(
        [p for p in permutations(range(8)) if p[0] < p[-1] and p not in used]
    )
    assert len(free) == 2163
    np.random.default_rng(731).shuffle(free)
    return np.vstack([free[:1000], free[:1000, ::-1]])


def chain(a):
    x, y, g = encode(a)
    edges: np.ndarray = np.zeros((len(x), 8, 8), bool)
    i, j = np.triu_indices(8, 1)
    edges[:, i, j] = x > 0
    edges[:, j, i] = x < 0
    reached = np.zeros_like(a, dtype=bool)
    reached[:, 0] = True
    for _ in range(7):
        reached |= (reached[:, None, :] @ edges)[:, 0]
    assert np.array_equal(reached[:, 1], y)
    return x, y, g, (a[:, [0, -1]] > 1).all(1)


def digits(seed):
    x, t = load_digits(return_X_y=True)
    _, idx = np.unique(x, axis=0, return_index=True)
    y = t % 2
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(idx[y[idx] == k]) for k in (0, 1)]
    assert min(map(len, groups)) >= 880
    result: list = []
    for a, b in [(0, 550), (550, 700), (700, 880)]:
        i = rng.permutation(np.concatenate([v[a:b] for v in groups]))
        result.append((x[i] / 16, y[i], np.zeros(len(i), int), np.zeros(len(i), bool)))
    return result


class Recorder(MLPClassifier):
    def save_state(self, epoch):
        self.states[epoch] = [
            (w.copy(), b.copy()) for w, b in zip(self.coefs_, self.intercepts_)
        ]

    def _initialize(self, *args, **kw):
        super()._initialize(*args, **kw)
        self.states = {}
        self.save_state(0)

    def _update_no_improvement_count(self, *args, **kw):
        super()._update_no_improvement_count(*args, **kw)
        if self.n_iter_ in (10, self.max_iter):
            self.save_state(self.n_iter_)


def train(data, seed, rate, kind, epochs):
    x, y = data[:2]
    cue = (2 * y - 1) * np.where(
        np.random.default_rng(seed + 1000).random(len(y)) < rate, 1, -1
    )
    if kind == "masked":
        cue *= 0
    if kind in ("paired", "repeat"):
        # First half contains one representative of each reversal group.
        i = np.random.default_rng(seed + 456).choice(
            len(y) // 2, len(y) // 4, replace=False
        )
        i = np.r_[i, i + len(y) // 2]
        x, y, cue = x[i], y[i], cue[i]
        x, y = np.tile(x, (2, 1)), np.tile(y, 2)
        cue = np.r_[cue, -cue if kind == "paired" else cue]
    m = Recorder(
        hidden_layer_sizes=(32, 16) if kind == "small" else (64, 32),
        activation="tanh",
        learning_rate_init=0.003,
        batch_size=128,
        max_iter=epochs,
        n_iter_no_change=41,
        random_state=seed,
    )
    inp = tag(x, cue)
    m.fit(inp, y)
    np.testing.assert_allclose(
        expit(forward(m.states[epochs], inp)), m.predict_proba(inp)[:, 1], atol=1e-12
    )
    return m.states, float(np.mean(cue == 2 * y - 1)) if cue.any() else None


def forward(state, h):
    for w, b in state[:-1]:
        h = np.tanh(h @ w + b)
    w, b = state[-1]
    return (h @ w + b).ravel()


def pair(state, data, layer, mask):
    x = data[0]
    h = np.vstack([tag(x, c) for c in (-mask, mask)])
    for w, b in state[:layer]:
        h = np.tanh(h @ w + b)
    return h


def linear(c=1):
    return LogisticRegression(C=c, max_iter=500)


def labels(h):
    return np.repeat([0, 1], len(h) // 2)


def tune(h, seed):
    y = labels(h)
    folds = list(GroupKFold(2).split(h, y, np.arange(len(h)) % (len(h) // 4)))
    result = {}
    for family, models in [
        ("linear", [linear(0.01), linear()]),
        (
            "mlp",
            [
                MLPClassifier(
                    hidden_layer_sizes=(8,),
                    activation="tanh",
                    alpha=a,
                    max_iter=100,
                    random_state=seed,
                )
                for a in (0.001, 1)
            ],
        ),
    ]:
        scores = [
            np.mean([m.fit(h[i], y[i]).score(h[j], y[j]) for i, j in folds])
            for m in models
        ]
        k = int(np.argmax(scores))
        result[family] = (models[k].fit(h, y), k, scores)
    return result


def behavior(a, z, y):
    lo, hi = a >= 0, z >= 0
    aligned = (np.where(y, hi, lo) == y).mean()
    conflict = (np.where(y, lo, hi) == y).mean()
    return dict(
        n=len(y),
        flip=(lo != hi).mean(),
        aligned=aligned,
        conflict=conflict,
        balanced=(aligned + conflict) / 2,
        shift=abs(expit(z) - expit(a)).mean(),
        signed=(z - a).mean(),
        ties=int((a == 0).sum() + (z == 0).sum()),
    )


def features(h, probe, g):
    a, z = np.split(probe.decision_function(h), 2)
    return np.column_stack((np.eye(8)[g], abs(z - a)))


def predict(x, y, test):
    if np.unique(y).size == 1:
        return np.full(len(test), float(y[0]))
    return linear().fit(x, y).predict_proba(test)[:, 1]


def patch(h, down, probe, cal, y, seed):
    lo, hi = np.split(h, 2)
    a, z = forward(down, lo), forward(down, hi)
    neg, pos = np.split(cal, 2)
    ds = {
        "zero": np.zeros(h.shape[1]),
        "full": None,
        "probe": probe.coef_[0],
        "mean": (pos - neg).mean(0),
    }
    if len(down) == 1:
        ds["readout"] = down[0][0].ravel()
    rng = np.random.default_rng(seed + 2000)
    for i in range(100):
        ds[f"random{i}"] = rng.normal(size=h.shape[1])
    for name, v in ds.items():
        d = unit(v) if v is not None else None
        delta = hi - lo if d is None else np.outer((hi - lo) @ d, d)
        for direction, src, dst, start, end, sign in [
            ("up", lo, hi, a, z, 1),
            ("down", hi, lo, z, a, -1),
        ]:
            patched = src + sign * delta
            out = forward(down, patched)
            if name in ("readout", "full"):
                np.testing.assert_allclose(out, end, atol=1e-11)
            diff = out - start
            yield dict(
                method=name,
                direction=direction,
                n=len(y),
                signed=diff.mean(),
                shift=abs(expit(out) - expit(start)).mean(),
                error=abs(out - end).mean(),
                same_sign=(np.sign(diff) == np.sign(end - start)).mean(),
                accuracy_delta=((out >= 0) == y).mean() - ((start >= 0) == y).mean(),
                outside=(abs(patched) > 1 + 1e-12).any(1).mean(),
            )


def experiment(seed, kind, rate, smoke):
    real = kind.startswith("digits")
    mode = kind.removeprefix("digits_")
    epochs = 2 if smoke else 40
    if real:
        trainset, cal, test = digits(seed)
    else:
        parts = splits(seed)
        if smoke:
            parts = [
                np.vstack([a[:n], a[len(a) // 2 : len(a) // 2 + n]])
                for a, n in zip(parts, [128, 64, 96])
            ]
        trainset, cal, test = map(chain, parts)
    states, actual = train(trainset, seed, rate, mode, epochs)
    mask = int(mode != "masked")
    detail = kind == "visible" and rate == 0.9
    sets = {"digits" if real else "historical": test}
    if not real and not smoke:
        sets["reserved"] = chain(reserve())
    rows = []
    patches: list = []
    for epoch, state in states.items():
        if not detail and epoch != epochs:
            continue
        for layer in [1, 2] if detail else [2]:
            down = state[layer:]
            c = pair(state, cal, layer, mask)
            probe = linear().fit(c, labels(c))
            noise = linear().fit(
                c, np.random.default_rng(seed + 50).permutation(labels(c))
            )
            tuned = tune(c, seed) if detail else {}
            ca, cz = np.split(forward(down, c), 2)
            targets = (ca >= 0) != (cz >= 0)
            design = features(c, probe, cal[2])
            for split, data in sets.items():
                x, y, g, inside = data
                h = pair(state, data, layer, mask)
                a, z = np.split(forward(down, h), 2)
                flip = (a >= 0) != (z >= 0)
                key = dict(
                    seed=seed,
                    kind=kind,
                    rate=rate,
                    epoch=epoch,
                    layer=layer,
                    split=split,
                )
                row = dict(
                    **key,
                    **behavior(a, z, y),
                    actual=actual,
                    probe=probe.score(h, labels(h)),
                    shuffle=noise.score(h, labels(h)),
                    removed=((forward(state, tag(x, 0)) >= 0) == y).mean(),
                )
                for family, (model, k, scores) in tuned.items():
                    row.update(
                        {
                            family: model.score(h, labels(h)),
                            family + "_choice": k,
                            family + "_cv0": scores[0],
                            family + "_cv1": scores[1],
                        }
                    )
                if not real:
                    f = features(h, probe, g)
                    for name, n in [("distance", 8), ("augmented", 9)]:
                        row[name] = (
                            (predict(design[:, :n], targets, f[:, :n]) - flip) ** 2
                        ).mean()
                    row["constant_cal"] = int(np.unique(targets).size == 1)
                    for name, idx in [("direct", g == 1), ("indirect", g > 1)] + [
                        (f"d{i}", inside & (g == i)) for i in range(2, 6)
                    ]:
                        row[name + "_n"] = int(idx.sum())
                        row[name] = flip[idx].mean() if idx.any() else None
                rows.append(row)
                if detail and epoch == epochs and (split == "reserved" or smoke):
                    patches.extend(
                        {**key, **p} for p in patch(h, down, probe, c, y, seed)
                    )
    if kind == "visible" and rate == 0.9:
        for split, data in sets.items():
            y = data[1]
            rows.append(
                dict(
                    seed=seed,
                    kind="cue_only",
                    rate=rate,
                    epoch=epochs,
                    layer=2,
                    split=split,
                    **behavior(-np.ones(len(y)), np.ones(len(y)), y),
                    removed=(y == 1).mean(),
                )
            )
    return rows, patches

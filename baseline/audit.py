"""Paired counterfactual audit of a synthetic entailment classifier."""
from itertools import permutations
from pathlib import Path
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

N = 8
RATES = (.5, .75, .9, .95, .99, 1.)
OUT = Path('results')


def splits(seed):
    """Query: is A taller than B? Each chain and its reverse stay together."""
    orders = np.array([p for p in permutations(range(N)) if p[0] < p[-1]])
    np.random.default_rng(seed).shuffle(orders)
    return [np.vstack((a, a[:, ::-1])) for a in np.split(orders[:4000], [2500, 3000])]


def encode(orders):
    # Signed upper triangle of the adjacency matrix. Only adjacent facts are given.
    adj = np.zeros((len(orders), N, N))
    adj[np.arange(len(orders))[:, None], orders[:, :-1], orders[:, 1:]] = 1
    i, j = np.triu_indices(N, 1)
    x = adj[:, i, j] - adj[:, j, i]
    pos = orders.argsort(axis=1)
    gap = pos[:, 1] - pos[:, 0]
    return x, (gap > 0).astype(int), abs(gap)


def tag(x, c):
    return np.column_stack((x, np.broadcast_to(c, len(x))))


def hidden(model, x):
    for w, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        x = np.tanh(x @ w + b)
    return x


def unit(w):
    return w / max(np.linalg.norm(w), 1e-15)


def fit(x, y, seed):
    net = MLPClassifier(hidden_layer_sizes=(64, 32), activation='tanh',
                        learning_rate_init=.003, batch_size=128, max_iter=40,
                        n_iter_no_change=41, random_state=seed)
    # A fixed update budget makes the conditions comparable.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        return net.fit(x, y)


def audit(seed, splits_data, rate, masked=False):
    (x, y, _), (cal, _, _), (test, gold, hops) = splits_data
    u = np.random.default_rng(seed + 1000).random(len(y))
    cue = (2 * y - 1) * np.where(u < rate, 1, -1)
    model = fit(tag(x, cue * (not masked)), y, seed)
    w, b = model.coefs_[-1].ravel(), model.intercepts_[-1][0]

    def pair(a):
        return [hidden(model, tag(a, sign * (not masked))) for sign in (-1, 1)]

    lo, hi = pair(cal)
    neg, pos = pair(test)
    probe = LogisticRegression(C=1, max_iter=500).fit(
        np.vstack((lo, hi)), np.repeat([0, 1], len(cal)))
    probe_acc = probe.score(np.vstack((neg, pos)), np.repeat([0, 1], len(test)))
    a, z = neg @ w + b, pos @ w + b
    pred0, pred1 = a >= 0, z >= 0
    aligned = np.where(gold, pred1, pred0) == gold
    conflict = np.where(gold, pred0, pred1) == gold
    flip = pred0 != pred1
    delta = pos - neg

    def patch(direction):
        # Replace only the projection onto the nominated unit direction.
        d = unit(direction)
        change = (delta @ d) * (d @ w)
        return np.mean(abs(expit(a + change) - expit(a)))

    rng = np.random.default_rng(seed + 2000)
    controls = [patch(v) for v in rng.normal(size=(100, len(w)))]
    # Exploratory sensitivity check added after examining the primary results.
    sensitivity = {}
    for strength, name in [(0.001, "strong"), (1000., "weak")]:
        aux = LogisticRegression(C=strength, max_iter=1000).fit(
            np.vstack((lo, hi)), np.repeat([0, 1], len(cal)))
        sensitivity[name + "_acc"] = aux.score(
            np.vstack((neg, pos)), np.repeat([0, 1], len(test)))
        sensitivity[name + "_patch"] = patch(aux.coef_[0])
    return dict(**sensitivity, seed=seed, agreement=rate, condition='masked' if masked else 'visible',
                train_agreement=np.nan if masked else (cue == 2*y-1).mean(), probe=probe_acc,
                aligned=aligned.mean(), reversed=conflict.mean(),
                balanced=(aligned.mean()+conflict.mean())/2, flip=flip.mean(),
                direct_flip=flip[hops == 1].mean(), indirect_flip=flip[hops > 1].mean(),
                probability_shift=np.mean(abs(expit(z)-expit(a))),
                probe_patch=patch(probe.coef_[0]), mean_patch=patch((hi-lo).mean(0)),
                random_patch=np.mean(controls))


def run(seeds):
    rows = []
    with threadpool_limits(limits=1):
        for seed in range(seeds):
            data = [encode(a) for a in splits(seed)]
            rows.extend(audit(seed, data, rate) for rate in RATES)
            rows.append(audit(seed, data, 1., masked=True))
            print(f'Completed seed {seed}', flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frame = run(args.seeds)
    frame.to_csv(args.out / 'runs.csv', index=False)
    print(frame.groupby(['condition','agreement']).mean().round(3).to_string())

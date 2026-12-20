"""Exact squared-error accounting for any two forecasts on the same rows."""

import numpy as np


def decomposition(y, base, probe):
    y, a, b = [np.asarray(t, dtype=float) for t in (y, base, probe)]
    if y.ndim != 1 or y.shape != a.shape or a.shape != b.shape or not len(y):
        raise ValueError("aligned nonempty vectors required")
    if not np.isin(y, [0, 1]).all() or not all(
        ((t >= 0) & (t <= 1)).all() for t in (a, b)
    ):
        raise ValueError("binary outcomes and probabilities required")
    delta = b - a
    alignment = float(2 * np.mean((y - a) * delta))
    cost = float(np.mean(delta**2))
    gain = float(np.mean((y - a) ** 2 - (y - b) ** 2))
    if abs(alignment - cost - gain) > 1e-12:
        raise ArithmeticError("loss identity failed")
    return dict(
        alignment=alignment,
        cost=cost,
        improved=int(((y - b) ** 2 < (y - a) ** 2).sum()),
        worsened=int(((y - b) ** 2 > (y - a) ** 2).sum()),
    )

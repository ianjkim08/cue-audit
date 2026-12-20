"""Descriptive squared error decomposition by design cell."""

import numpy as np
import pandas as pd


def components(d, method):
    """Exact mean-square decomposition, using population moments."""
    p = d[method]
    y = d.private
    key = [d.model, d.request, d.order]
    p_bar = p.groupby(key).transform("mean")
    y_bar = y.groupby(key).transform("mean")
    bias = ((p_bar - y_bar) ** 2).mean()
    uncertainty = ((y - y_bar) ** 2).mean()
    spread = ((p - p_bar) ** 2).mean()
    alignment = 2 * ((p - p_bar) * (y - y_bar)).mean()
    mse = ((p - y) ** 2).mean()
    residual = mse - (bias + uncertainty + spread - alignment)
    if not np.isfinite(residual) or abs(residual) > 1e-12:
        raise ValueError("Loss decomposition mismatch")
    return dict(
        method=method,
        cell_error=bias,
        uncertainty=uncertainty,
        spread=spread,
        alignment=alignment,
        brier=mse,
        residual=residual,
    )


def decompose(data):
    rows = []
    for model in ["smol", "qwen", "paired"]:
        d = data if model == "paired" else data[data.model == model]
        for method in ["lookup", "baseline", "augmented"]:
            rows.append(dict(model=model, **components(d, method)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from policy_results import tables

    print(decompose(tables()["rows"].query("horizon==64")).to_string(index=False))

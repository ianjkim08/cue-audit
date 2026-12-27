"""Prospective exact conditional rejection probability, integrating discordance."""

import sys

import numpy as np
from scipy.stats import binom

from review.analysis import render

from .sample import ROOT


def power(n, remove, add):
    assert 0 < add + remove <= 1 and min(add, remove) >= 0
    k = np.arange(1, n + 1)
    cutoff = binom.ppf(0.05 / 16, k, 0.5)
    cutoff -= binom.cdf(cutoff, k, 0.5) > 0.05 / 16
    return float(
        binom.pmf(k, n, remove + add) @ binom.cdf(cutoff, k, add / (remove + add))
    )


def rows():
    for r, a in [(0.10, 0.02), (0.15, 0.025), (0.20, 0.025), (0.25, 0.05)]:
        for n in (64, 96, 128, 160, 192, 256):
            yield dict(
                removed=r,
                added=a,
                n=n,
                power=power(n, r, a),
                zero_upper=1 - (0.05 / 8) ** (1 / n),
            )


if __name__ == "__main__":
    p = ROOT / "power.csv"
    data = render(list(rows()))
    if "--check" in sys.argv or p.exists():
        assert p.read_bytes() == data
    else:
        p.write_bytes(data)

"""Unconditional probability of a significant decrease under paired flips."""

import numpy as np
from scipy.stats import binom


def power(n, switches, reduction, alpha):
    assert 0 < reduction <= switches < 1
    m = np.arange(n + 1)
    cutoff = binom.ppf(alpha / 2, m, 0.5) - 1
    assert np.all(binom.cdf(cutoff, m, 0.5) * 2 < alpha)
    return binom.pmf(m, n, switches) @ binom.cdf(
        cutoff, m, (switches - reduction) / (2 * switches)
    )


if __name__ == "__main__":
    for n, alpha in [(64, 0.00625), (64, 0.025), (256, 0.025)]:
        for delta in (0.03, 0.05, 0.08):
            print(n, alpha, delta, round(power(n, 0.10, delta, alpha), 5))

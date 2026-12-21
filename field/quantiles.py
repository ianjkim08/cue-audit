"""Check all stored quantiles by literal cluster duplication and reranking."""

import csv
from pathlib import Path

import numpy as np


# Keep this separate from the multiplicity-based implementation in review.analysis.
def read(key):
    return list(
        csv.DictReader(Path("field_study", key + ".csv").read_text().splitlines())
    )


def verify():
    for panel in ("workflows", "bridge"):
        data = [r for r in read("rows") if r["panel"] == panel]
        t = np.random.default_rng(221).choice(12, (20000, 12), replace=True)
        idx = np.sort((t[:, :, None] * 8 + np.arange(8)).reshape(20000, 96), axis=1)
        result = np.zeros((3, 20000))
        for start in range(0, 384, 96):
            sub = data[start : start + 96]
            obs = np.array([int(r["event"]) for r in sub])[idx]
            for method, sign in [("augmented", 1), ("revised", -1)]:
                est = np.array([float(r[method]) for r in sub])[idx]
                top = np.argsort(-est, kind="stable", axis=1)[:, :24]
                result[0] += sign * ((obs - est) ** 2).mean(axis=1) / 4
                result[1] += sign * abs((obs - est).mean(axis=1)) / 4
                result[2] += sign * np.take_along_axis(obs, top, 1).sum(1)
        got = np.percentile(result, [2.5, 97.5], axis=1).T
        expected = np.array(
            [
                [float(r["low"]), float(r["high"])]
                for r in read("intervals")
                if r["panel"] == panel
            ]
        )
        np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0)
        print(panel, got, "verified")


if __name__ == "__main__":
    verify()

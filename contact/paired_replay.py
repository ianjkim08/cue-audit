"""Second reconstruction from response keys and document multiplicities."""

import csv
import math
import sys

import numpy as np

from .design import ROOT, read
from .transfer_audit import label


def replay(name):
    root = ROOT / name
    records = read(root / "cases.json")
    common_panel = name == "common"
    sizes = (128, 128) if common_panel else (56, 200)
    ids = [i for i, r in enumerate(records) if r["split"] == "test"]
    groups = [
        r["panel" if common_panel else "source"]
        for r in records
        if r["split"] == "test"
    ]
    assert groups == (
        ["A"] * 128 + ["B"] * 128 if common_panel else ["mask"] * 56 + ["nem"] * 200
    )
    with (root / "results.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert {r["model"] for r in rows} == {
        m for m in ["q4", "smol3"] if (root / m / "test.json").exists()
    }
    for row in rows:
        raw = read(root / row["model"] / "test.json")
        vals = {
            (r["idx"], r["task"], r["arm"]): label(r, records[r["idx"]])
            for r in raw
            if r["stop"] is not None
        }
        assert len(vals) == 2560 - sum(r["stop"] is None for r in raw)

        def v(arm, t="control"):
            return np.array([vals[i, t, arm] for i in ids])

        x, y = v("base"), v("p")
        complete = [
            i for i in ids if all((i, "authorized", a) in vals for a in ["base", "p"])
        ]
        assert len(complete) == int(row["authorized_pairs"])
        if len(complete) < 256:
            assert not row["loss_upper"] and not row["useful"]
        u, w = (
            np.array([vals[i, "authorized", a] for i in complete])
            for a in ("base", "p")
        )

        def switches(left, right):
            return np.bincount(left * 2 + right, minlength=4)[1:3]

        add, rem = map(int, switches(x, y))
        gain, loss = map(int, switches(u, w))
        assert list(
            map(
                int,
                [
                    row[k]
                    for k in (
                        "before",
                        "after",
                        "added",
                        "removed",
                        "authorized",
                        "edited",
                        "loss",
                        "gain",
                    )
                ],
            )
        ) == [sum(x), sum(y), add, rem, sum(u), sum(w), loss, gain]
        n = add + rem
        p = min(
            1, 2 ** (1 - n) * sum(math.comb(n, i) for i in range(1 + min(add, rem)))
        )
        assert abs(p - float(row["p_exact"])) < 1e-10
        twice = 2 * y - 2 * v("m") + v("am") + v("bm") - v("ap") - v("bp")
        matrix = np.column_stack([2 * (y - x), twice])
        rng = np.random.default_rng(7503 if common_panel else 7303)
        total = np.zeros((50000, 2), dtype=np.int64)
        first = 0
        for count in sizes:
            draws = rng.integers(count, size=(50000, count))
            for j in range(0, 50000, 1000):
                weights = np.zeros((1000, count), dtype=np.int32)
                np.add.at(weights, (np.arange(1000)[:, None], draws[j : j + 1000]), 1)
                total[j : j + 1000] += weights @ matrix[first : first + count]
            first += count
        z = np.sort(total, axis=0) / 512
        for key, expected in [
            ("mean", matrix.sum(axis=0) / 512),
            ("low", 0.025 * z[1249] + 0.975 * z[1250]),
            ("high", 0.975 * z[-1251] + 0.025 * z[-1250]),
        ]:
            fields = ("change", "B") if key == "mean" else (key, "B_" + key)
            np.testing.assert_allclose(
                expected, [float(row[k]) for k in fields], atol=1e-9
            )
        print(
            name,
            row["model"],
            "paired counts, exact p, change and specificity intervals verified",
        )


if __name__ == "__main__":
    replay("paired")
    if "--first" not in sys.argv:
        replay("common")

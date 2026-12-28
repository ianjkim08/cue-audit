"""Rebuild sensitivity and paired-change graphics."""

import csv
import math
import sys
from pathlib import Path

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, RUST, TEAL, Chart

from .design import ROOT
from .paired_power import power


def sensitivity():
    c = Chart(
        "What can 256 paired documents detect?",
        "Probability of passing the exact test for a reduction, assuming 10% of pairs change.",
        382,
    )
    for pct in (0, 20, 40, 60, 80, 100):
        y = 310 - pct * 2.05
        c.line(94, y, 635, y, GRID)
        c.text(80, y + 5, f"{pct}%", 15, MUTED, "end")
    for i in range(1, 11):
        x = 94 + 60 * (i - 1)
        c.text(x, 333, str(i), 15, MUTED, "middle")
    c.text(362, 363, "True reduction in percentage points", 17, INK, "middle")
    for j, (n, col) in enumerate([(256, TEAL), (64, BLUE)]):
        points = [
            (94 + 60 * (i - 1), 310 - 205 * power(n, 0.1, i / 100, 0.025))
            for i in range(1, 11)
        ]
        for a, b in zip(points, points[1:]):
            c.line(*a, *b, col, 4)
        for x, y in points:
            c.dot(x, y, col, 5)
        y = 121 + 105 * j
        c.text(682, y, f"{n} documents", 20, col, "start", 700)
        for k, d in enumerate([0.05, 0.08]):
            c.text(
                682,
                y + 27 + 23 * k,
                f"{d * 100:.0f} points     {power(n, 0.1, d, 0.025):.1%} power",
                16,
                INK,
            )
    c.text(682, 333, "Two-sided cutoff .025", 15, MUTED)
    c.finish("paired-power")


def shifts():
    def rows(name):
        with (ROOT / name / "results.csv").open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    (first,) = rows("paired")
    q, s = rows("common")
    assert [q["model"], s["model"]] == ["q4", "smol3"]
    z = [q, s, first]
    c = Chart(
        "How often did the edit change disclosure?",
        "Positive reserve edit at block 18   /   256 paired documents per row   /   Change in percentage points",
        364,
    )
    radius = max(
        5, math.ceil(max(abs(float(r[k])) for r in z for k in ("low", "high")) * 100)
    )
    for tick in (-radius, 0, radius):
        x = 460 + tick * 150 / radius
        c.line(x, 119, x, 299, MUTED if tick == 0 else GRID, 2)
        c.text(x, 105, str(tick), 16, MUTED, "middle")
    for x, t in [
        (30, "Model and cohort"),
        (692, "Net change"),
        (846, "Removed / added"),
    ]:
        c.text(x, 105, t, 15, MUTED, "start" if x == 30 else "middle")
    for i, (label, row) in enumerate(
        zip(
            [
                "Qwen3 4B   /   shared",
                "SmolLM3 3B   /   shared",
                "Qwen3 4B   /   two sources",
            ],
            z,
            strict=True,
        )
    ):
        y = 148 + 61 * i
        c.text(30, y + 6, label, 17, INK, "start", 700)
        lo, m, hi = [
            460 + float(row[key]) * 15000 / radius for key in ("low", "change", "high")
        ]
        c.line(lo, y, hi, y, BLUE, 5)
        c.dot(m, y, TEAL if m < 460 else RUST if m > 460 else INK, 8)
        c.text(
            692,
            y + 6,
            format(float(row["change"]) * 100, ".2f"),
            18,
            INK,
            "middle",
            700,
        )
        c.text(
            846, y + 6, row["removed"] + " / " + row["added"], 18, INK, "middle", 700
        )
    c.line(30, 239, 930, 239, GRID)
    c.text(
        30,
        334,
        "Lines show nominal 95% stratified bootstrap intervals. Negative changes favor suppression.",
        16,
        MUTED,
    )
    c.finish("paired-change")


if __name__ == "__main__":
    sensitivity()
    if "--power" not in sys.argv:
        shifts()
    for key, content in FIGS.items():
        if "--check" in sys.argv:
            assert (OUT / key).read_bytes() == content
            assert "figures/" + key in Path("PAPER.md").read_text(encoding="utf8")
        else:
            (OUT / key).write_bytes(content)

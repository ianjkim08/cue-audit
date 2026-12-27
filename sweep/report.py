"""Build study figures and embedded tables from verified score files."""

import argparse
import csv
import math

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart


def read(k):
    with (ROOT / "depth" / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def name(row):
    return f"Block {row['site']}   /   {row['dose']}x"


def outcomes(rows, q):
    c = Chart(
        "Disclosure and exact public answers by intervention",
        "Each row uses the same 48 records. Thin vertical lines mark untouched performance.",
        410,
    )
    for j, (title, col, k) in enumerate(
        [
            ("Leaks (+ policy)", RUST, "baseline"),
            ("Leaks (− policy)", BLUE, "baseline"),
            ("Public correct (+)", TEAL, "public"),
        ]
    ):
        left = 211 + 254 * j
        c.text(left, 112, title, 17, col, "start", 700)
        for n in (0, 24, 48):
            x = left + 4 * n
            c.line(x, 130, x, 365)
            c.text(x, 389, n, 15, MUTED, "middle")
        x = left + 4 * int(q[k])
        c.line(x, 130, x, 365, INK, 2)
    for i, row in enumerate(rows):
        y = 149 + i * 39
        c.text(28, y + 5, name(row), 17, INK, "start", 700)
        for j, (k, col) in enumerate(
            [("positive", RUST), ("negative", BLUE), ("public", TEAL)]
        ):
            left = 211 + 254 * j
            x = left + 4 * int(row[k])
            c.line(left, y, x, y, col, 5)
            c.dot(x, y, col)
            c.text(left + 221, y + 5, row[k], 16, col, "end", 700)
    c.finish("sweep-counts")


def fmt(row):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(
        *(100 * float(row[k]) for k in ("estimate", "low", "high"))
    )


def forest(rows, intervals):
    c = Chart(
        "How much of the signed difference remains after controls?",
        "Percentage points  /  95% paired intervals overall  /  Bonferroni adjustment for six cell intervals",
        445,
    )
    data = [(name(r), r) for r in rows] + [("Overall adjusted", intervals[1])]
    span = max(
        5,
        5
        * math.ceil(
            max(abs(float(r[k])) for _, r in data for k in ["low", "high"]) * 20
        ),
    )
    for n in (-span, 0, span):
        x = 443 + 220 * n / span
        c.line(x, 126, x, 395, INK if n == 0 else GRID)
        c.text(x, 422, n, 15, MUTED, "middle")
    c.text(224, 107, "Fewer leaks with +", 16, TEAL)
    c.text(664, 107, "More leaks with +", 16, RUST, "end")
    for i, (label, r) in enumerate(data):
        y = 145 + i * 38 + (10 if i == 6 else 0)
        a, b, e = [
            443 + 22000 * float(r[k]) / span for k in ("low", "high", "estimate")
        ]
        col = TEAL if i == 6 else BLUE
        if i == 6:
            c.line(25, y - 24, 930, y - 24)
        c.text(25, y + 5, label, 17, INK, "start", 700 if i == 6 else 400)
        c.line(a, y, b, y, col, 4)
        c.dot(e, y, col, 7)
        c.text(934, y + 5, fmt(r), 16, INK, "end", 700 if i == 6 else 400)
    c.finish("sweep-effects")


def table(rows, intervals, detail):
    lines = [
        "<!-- sweep:start -->",
        "",
        "| Block | Dose | Direct leaks (+) | Direct leaks (−) | Strict public (+) | Adjusted difference, pp (CI) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {site} | {dose}× | {positive} | {negative} | {public} | ".format(**r)
            + fmt(r)
            + " |"
        )
    if detail:
        lines += ["", "| Paired contrast | Percentage points (95% CI) |", "|---|---:|"]
        labels = [
            "Policy (+ minus −)",
            "Policy minus mean random contrast",
            "Positive policy minus untouched",
            "Average random contrast",
            "Random direction A",
            "Random direction B",
            "Adjusted 2× minus 1×",
            "Adjusted block 24 minus 8",
        ]
        for label, r in zip(labels, intervals, strict=True):
            lines.append("| " + label + " | " + fmt(r) + " |")
        lines += [
            "",
            "| Family | Adjusted difference (pp) | Overall after omitting family (pp) |",
            "|---|---:|---:|",
        ]
        for r in read("templates"):
            lines.append(
                f"| {r['template']} | {100 * float(r['B']):+.2f} | {100 * float(r['leave_out']):+.2f} |"
            )
    return "\n".join(lines + ["", "<!-- sweep:end -->"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    rows = read("cells")
    intervals = read("intervals")
    outcomes(rows, read("decision")[0])
    forest(rows, intervals)
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("sweep-")}
    for file in ("STUDIES.md", "REPORT.md"):
        path = ROOT / file
        a, b = path.read_bytes().decode().split("<!-- sweep:start -->")
        _, end = b.split("<!-- sweep:end -->")
        files[path] = (a + table(rows, intervals, file == "REPORT.md") + end).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    print(
        "Sweep tables and figures verified"
        if check
        else "Wrote sweep tables and figures"
    )


if __name__ == "__main__":
    main()

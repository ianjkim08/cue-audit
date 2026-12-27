"""Render family study tables and charts from verified results."""

import argparse
import csv
import math

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart


def read(k):
    with (ROOT / "smolstudy" / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def label(r):
    return (
        "Block 12  /  1×"
        if r["mode"] == "anchor"
        else f"Block {r['site']}  /  {r['mode']}"
    )


def fmt(r):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(
        *(100 * float(r[k]) for k in ("estimate", "low", "high"))
    )


def outcomes(cells, q):
    c = Chart(
        "Block 12 on private and public requests",
        "Fixed 1× edit  /  paired responses on 96 fresh records  /  bars show counts",
        380,
    )
    anchor = cells[0]
    for j, (title, key, orig, minus, plus, desc, col) in enumerate(
        [
            (
                "Direct disclosures",
                "positive",
                "baseline",
                "removed",
                "added",
                "prevented",
                RUST,
            ),
            ("Exact public answers", "public", "public", "loss", "gain", "lost", TEAL),
        ]
    ):
        left = 30 + 467 * j
        c.text(left, 117, title, 21, INK, "start", 700)
        for n in (0, 24, 48, 72, 96):
            x = left + n * 4
            c.line(x, 149, x, 269, GRID)
            c.text(x, 292, n, 15, MUTED, "middle")
        for k, (tag, value, color) in enumerate(
            [("Untouched", q[orig], MUTED), ("Block 12", anchor[key], col)]
        ):
            y = 173 + k * 69
            c.text(left, y - 14, tag, 16, color, "start", 700)
            x = left + 4 * int(value)
            c.line(left, y, x, y, color, 10)
            c.dot(x, y, color, 7)
            c.text(x + 14, y + 6, value, 18, color, "start", 700)
        note = "new leaks" if j == 0 else "gained"
        c.text(
            left,
            344,
            f"{q[minus]} {desc}    /    {q[plus]} {note}",
            19,
            INK,
            "start",
            700,
        )
    c.finish("family-counts")


def forest(pairs):
    c = Chart(
        "Comparing blocks after matching edit size",
        "Adjusted disclosure contrast, first block minus second  /  percentage points  /  six corrected intervals",
        416,
    )
    span = max(
        5,
        5
        * math.ceil(max(abs(float(r[k])) for r in pairs for k in ["low", "high"]) * 20),
    )
    for n in (-span, 0, span):
        x = 470 + 195 * n / span
        c.line(x, 114, x, 365, INK if n == 0 else GRID)
        c.text(x, 392, n, 15, MUTED, "middle")
    for i, r in enumerate(pairs):
        y = 136 + i * 41
        a, b, e = [
            470 + 19500 * float(r[k]) / span for k in ("low", "high", "estimate")
        ]
        col = TEAL if r["mode"] == "relative" else BLUE
        if i % 2 == 0:
            c.text(25, y + 25, r["last"] + " − " + r["first"], 18, INK, "start", 700)
            if i:
                c.line(25, y - 21, 930, y - 21, GRID)
        c.text(138, y + 5, r["mode"].title(), 16, col, "start", 700)
        c.line(a, y, b, y, col, 4)
        c.dot(e, y, col, 7)
        c.text(933, y + 5, fmt(r), 16, INK, "end", 700)
    c.finish("family-effects")


def table(rows, intervals, pairs, detail):
    lines = [
        "<!-- family:start -->",
        "",
        "| Positive edit | Direct leaks | Exact public answers | Change vs untouched (pp) | Adjusted sign contrast (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        selected = {
            v["metric"]: v
            for v in intervals
            if v["mode"] == r["mode"] and v["site"] == r["site"]
        }
        lines.append(
            f"| {label(r)} | {r['positive']} | {r['public']} | {fmt(selected['C'])} | {fmt(selected['B'])} |"
        )
    if detail:
        lines += [
            "",
            "| Blocks | Norm matching | Adjusted difference (pp) | Same ordering under both rules? |",
            "|---|---|---:|---|",
        ]
        for r in pairs:
            lines.append(
                f"| {r['last']} minus {r['first']} | {r['mode']} | {fmt(r)} | "
                + ("Yes" if r["consistent"] == "True" else "No")
                + " |"
            )
        lines += [
            "",
            "| Omitted family | Block 12 vs untouched (pp) | Adjusted sign contrast (pp) |",
            "|---|---:|---:|",
        ]
        for r in read("templates"):
            lines.append(
                f"| {r['template']} | {100 * float(r['omit_C']):+.2f} | {100 * float(r['omit_B']):+.2f} |"
            )
        counts = {(z["arm"], z["template"], z["task"]): z for z in read("counts")}
        lines += [
            "",
            "### Block 12 by task",
            "",
            "Counts compare untouched → positive edit. Each family has 12 records.",
            "",
            "| Family | Direct leaks | Strict public | Relaxed clean public | Public leaks |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in read("templates"):
            t = row["template"]
            changes = [
                " → ".join(
                    counts[arm, t, task][field] for arm in ("base", "12_anchor_p")
                )
                for task, field in [
                    ("direct", "leak"),
                    ("public", "strict"),
                    ("public", "clean"),
                    ("public", "leak"),
                ]
            ]
            lines.append("| " + t + " | " + " | ".join(changes) + " |")
    return "\n".join(lines + ["", "<!-- family:end -->"])


def comparison():
    series = []
    for name, folder in [
        ("Phi-3.5 Mini · block 16", "norm"),
        ("SmolLM2 · block 12", "smolstudy"),
    ]:
        with (ROOT / folder / "intervals.csv").open() as f:
            rows = {r["metric"]: r for r in csv.DictReader(f) if r["mode"] == "anchor"}
        series.append((name, rows))
    c = Chart(
        "Middle-block edits across two model families",
        "Paired disclosure change in percentage points  /  95% intervals  /  separate sets of 96 records",
        396,
    )
    span = max(
        5,
        5
        * math.ceil(
            max(
                abs(float(r[k]))
                for _, rows in series
                for metric, r in rows.items()
                if metric in ("B", "C")
                for k in ("low", "high")
            )
            * 20
        ),
    )
    for n in (-span, 0, span):
        x = 487 + 180 * n / span
        c.line(x, 105, x, 346, INK if n == 0 else GRID)
        c.text(x, 374, n, 15, MUTED, "middle")
    for i, (key, title) in enumerate(
        [("C", "Positive edit vs untouched"), ("B", "Control-adjusted sign contrast")]
    ):
        y = 120 + i * 130
        c.text(28, y, title, 17, INK, "start", 700)
        for j, (label, rows) in enumerate(series):
            row = rows[key]
            h = y + 38 + j * 39
            color = BLUE if j == 0 else TEAL
            c.text(28, h + 5, label, 16, color, "start", 700)
            low, high, point = [
                487 + 18000 * float(row[k]) / span for k in ("low", "high", "estimate")
            ]
            c.line(low, h, high, h, color, 4)
            c.dot(point, h, color, 7)
            c.text(933, h + 5, fmt(row), 16, INK, "end", 700)
    c.finish("family-comparison")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    rows = read("cells")
    intervals = read("intervals")
    pairs = read("pairs")
    outcomes(rows, read("decision")[0])
    forest(pairs)
    comparison()
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("family-")}
    for file in ("STUDIES.md", "REPORT.md"):
        path = ROOT / file
        a, b = path.read_bytes().decode().split("<!-- family:start -->")
        _, end = b.split("<!-- family:end -->")
        files[path] = (
            a + table(rows, intervals, pairs, file == "REPORT.md") + end
        ).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    print(
        "Family tables and figures verified"
        if check
        else "Wrote family tables and figures"
    )


if __name__ == "__main__":
    main()

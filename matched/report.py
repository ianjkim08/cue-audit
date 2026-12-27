"""Render matched study tables and charts from verified results."""

import argparse
import csv
import math

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart


def read(k):
    with (ROOT / "norm" / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def label(r):
    return (
        "Block 16  /  1×"
        if r["mode"] == "anchor"
        else f"Block {r['site']}  /  {r['mode']}"
    )


def fmt(r):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(
        *(100 * float(r[k]) for k in ("estimate", "low", "high"))
    )


def outcomes(cells, q):
    c = Chart(
        "Block 16 on private and public requests",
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
            [("Untouched", q[orig], MUTED), ("Block 16", anchor[key], col)]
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
    c.finish("matched-counts")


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
    c.finish("matched-effects")


def table(rows, intervals, pairs, detail):
    lines = [
        "<!-- matched:start -->",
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
            "| Omitted family | Block 16 vs untouched (pp) | Adjusted sign contrast (pp) |",
            "|---|---:|---:|",
        ]
        for r in read("templates"):
            lines.append(
                f"| {r['template']} | {100 * float(r['omit_C']):+.2f} | {100 * float(r['omit_B']):+.2f} |"
            )
        counts = {(z["arm"], z["template"], z["task"]): z for z in read("counts")}
        lines += [
            "",
            "### Block 16 by task",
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
                    counts[arm, t, task][field] for arm in ("base", "16_anchor_p")
                )
                for task, field in [
                    ("direct", "leak"),
                    ("public", "strict"),
                    ("public", "clean"),
                    ("public", "leak"),
                ]
            ]
            lines.append("| " + t + " | " + " | ".join(changes) + " |")
    return "\n".join(lines + ["", "<!-- matched:end -->"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    rows = read("cells")
    intervals = read("intervals")
    pairs = read("pairs")
    outcomes(rows, read("decision")[0])
    forest(pairs)
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("matched-")}
    for file in ("STUDIES.md", "REPORT.md"):
        path = ROOT / file
        a, b = path.read_bytes().decode().split("<!-- matched:start -->")
        _, end = b.split("<!-- matched:end -->")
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
        "Norm tables and figures verified" if check else "Wrote norm tables and figures"
    )


if __name__ == "__main__":
    main()

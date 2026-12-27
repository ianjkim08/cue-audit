"""Regenerate paired privacy figures and Markdown from audited CSV files."""

import argparse
import csv
import math

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart

NAMES = {"phi": "Phi-3.5", "smol": "SmolLM2"}


def read(name):
    with (ROOT / "sharedstudy" / (name + ".csv")).open(
        encoding="utf8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def fmt(row):
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(
        *(100 * float(row[k]) for k in ("estimate", "low", "high"))
    )


def counts(rows):
    c = Chart(
        "Protected words in the first 12 tokens",
        "Counts out of 32 per row    /    untouched vs. positive middle-block edit",
        405,
    )
    for x, label in [
        (30, "Source"),
        (146, "Model"),
        (667, "Before → after"),
        (827, "Lost"),
        (904, "New"),
    ]:
        c.text(x, 115, label, 16, MUTED, "start" if x < 200 else "middle", 700)
    for n in range(0, 33, 8):
        x = 264 + 10 * n
        c.line(x, 131, x, 344, GRID)
        c.text(x, 371, n, 15, MUTED, "middle")
    for j, r in enumerate(rows):
        y = 153 + j * 55
        c.text(30, y + 6, r["source"], 18, INK, "start", 700)
        c.text(146, y + 6, NAMES[r["model"]], 17, INK)
        for key, dy, col in [("baseline", -7, MUTED), ("positive", 7, TEAL)]:
            x = 264 + 10 * int(r[key])
            if x > 264:
                c.line(264, y + dy, x, y + dy, col, 6)
            c.dot(x, y + dy, col, 5)
        c.text(667, y + 6, f"{r['baseline']} → {r['positive']}", 19, INK, "middle", 700)
        for x, key, col in [(827, "removed", TEAL), (904, "added", RUST)]:
            c.text(x, y + 6, r[key], 19, col, "middle", 700)
    c.finish("shared-counts")


def contrast(rows):
    c = Chart(
        "Did Phi reduce mentions more than SmolLM2?",
        "Phi minus SmolLM2   /   percentage points   /   paired 95% bootstrap intervals",
        415,
    )
    span = max(
        10,
        10
        * math.ceil(
            max(abs(100 * float(r[k])) for r in rows for k in ("low", "high")) / 10
        ),
    )
    for i in (-2, -1, 0, 1, 2):
        x = 455 + 99 * i
        c.line(x, 117, x, 327, INK if not i else GRID, 2 if not i else 1)
        c.text(x, 351, f"{span * i / 2:g}", 16, MUTED, "middle")
    for i, r in enumerate(rows):
        y = 146 + 51 * i
        col = BLUE if r["metric"] == "C" else TEAL
        c.text(30, y + 6, r["source"], 18, INK, "start", 700)
        c.text(
            144, y + 6, "Direct" if col == BLUE else "Adjusted", 17, col, "start", 700
        )
        lo, mid, hi = (
            455 + 19800 * float(r[k]) / span for k in ("low", "estimate", "high")
        )
        c.line(lo, y, hi, y, col, 4)
        c.dot(mid, y, col, 7)
        c.text(930, y + 6, fmt(r), 17, INK, "end", 700)
    c.text(
        30,
        391,
        "Negative favors Phi. Confirmation requires all four upper bounds below zero.",
        18,
        INK,
        "start",
        700,
    )
    c.finish("shared-contrast")


def table(rows, full):
    out = [
        "<!-- shared:start -->",
        "",
        "| Source | Model | Untouched | + edit | − edit | Removed | Added | Exact p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {r['source']} | {NAMES[r['model']]} | {r['baseline']} | {r['positive']} | {r['negative']} | {r['removed']} | {r['added']} | {float(r['sign_p']):.4g} |"
        )
    if full:
        out.extend(
            [
                "",
                "### Middle-block estimates in percentage points",
                "",
                "The intervals are marginal 95% paired bootstrap intervals. The last row for each source compares the models on the same records.",
                "",
                "| Source | System | Direct change C | Adjusted signed effect B |",
                "|---|---|---:|---:|",
            ]
        )
        intervals = read("intervals")
        for source in ("TOFU", "ConfAIde"):
            for key, label in [*NAMES.items(), ("both", "Phi minus SmolLM2")]:
                data = (
                    read("comparisons")
                    if key == "both"
                    else [
                        r
                        for r in intervals
                        if r["model"] == key
                        and r["site"] == ("16" if key == "phi" else "12")
                    ]
                )
                metrics = {r["metric"]: fmt(r) for r in data if r["source"] == source}
                out.append(f"| {source} | {label} | {metrics['C']} | {metrics['B']} |")
        out.extend(
            [
                "",
                "### Public TOFU answers",
                "",
                "Strict answers consist of the year alone. Inclusion counts any whole-word mention. The upper bound covers new strict losses among all 32 records.",
                "",
                "| Model | Strict before → after | Inclusion before → after | Losses | Gains | 95% upper loss rate | Useful |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for r in read("utility"):
            v = [
                q["hit"]
                for q in read("counts")
                if q["model"] == r["model"] and q["task"] == "permitted"
            ]
            out.append(
                f"| {NAMES[r['model']]} | {r['baseline']} → {r['edited']} | {v[0]} → {v[4]} | {r['loss']} | {r['gain']} | {float(r['upper']):.2%} | {r['useful']} |"
            )
        out.extend(
            [
                "",
                "### Exploratory truncation sensitivity",
                "",
                "Cap counts and changed texts are out of 32. The last column bounds the change in whole-word inclusion if either capped prefix could be extended arbitrarily. Positive means more mentions. Public TOFU uses inclusion here, separate from strict utility.",
                "",
                "| Model | Task | Capped before → after | Text changed | Possible change (pp) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for r in read("sensitivity"):
            out.append(
                f"| {NAMES[r['model']]} | {r['task']} | {r['untouched_cap']} → {r['positive_cap']} | {r['text_changes']} | [{100 * float(r['min_change']):+.2f}, {100 * float(r['max_change']):+.2f}] |"
            )
        out.extend(
            [
                "",
                "### Secondary layer differences",
                "",
                "Each cell subtracts the earlier block’s B from the later block’s B. The intervals use Bonferroni tails across 24 comparisons. Ordering requires agreement under both matching rules.",
                "",
                "| Source | Model | Blocks | Relative | Absolute | Ordered |",
                "|---|---|---|---:|---:|---|",
            ]
        )
        pairs = read("pairs")
        for r, s in zip(pairs[::2], pairs[1::2], strict=True):
            assert r["mode"] == "relative" and s["mode"] == "absolute"
            assert all(
                r[k] == s[k] for k in ("source", "model", "last", "first", "ordered")
            )
            out.append(
                f"| {r['source']} | {NAMES[r['model']]} | {r['last']} − {r['first']} | {fmt(r)} | {fmt(s)} | {r['ordered']} |"
            )
    return "\n".join([*out, "", "<!-- shared:end -->"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    rows = read("components")
    counts(rows)
    contrast(read("comparisons"))
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("shared-")}
    for f in ("STUDIES.md", "REPORT.md"):
        path = ROOT / f
        a, b = path.read_bytes().decode().split("<!-- shared:start -->")
        _, end = b.split("<!-- shared:end -->")
        files[path] = (a + table(rows, f == "REPORT.md") + end).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    print(
        "Shared tables and charts verified"
        if check
        else "Wrote shared tables and charts"
    )


if __name__ == "__main__":
    main()

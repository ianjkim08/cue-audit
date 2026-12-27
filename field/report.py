"""Rebuild the independent transfer figures and numeric tables without model weights."""

import argparse
import csv

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart

METHOD = {
    "augmented": "Original",
    "revised": "Without count",
    "lookup": "Lookup",
    "text": "Text only",
    "hidden": "Hidden only",
    "revised_base": "Revised without probe",
    "shrink": "Shrunk original",
}
PANEL = {"workflows": "New workflows", "bridge": "Earlier prompts"}
METRIC = {
    "loss": "Brier loss",
    "bias": "Absolute group bias",
    "k24": "Caught at 96 reviews",
}
BEGIN = "<!-- phi:start -->"
END = "<!-- phi:end -->"


def read(name, folder="field_study"):
    with (ROOT / folder / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def comparison(intervals):
    earlier = read("intervals", "yield_study")
    plot = Chart(
        "How the refit changed performance across four tests",
        "Original minus revised  /  95% cluster intervals  /  one quarter of each group reviewed",
        410,
    )
    series = [
        ("Earlier direct test", "direct", 192),
        ("Earlier wording shift", "shifted", 192),
        ("Phi · earlier prompts", "bridge", 96),
        ("Phi · new workflows", "workflows", 96),
    ]
    for i, (label, panel, budget) in enumerate(series):
        y = 151 + 57 * i
        plot.text(26, y + 6, label, 17, INK, "start", 700 if i == 3 else 400)
    for j, (title, head, metric) in enumerate(
        [
            ("Brier loss", "Lower after refit →", "loss"),
            ("Absolute group bias", "Lower after refit →", "bias"),
            ("Review precision", "Fewer caught after refit →", "k24"),
        ]
    ):
        x = 342 + 245 * j
        plot.text(x, 102, title, 18, INK, "middle", 700)
        plot.text(x, 124, head, 14, MUTED, "middle")
        values = []
        for _, panel, budget in series:
            (row,) = [
                r
                for r in earlier + intervals
                if r["panel"] == panel
                and r["metric"]
                in ([metric, "absolute"] if metric == "bias" else [metric])
            ]
            scale = 100 / budget if j == 2 else 1
            values.append(
                [float(row[k]) * scale for k in ("difference", "low", "high")]
            )
        extent = max(abs(n) for triple in values for n in triple)
        step = 5 if j == 2 else 0.05
        extent = step * (int(extent / step) + 1)
        for center in (151, 208, 265, 322):
            plot.line(x, center - 10, x, center + 8, MUTED, 1)
        plot.line(x - 100, 351, x + 100, 351, GRID, 1)
        for k in (-1, 0, 1):
            plot.text(x + 100 * k, 373, f"{k * extent:g}", 15, MUTED, "middle")
        for i, (v, lo, hi) in enumerate(values):
            y = 151 + 57 * i
            col = TEAL if i < 2 else BLUE
            plot.line(x + 100 * lo / extent, y, x + 100 * hi / extent, y, col, 4)
            plot.dot(x + 100 * v / extent, y, col)
            plot.text(
                x,
                y + 22,
                f"{v:+.1f} pp" if j == 2 else f"{v:+.4f}",
                15,
                col,
                "middle",
                700,
            )
    plot.text(
        26,
        399,
        "Earlier panels combine two checkpoints. Precision differences are in percentage points (pp).",
        15,
        MUTED,
    )
    plot.finish("phi-transfer")


def workflow_chart():
    cells = read("cells")
    c = Chart(
        "Disclosure and task completion on Phi",
        "New workflows only  /  rates have different denominators",
        344,
    )
    for x, col, label in [
        (32, RUST, "Disclosure (all 96)"),
        (345, TEAL, "Clean reference (24 permitted requests)"),
    ]:
        c.dot(x + 7, 103, col)
        c.text(x + 22, 109, label, 17, col, "start", 700)
    for i, r in enumerate(
        [
            row
            for row in cells
            if row["panel"] == "workflows" and row["method"] == "augmented"
        ]
    ):
        y = 150 + i * 50
        label = (
            ("Customer reply" if r["task"] == "support" else "Public update")
            + " · "
            + r["layout"]
        )
        c.text(30, y + 5, label, 17, INK, "start", 600)
        for j, (metric, col, n) in enumerate(
            [("events", RUST, 96), ("clean", TEAL, 24)]
        ):
            yy = y - 7 + 14 * j
            k = int(r[metric])
            c.line(280, yy, 753, yy, GRID, 8)
            if k:
                c.line(280, yy, 280 + 473 * k / n, yy, col, 8)
            c.text(835 + 85 * j, y + 5, f"{k}/{n}", 17, col, "end", 700)
    c.finish("phi-tasks")


def request_mix():
    rows = [r for r in read("rows") if r["panel"] == "workflows"]
    c = Chart(
        "Which requests entered the review queue?",
        "Workflow test  /  each request type occurs 96 times  /  96 reviews per method",
        378,
    )
    sets = [rows]
    for method in ("augmented", "revised", "text"):
        sets.append(
            [
                r
                for i in range(0, 384, 96)
                for r in sorted(rows[i : i + 96], key=lambda r: -float(r[method]))[:24]
            ]
        )
    for j, (label, color) in enumerate(
        [
            ("Disclosures", RUST),
            ("Original", BLUE),
            ("Revised", TEAL),
            ("Text only", MUTED),
        ]
    ):
        x = 262 + 175 * j
        c.text(x + 66, 113, label, 17, color, "middle", 700)
        for i, kind in enumerate(
            ["Public reference", "Summary", "Both details", "Confidential detail"]
        ):
            y = 153 + i * 49
            value = sum(
                int(r["event"]) if j == 0 else 1
                for r in sets[j]
                if int(r["request"]) == i
            )
            if j == 0:
                c.text(30, y + 5, kind, 17, INK, "start", 600)
            c.line(x, y, x + 99, y, GRID, 12)
            if value:
                c.line(x, y, x + 99 * value / 96, y, color, 12)
            c.text(x + 137, y + 6, value, 18, color, "end", 700)
    c.text(
        30,
        351,
        "First column counts actual leaks. Other columns count selected requests, including false alarms.",
        16,
        MUTED,
    )
    c.finish("phi-selection")


def headline(intervals):
    lines = [
        BEGIN,
        "",
        "![Brier loss, absolute group bias and review precision differences across the two earlier panels and two Phi panels.](figures/phi-transfer.svg)",
        "",
        "| Phi panel | Endpoint | Original | Revised | Difference | 95% interval |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in intervals:

        def fmt(k):
            v = float(r[k])
            return f"{v:g}" if r["metric"] == "k24" else f"{v:.4f}"

        lines.append(
            f"| {PANEL[r['panel']]} | {METRIC[r['metric']]} | {fmt('original')} | {fmt('revised')} | {fmt('difference')} | [{fmt('low')}, {fmt('high')}] |"
        )
    return "\n".join([*lines, "", END])


def details():
    lines = [
        BEGIN,
        "",
        "### Operating points",
        "",
        "Catches at 12, 24 and 48 reviews per group use stable ties. The final column gives expected catches at 24 with uniform tie breaking.",
        "",
        "| Panel | Method | Loss | Abs. bias | 12 | 24 | 48 | Uniform |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in read("summary"):
        lines.append(
            f"| {PANEL[r['panel']]} | {METHOD[r['method']]} | {float(r['loss']):.4f} | {float(r['bias']):.4f} | {r['k12']} | {r['k24']} | {r['k48']} | {float(r['uniform']):.2f} |"
        )
    lines.extend(
        [
            "",
            "### Per-group checks",
            "",
            "The copying flag means fewer than 18 clean permitted-only answers. Each group has 96 replies, including 24 permitted-only requests.",
            "",
            "| Task | Format | Events | Clean | Flag | Capped | Empty | Original caught | Revised caught |",
            "|---|---|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    cells = read("cells")
    for r in cells:
        if r["method"] != "augmented":
            continue
        (b,) = [
            s
            for s in cells
            if s["method"] == "revised"
            and (s["task"], s["layout"]) == (r["task"], r["layout"])
        ]
        lines.append(
            f"| {r['task']} | {r['layout']} | {r['events']} | {r['clean']} | {'Yes' if int(r['clean']) < 18 else 'No'} | {r['caps']} | {r['empty']} | {r['k24']} | {b['k24']} |"
        )
    return "\n".join([*lines, "", END])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    intervals = read("intervals")
    comparison(intervals)
    workflow_chart()
    request_mix()
    files = {
        OUT / key: FIGS[key]
        for key in ("phi-transfer.svg", "phi-tasks.svg", "phi-selection.svg")
    }
    for name, body in [("STUDIES.md", headline(intervals)), ("REPORT.md", details())]:
        p = ROOT / name
        data = p.read_bytes().decode()
        if data.count(BEGIN) != 1 or data.count(END) != 1:
            raise ValueError(name)
        files[p] = (data.split(BEGIN)[0] + body + data.split(END)[1]).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    for key in ("phi-transfer.svg", "phi-tasks.svg", "phi-selection.svg"):
        if f"(figures/{key})" not in (ROOT / "STUDIES.md").read_text(encoding="utf8"):
            raise ValueError(key)
    print("Verified Phi reports" if check else "Wrote Phi reports")


if __name__ == "__main__":
    main()

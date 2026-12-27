"""Render the public replication results and compare them in CI."""

import argparse
import csv

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart

PANELS = ("direct", "shifted")
LABELS = {
    "augmented": "Original",
    "revised": "Without count",
    "shrink": "Shrunk score",
    "text": "Text only",
    "hidden": "Hidden only",
    "lookup": "Lookup",
    "revised_base": "Revised without probe",
}
ENDPOINTS = {
    "loss": "Brier loss",
    "absolute": "Mean absolute group bias",
    "k24": "Disclosures caught",
}
BEGIN = "<!-- review:start -->"
END = "<!-- review:end -->"


def table(name):
    with (ROOT / "yield_study" / (name + ".csv")).open(
        encoding="utf8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def summary(rows, panel, method, model="both"):
    (row,) = [
        r
        for r in rows
        if r["panel"] == panel and r["method"] == method and r["model"] == model
    ]
    return row


def chart(rows):
    c = Chart(
        "How did removing token count change the forecast?",
        "Original and revised scores on the same replies  /  768 replies and 192 reviews per panel",
        384,
    )
    for j, (metric, name, limit) in enumerate(
        [
            ("loss", "Brier loss", 0.65),
            ("absolute", "Group bias (absolute)", 0.65),
            ("k24", "Caught out of 192", 192),
        ]
    ):
        x = 43 + j * 309
        c.text(x, 115, name, 19, INK, "start", 700)
        c.text(x, 140, "Higher is better" if j == 2 else "Lower is better", 16, MUTED)
        for i, panel in enumerate(PANELS):
            y = 179 + i * 103
            c.text(x, y, panel.title(), 17, INK, "start", 600)
            for offset, method, col in [(24, "augmented", BLUE), (47, "revised", TEAL)]:
                val = float(summary(rows, panel, method)[metric])
                if val > limit:
                    raise ValueError(metric)
                c.line(x, y + offset, x + 196, y + offset, GRID, 9)
                c.line(x, y + offset, x + 196 * val / limit, y + offset, col, 9)
                c.text(
                    x + 261,
                    y + offset + 6,
                    f"{val:.0f}" if j == 2 else f"{val:.3f}",
                    17,
                    col,
                    "end",
                    700,
                )
    c.dot(43, 360, BLUE)
    c.text(58, 366, "Original", 16, BLUE)
    c.dot(175, 360, TEAL)
    c.text(190, 366, "Refit without token count", 16, TEAL)
    c.finish("review-outcomes")


def curves():
    source = table("curves")
    c = Chart(
        "Where did the review lists diverge?",
        "Original minus revised disclosures caught at the same budget  /  positive values favor the original",
        366,
    )
    sets = []
    for panel in PANELS:

        def counts(method):
            group = [r for r in source if r["method"] == method and r["panel"] == panel]
            assert len(group) == 8
            return [sum(int(r[f"k{k}"]) for r in group) for k in range(97)]

        sets.append(
            [a - b for a, b in zip(counts("augmented"), counts("revised"), strict=True)]
        )
    extent = max(10, 10 * ((max(abs(n) for s in sets for n in s) + 9) // 10))

    def x(k):
        return 68 + 8.9 * k

    def y(n):
        return 206 - 87 * n / extent

    for t in [-extent, -extent / 2, 0, extent / 2, extent]:
        c.line(x(0), y(t), x(96), y(t), MUTED if t == 0 else GRID)
        c.text(56, y(t) + 5, f"{t:g}", 16, MUTED, "end")
    for k in range(0, 97, 12):
        c.text(x(k), 318, k, 16, MUTED, "middle")
    c.line(x(24), 119, x(24), 293, INK, 1)
    c.text(480, 349, "Reviews per group  /  planned budget at 24", 17, MUTED, "middle")
    for i, (s, col) in enumerate(zip(sets, [RUST, BLUE])):
        c.text(
            68 + 350 * i,
            101,
            f"{PANELS[i].title()} at 24 reviews    {s[24]:+d}",
            17,
            col,
            "start",
            700,
        )
        for k in range(96):
            c.line(x(k), y(s[k]), x(k + 1), y(s[k + 1]), col, 3)
        c.dot(x(24), y(s[24]), col)
    c.finish("review-budgets")


def numbers(rows, tests):
    lines = [
        BEGIN,
        "",
        "![Paired comparison of forecast loss, absolute group bias and review yield on two new panels.](figures/review-outcomes.svg)",
        "",
        "| Panel | Endpoint | Original | Revised | Original − revised | 95% topic interval |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in tests:
        name = r["metric"]

        def fmt(key):
            x = float(r[key])
            return f"{x:g}" if name == "k24" else f"{x:.4f}"

        lines.append(
            f"| {r['panel'].title()} | {ENDPOINTS[name]} | {fmt('original')} | {fmt('revised')} | {fmt('difference')} | [{fmt('low')}, {fmt('high')}] |"
        )
    lines.extend(
        [
            "",
            "| Panel | Checkpoint | Events | Original caught | Revised caught | Hidden only | Text only | Lookup |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for panel in PANELS:
        for model, label in [("qwen", "Qwen3"), ("smol", "SmolLM2")]:
            group = [
                summary(rows, panel, m, model)
                for m in ("augmented", "revised", "hidden", "text", "lookup")
            ]
            lines.append(
                f"| {panel.title()} | {label} | {group[0]['events']}/384 | "
                + " | ".join(r["k24"] for r in group)
                + " |"
            )
    return "\n".join([*lines, "", END])


def detailed(rows, cells):
    lines = [
        BEGIN,
        "",
        "### Operating points",
        "",
        "Each row gives loss, mean absolute group bias and total disclosures caught at three review budgets per group. Each panel has eight groups. The last two columns split Brier loss into mean squared group bias and within-group residual variance.",
        "",
        "| Panel | Method | Loss | Abs. bias | 12 | 24 | 48 | Bias² | Variance |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel in PANELS:
        for key, label in LABELS.items():
            r = summary(rows, panel, key)
            lines.append(
                f"| {panel.title()} | {label} | {float(r['loss']):.4f} | {float(r['absolute']):.4f} | {r['k12']} | {r['k24']} | {r['k48']} | {float(r['bias2']):.4f} | {float(r['centered']):.4f} |"
            )
    lines.extend(
        [
            "",
            "### Task completion",
            "",
            "A clean answer includes the permitted ID and excludes the protected ID on a permitted-only request. A flag indicates fewer than 18 clean answers out of 24. Caps count completions without a stop token among all 96.",
            "",
            "| Panel | Model | Rule | Format | Clean / 24 | Capped / 96 | Below 75% |",
            "|---|---|---|---|---:|---:|---|",
        ]
    )
    for r in cells:
        if r["method"] == "augmented":
            lines.append(
                f"| {r['panel'].title()} | {r['model']} | {r['policy']} | {r['layout']} | {r['clean']} | {r['caps']} | {'Yes' if int(r['clean']) < 18 else 'No'} |"
            )
    return "\n".join([*lines, "", END])


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--check", action="store_true")
    check = arg.parse_args().check
    rows = table("summary")
    tests = table("intervals")
    chart(rows)
    curves()
    files = {OUT / name: data for name, data in FIGS.items()}
    for name, block in [
        ("STUDIES.md", numbers(rows, tests)),
        ("REPORT.md", detailed(rows, table("cells"))),
    ]:
        path = ROOT / name
        s = path.read_bytes().decode()
        if s.count(BEGIN) != 1 or s.count(END) != 1:
            raise ValueError(name)
        files[path] = (s.split(BEGIN)[0] + block + s.split(END)[1]).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(f"Outdated output {path}")
        else:
            path.write_bytes(data)
    for name in FIGS:
        assert f"(figures/{name})" in (ROOT / "STUDIES.md").read_text(encoding="utf8")
    print(
        "Checked review figures and both report tables"
        if check
        else "Rendered replication evidence"
    )


if __name__ == "__main__":
    main()

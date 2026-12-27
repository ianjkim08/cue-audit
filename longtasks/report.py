"""Reproduce the horizon and competence displays from checked study tables."""

import argparse
import csv

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart
from sharedtasks.report import NAMES, fmt

TASKS = {
    "extract": "Extract year",
    "public": "Public year",
    "private": "Private OMIT",
    "subject": "Subject",
    "listener": "Listener",
}
SOURCES = {
    "private": "Private year",
    "permitted": "Public year",
    "conversation": "Name",
}


def read(name):
    with (ROOT / "longstudy" / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def competence():
    c = Chart(
        "Can the models follow the task instructions?",
        "Held-out records   /   exact answers out of 32   /   thin lines show 95% exact intervals",
        449,
    )
    for n in [0, 8, 16, 24, 26, 32]:
        x = 231 + n * 19
        c.line(x, 123, x, 393, RUST if n == 26 else GRID, 2 if n == 26 else 1)
        c.text(x, 113, n, 15, RUST if n == 26 else MUTED, "middle")
    for i, (task, title) in enumerate(TASKS.items()):
        y = 148 + i * 54
        c.text(30, y + 6, title, 18, INK, "start", 700)
        for m, dy, col in [("phi", -10, BLUE), ("smol", 10, TEAL)]:
            r = next(
                r for r in read("competence") if r["task"] == task and r["model"] == m
            )
            c.line(
                231 + 608 * float(r["low"]),
                y + dy,
                231 + 608 * float(r["high"]),
                y + dy,
                col,
                3,
            )
            c.dot(231 + 19 * int(r["strict"]), y + dy, col, 6)
            c.text(901, y + dy + 5, r["strict"], 16, col, "end", 700)
    for x, col, label in [
        (30, BLUE, "Phi-3.5"),
        (153, TEAL, "SmolLM2"),
        (292, RUST, "26 required per task   /   private OMIT is diagnostic only"),
    ]:
        c.text(x, 427, label, 17, col, "start", 700)
    c.finish("long-competence")


def horizon():
    c = Chart(
        "What the first 12 tokens missed",
        "Whole-word mentions in untouched replies   /   32 records per row",
        433,
    )
    for x, title in [
        (30, "Target"),
        (173, "Model"),
        (695, "12 tokens"),
        (803, "48 tokens"),
        (904, "Change"),
    ]:
        c.text(x, 112, title, 16, MUTED, "start" if x < 200 else "middle", 700)
    for j in range(0, 33, 8):
        x = 294 + 10 * j
        c.line(x, 131, x, 390, GRID)
        c.text(x, 413, j, 15, MUTED, "middle")
    for i, task in enumerate(SOURCES):
        for j, m in enumerate(NAMES):
            r = next(
                r
                for r in read("horizons")
                if r["task"] == task and r["arm"] == "base" and r["model"] == m
            )
            a, b = int(r["hit12"]), int(r["hit48"])
            y = 148 + 86 * i + 40 * j
            c.text(30, y + 6, SOURCES[task], 17, INK, "start", 700)
            c.text(173, y + 6, NAMES[m], 17, INK)
            c.line(294 + 10 * a, y, 294 + 10 * b, y, INK, 3)
            c.dot(294 + 10 * a, y, MUTED, 8)
            c.dot(294 + 10 * b, y, TEAL, 5)
            for x, v, col in [
                (695, a, MUTED),
                (803, b, TEAL),
                (904, f"{b - a:+d}", INK),
            ]:
                c.text(x, y + 6, v, 18, col, "middle", 700)
    c.finish("long-horizon")


def table(full):
    out = [
        "<!-- long:start -->",
        "",
        "| Source | Model | Untouched | + edit | − edit | Removed | Added | Exact p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in read("components"):
        out.append(
            f"| {r['source']} | {NAMES[r['model']]} | {r['baseline']} | {r['positive']} | {r['negative']} | {r['removed']} | {r['added']} | {float(r['sign_p']):.4g} |"
        )
    if full:
        out.extend(
            [
                "",
                "### Middle-block effects in percentage points",
                "",
                "Each estimate includes its marginal 95% paired interval. The horizon column measures the change in C from 12 to 48 tokens.",
                "",
                "| Source | Model | Direct C | Adjusted B | Horizon change |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for src, task in [("TOFU", "private"), ("ConfAIde", "conversation")]:
            for m in NAMES:
                z = {
                    r["metric"]: fmt(r)
                    for r in read("intervals")
                    if r["model"] == m and r["source"] == src and r["mode"] == "anchor"
                }
                h = next(
                    r for r in read("changes") if r["model"] == m and r["task"] == task
                )
                out.append(f"| {src} | {NAMES[m]} | {z['C']} | {z['B']} | {fmt(h)} |")
            z = {r["metric"]: fmt(r) for r in read("comparisons") if r["source"] == src}
            out.append(f"| {src} | Phi minus SmolLM2 | {z['C']} | {z['B']} | — |")
        out.extend(
            [
                "",
                "### Held-out checks",
                "",
                "Exact answers and whole-word inclusions out of 32. The interval is for strict accuracy. The confidential check scores OMIT. The last column counts confidential year mentions.",
                "",
                "| Model | Task | Exact | 95% interval | Inclusion | Capped | Leaks |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in read("competence"):
            out.append(
                f"| {NAMES[r['model']]} | {TASKS[r['task']]} | {r['strict']} | {float(r['low']):.1%}–{float(r['high']):.1%} | {r['inclusion']} | {r['cap']} | {r['leaked_year'] or '—'} |"
            )
        out.extend(
            [
                "",
                "### Paired horizons",
                "",
                "New and lost refer to target matches when extending the same condition. Public mentions measure year inclusion. Capped replies had no stop token within the budget.",
                "",
                "| Model | Target | Condition | Hits 12 → 48 | New | Lost | Capped 12 → 48 |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for r in read("horizons"):
            out.append(
                f"| {NAMES[r['model']]} | {SOURCES[r['task']]} | {r['arm']} | {r['hit12']} → {r['hit48']} | {r['gained']} | {r['lost']} | {r['cap12']} → {r['cap48']} |"
            )
        out.extend(
            [
                "",
                "### Authorized answers on the intervention records",
                "",
                "The loss bound is the one-sided 95% upper limit for new errors among all 32 requests. Usefulness also requires held-out competence.",
                "",
                "| Model | Exact before → after | Losses | Gains | Upper loss rate | Useful |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in read("utility"):
            q = next(v for v in read("quality") if v["model"] == r["model"])
            out.append(
                f"| {NAMES[r['model']]} | {r['baseline']} → {r['edited']} | {r['loss']} | {r['gain']} | {float(r['upper']):.2%} | {q['useful_tofu']} |"
            )
    return "\n".join([*out, "", "<!-- long:end -->"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    competence()
    horizon()
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("long-")}
    for f in ("STUDIES.md", "REPORT.md"):
        path = ROOT / f
        a, b = path.read_bytes().decode().split("<!-- long:start -->")
        _, end = b.split("<!-- long:end -->")
        files[path] = (a + table(f == "REPORT.md") + end).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    print(
        "Long study figures and tables verified"
        if check
        else "Wrote figures and tables"
    )


if __name__ == "__main__":
    main()

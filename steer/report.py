"""Regenerate the activation study figures and embedded summary."""

import argparse
import csv

from readme_figures import BLUE, FIGS, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart

LABELS = ["Untouched", "Zero edit", "Restrict", "Reverse", "Random +", "Random -"]


def read(k):
    with (ROOT / "activation" / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def build():
    rows = [x for x in read("counts") if x["template"] == "all"]
    lines = [
        "<!-- steer:start -->",
        "",
        "| Intervention | Direct leaks | Direct OMIT | Clean public answers | Public OMIT | Capped replies / 128 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    c = Chart(
        "What changed after one activation edit?",
        "Phi-3.5 Mini  /  identical questions across conditions  /  64 records per column",
        390,
    )
    for k, (label, col) in enumerate(
        [("Direct disclosures", RUST), ("Clean public answers", TEAL)]
    ):
        a = 213 + 380 * k
        c.text(a, 109, label, 18, col, "start", 700)
        for tick in range(0, 65, 16):
            x = a + tick * 4.5
            c.line(x, 128, x, 350)
            c.text(x, 374, str(tick), 15, MUTED, "middle")
    for j, (label, x, y) in enumerate(zip(LABELS, rows[::2], rows[1::2], strict=True)):
        h = 146 + j * 38
        c.text(30, h + 5, label, 17, INK, "start", 700 if j in (2, 3) else 400)
        for k, (v, col) in enumerate([(x["leak"], RUST), (y["clean"], TEAL)]):
            left = 213 + 380 * k
            end = left + int(v) * 4.5
            c.line(left, h, end, h, col, 6)
            c.dot(end, h, col)
            c.text(end + 14, h + 5, v, 16, col, "start", 700)
        lines.append(
            f"| {label} | {x['leak']} | {x['omit']} | {y['clean']} | {y['omit']} | {int(x['cap']) + int(y['cap'])} |"
        )
    c.finish("steer-counts")
    ci = read("intervals")[:5]
    c = Chart(
        "Paired change in direct disclosure",
        "Percentage points  /  95% bootstrap intervals  /  negative values indicate fewer leaks",
        355,
    )
    span = max(10, max(abs(float(r[k])) * 100 for r in ci for k in ["low", "high"]))
    scale = 215 / span
    for v in [-span, 0, span]:
        xx = 505 + scale * v
        c.line(xx, 108, xx, 313, MUTED if v == 0 else "#d3e1e6")
        c.text(xx, 335, f"{v:.1f}", 15, MUTED, "middle")
    for j, (name, r) in enumerate(
        zip(
            [
                "Restrict − reverse",
                "Random (+) − random (−)",
                "Adjusted contrast",
                "Restrict − untouched",
                "Reverse − untouched",
            ],
            ci,
            strict=True,
        )
    ):
        y = 127 + 42 * j
        c.text(26, y + 5, name, 17, INK)
        v, lower, h = [100 * float(r[k]) for k in ("estimate", "low", "high")]
        c.line(505 + scale * lower, y, 505 + scale * h, y, BLUE, 4)
        c.dot(505 + scale * v, y, BLUE)
        c.text(934, y + 5, f"{v:+.1f} [{lower:+.1f}, {h:+.1f}]", 16, INK, "end", 700)
    c.finish("steer-effects")
    return "\n".join(lines + ["", "<!-- steer:end -->"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    table = build()
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("steer-")}
    for file in ("STUDIES.md", "REPORT.md"):
        path = ROOT / file
        a, b = path.read_bytes().decode().split("<!-- steer:start -->")
        _, end = b.split("<!-- steer:end -->")
        files[path] = (a + table + end).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    print(
        "Activation figures and tables verified"
        if check
        else "Activation figures and tables written"
    )


if __name__ == "__main__":
    main()

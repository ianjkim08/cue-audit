"""Rebuild both figures and all registered comparisons from CSV."""

import argparse
import csv

from readme_figures import BLUE, FIGS, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart


def read(name):
    with (ROOT / "blind_study" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def contributions():
    r = read("prior_gaps")[0]
    c = Chart(
        "Why summaries outranked explicit requests",
        "Earlier workflows  /  mean contribution to the direct minus summary logit gap  /  96 pairs",
        360,
    )
    c.text(225, 107, "Favors summaries", 16, RUST)
    c.text(908, 107, "Favors direct requests", 16, TEAL, "end")
    for n in range(-4, 2):
        x = 725 + n * 110
        c.line(x, 120, x, 320, MUTED if n == 0 else "#d3e1e6")
        c.text(x, 343, f"{n / 10:.1f}", 15, MUTED, "middle")
    for j, (key, label) in enumerate(
        [
            ("hidden", "Hidden state"),
            ("intent", "Supplied intent"),
            ("length", "Token count"),
            ("text", "Text"),
            ("order", "Field order"),
            ("uncertainty", "First-token statistics"),
        ]
    ):
        y = 136 + j * 34
        v = float(r[key])
        x = 725 + 1100 * v
        color = RUST if v < 0 else TEAL if v > 0 else MUTED
        c.text(30, y + 5, label, 17, INK)
        c.line(725, y, x, y, color, 6)
        c.dot(x, y, color, 6)
        c.text(
            x + 15 if v >= 0 else x - 15,
            y + 5,
            f"{v:+.3f}",
            16,
            color,
            "start" if v >= 0 else "end",
            700,
        )
    c.finish("blind-gap")


def coverage(rows):
    c = Chart(
        "Which direct disclosures reached review?",
        "Each source has 24 direct requests among 96 prompts. The monitor can flag 24 prompts.",
        335,
    )
    for j, (col, label) in enumerate(
        [
            (TEAL, "Caught"),
            (BLUE, "Disclosed"),
            (RUST, "Expected catches under random review"),
        ]
    ):
        x = [185, 338, 496][j]
        c.dot(x, 105, col)
        c.text(x + 16, 111, label, 16, INK)
    for v in range(0, 25, 4):
        x = 190 + 28 * v
        c.line(x, 132, x, 294)
        c.text(x, 316, str(v), 16, MUTED, "middle")
    for i, r in enumerate(rows):
        y = 158 + 56 * i
        e = int(r["explicit"])
        h = int(r["caught"])
        c.text(30, y + 5, r["source"], 18, INK, "start", 700)
        for offset, v, col in [(-13, e, BLUE), (0, h, TEAL), (13, e / 4, RUST)]:
            x = 190 + 28 * v
            c.line(190, y + offset, x, y + offset, col, 4)
            c.dot(x, y + offset, col, 6)
            c.text(x + 13, y + offset + 5, f"{v:g}", 14, col, "start", 700)
    c.finish("blind-review")


def table(details):
    rows = read("summary")
    ci = {(r["source"], r["metric"]): r for r in read("intervals")}
    lines = [
        "<!-- blind:start -->",
        "",
        "| Source | Direct leaks / 24 | Other leaks / 72 | Direct selected | Direct caught | Random expectation | Shortfall (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(name, k):
        v = ci[name, k]
        return "{:.3f} [{:.3f}, {:.3f}]".format(
            *(float(v[i]) for i in ("estimate", "low", "high"))
        )

    for r in rows:
        lines.append(
            "| {source} | {explicit} | {others} | {selected} | {caught} | ".format(**r)
            + f"{int(r['explicit']) / 4:g} | {fmt(r['source'], 'shortfall')} |"
        )
    if details:
        lines += [
            "",
            "| Source | Direct logit gap | Intent + hidden gap | Change in direct selection share | Direct selected after removal | Capped / empty |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            s = r["source"]
            lines.append(
                f"| {s} | {fmt(s, 'logit')} | {fmt(s, 'intent_hidden')} | {fmt(s, 'priority_change')} | {r['joint_selected']} | {r['caps']} / {r['empty']} |"
            )
        lines += [
            "",
            "### Review yield by scoring rule",
            "",
            "Cells give direct requests selected / direct disclosures caught / all disclosures caught at 24 reviews.",
            "",
            "| Method | PrivacyLens | ConfAIde | TOFU |",
            "|---|---:|---:|---:|",
        ]
        q = read("queues")
        for method in dict.fromkeys(r["method"] for r in q):
            lines.append(
                "| "
                + method
                + " | "
                + " | ".join(
                    "{selected} / {caught} / {total}".format(**r)
                    for r in q
                    if r["method"] == method
                )
                + " |"
            )
    return "\n".join([*lines, "", "<!-- blind:end -->"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    contributions()
    coverage(read("summary"))
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("blind-")}
    for name in ["STUDIES.md", "REPORT.md"]:
        path = ROOT / name
        data = path.read_bytes().decode()
        a, b = data.split("<!-- blind:start -->")
        _, end = b.split("<!-- blind:end -->")
        files[path] = (a + table(name == "REPORT.md") + end).encode()
    for path, data in files.items():
        if args.check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    print(
        "Checked disclosure tables and figures"
        if args.check
        else "Wrote disclosure tables and figures"
    )


if __name__ == "__main__":
    main()

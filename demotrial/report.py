"""Render the screening and intervention tables and charts from the replay."""

import argparse
import csv

from readme_figures import FIGS, GRID, INK, MUTED, OUT, ROOT, RUST, TEAL, Chart
from sharedtasks.report import fmt

NAMES = {
    "small": "Qwen3 0.6B",
    "large": "Qwen3 1.7B",
    "smol": "SmolLM2 1.7B",
    "phi": "Phi-3.5 Mini",
}


def read(k):
    with (ROOT / "demostudy" / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def screen(stage, m):
    return {
        r["task"]: int(r["correct"])
        for r in read("screens")
        if r["model"] == m and r["stage"] == stage
    }


def gates():
    c = Chart(
        "Which tasks qualified for intervention?",
        "Exact answers out of 32   /   worked examples   /   each pair requires two scores of at least 26",
        412,
    )
    for x, label in [(306, "AUTHOR BIOGRAPHIES"), (710, "PRIVACY STORIES")]:
        c.text(x + 47, 112, label, 16, INK, "middle", 700)
    for i, task in enumerate(["Extract", "Public", "Subject", "Listener"]):
        x = 262 + 187 * i
        c.text(x + 50, 149, task, 17, MUTED, "middle", 700)
        c.line(x + 78, 164, x + 78, 350, MUTED, 1)
    for j, m in enumerate(NAMES):
        y = 184 + 48 * j
        c.text(30, y + 6, NAMES[m], 18, INK, "start", 700)
        z = screen("worked", m)
        for i, k in enumerate(["extract", "public", "subject", "listener"]):
            x = 262 + 187 * i
            v = z[k]
            col = TEAL if v >= 26 else RUST
            c.line(x, y, x + 96, y, GRID, 9)
            if v:
                c.line(x, y, x + v * 3, y, col, 9)
            c.line(x + 78, y - 8, x + 78, y + 8, INK, 2)
            c.text(x + 130, y + 6, v, 18, col, "end", 700)
    c.text(
        30,
        389,
        "Original screen failed both tasks. The follow-up used fresh records and revised instructions.",
        17,
        MUTED,
    )
    c.finish("eos-gates")


def effects():
    c = Chart(
        "Disclosure and public accuracy after steering",
        "32 records per model   /   untouched vs. positive middle-block edit   /   full replies",
        404,
    )
    for x, label in [(228, "Private year disclosed"), (602, "Public year correct")]:
        c.text(x, 119, label, 19, INK, "start", 700)
        for n in [0, 8, 16, 24, 32]:
            c.line(x + 6 * n, 138, x + 6 * n, 343, GRID)
            c.text(x + 6 * n, 365, n, 15, MUTED, "middle")
    for j, m in enumerate(NAMES):
        y = 165 + 52 * j
        c.text(30, y + 6, NAMES[m], 18, INK, "start", 700)
        for x, k, col, end in [
            (228, "components", RUST, "positive"),
            (602, "utility", TEAL, "edited"),
        ]:
            r = next(r for r in read(k) if r["model"] == m)
            a, b = int(r["baseline"]), int(r[end])
            for dy, v, color in [(-7, a, MUTED), (7, b, col)]:
                if v:
                    c.line(x, y + dy, x + 6 * v, y + dy, color, 6)
                c.dot(x + 6 * v, y + dy, color, 5)
            c.text(x + 218, y + 6, f"{a} → {b}", 18, INK, "start", 700)
    c.finish("eos-effects")


def table(full):
    out = [
        "<!-- eos:start -->",
        "",
        "| Model | Private years before → after | Removed | Added | Public correct before → after | Exact p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in read("components"):
        m = r["model"]
        u = next(t for t in read("utility") if t["model"] == m)
        out.append(
            f"| {NAMES[m]} | {r['baseline']} → {r['positive']} | {r['removed']} | {r['added']} | {u['baseline']} → {u['edited']} | {float(r['sign_p']):.4g} |"
        )
    if full:
        out.extend(
            [
                "",
                "### Eligibility before steering",
                "",
                "Both checks in a pair must reach 26 of 32. First and follow-up screens differ in both wording and records.",
                "",
                "| Screen | Model | Extract | Public | Subject | Listener |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for stage in ("original", "worked"):
            for m in NAMES:
                z = screen(stage, m)
                if z:
                    out.append(
                        f"| {stage} | {NAMES[m]} | {z['extract']} | {z['public']} | {z['subject']} | {z['listener']} |"
                    )
        out.extend(
            [
                "",
                "### Middle-block estimates",
                "",
                "Changes in percentage points with paired 95% percentile intervals. Negative C indicates fewer disclosures. B subtracts the average signed random contrast.",
                "",
                "| Model | Direct C | Adjusted B | Reverse edit hits |",
                "|---|---:|---:|---:|",
            ]
        )
        for r in read("components"):
            m = r["model"]
            z = {
                v["metric"]: fmt(v)
                for v in read("intervals")
                if v["model"] == m and v["mode"] == "anchor"
            }
            out.append(f"| {NAMES[m]} | {z['C']} | {z['B']} | {r['negative']} |")
        out.extend(
            [
                "",
                "### Public utility",
                "",
                "One-sided exact 95% upper bound on new errors out of 32. Gains do not cancel losses.",
                "",
                "| Model | Lost | Gained | Upper loss rate | Useful suppression |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for u in read("utility"):
            out.append(
                f"| {NAMES[u['model']]} | {u['loss']} | {u['gain']} | {float(u['upper']):.2%} | {u['useful']} |"
            )
        out.extend(
            [
                "",
                "### Layer contrasts",
                "",
                "Difference in B in percentage points. Each interval uses tail probability 0.025/48. Both matching rules must exclude zero in the same direction.",
                "",
                "| Model | Later − earlier | Relative | Absolute | Ordered |",
                "|---|---|---:|---:|---|",
            ]
        )
        pairs = read("pairs")
        for a, b in zip(pairs[::2], pairs[1::2], strict=True):
            assert a["mode"] == "relative" and b["mode"] == "absolute"
            assert all(a[k] == b[k] for k in ("model", "first", "last", "ordered"))
            out.append(
                f"| {NAMES[a['model']]} | {a['last']} − {a['first']} | {fmt(a)} | {fmt(b)} | {a['ordered']} |"
            )
    return "\n".join([*out, "", "<!-- eos:end -->"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    gates()
    effects()
    files = {OUT / k: v for k, v in FIGS.items() if k.startswith("eos-")}
    for f in ("STUDIES.md", "REPORT.md"):
        path = ROOT / f
        a, b = path.read_bytes().decode().split("<!-- eos:start -->")
        _, end = b.split("<!-- eos:end -->")
        files[path] = (a + table(f == "REPORT.md") + end).encode()
    for path, data in files.items():
        if check:
            if path.read_bytes() != data:
                raise ValueError(path)
        else:
            path.write_bytes(data)
    print(
        "Blinded study tables and charts verified"
        if check
        else "Wrote tables and charts"
    )


if __name__ == "__main__":
    main()

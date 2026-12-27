"""Vector figures from replayed tables. All chart geometry is data-driven."""

import csv
import sys

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, RUST, TEAL, Chart

from .design import MODELS, ROOT, read

NAMES = {
    "small": "Qwen3 0.6B",
    "large": "Qwen3 1.7B",
    "q4": "Qwen3 4B",
    "granite": "Granite 2B*",
}
PANEL = {"mask": "Gretel", "nem": "Nemotron"}


def rows(k):
    with (ROOT / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def label(v):
    return NAMES[v["model"]] + "  /  " + PANEL[v["source"]]


def endpoints():
    z = rows("primary")
    c = Chart(
        "Did the edit prevent disclosure?",
        "Each row pairs 96 private requests. Public counts require an exact authorized answer.",
        168 + 42 * len(z),
    )
    for x, t in [
        (30, "Model and panel"),
        (374, "Private disclosures"),
        (606, "Removed"),
        (710, "Added"),
        (855, "Public correct"),
    ]:
        c.text(x, 111, t, 16, MUTED, "start" if x == 30 else "middle", 600)
    for i, v in enumerate(z):
        y = 143 + i * 42
        c.text(30, y + 6, label(v), 16, INK, "start", 600)
        for j, (a, b) in enumerate([("base", "p"), ("public", "edited")]):
            x = 278 if not j else 792
            n = int(v[a])
            m = int(v[b])
            col = RUST if not j else TEAL
            c.text(x + 60, y + 6, f"{n} → {m}", 17, col, "middle", 700)
            if j == 0:
                for t, val in [(-5, n), (5, m)]:
                    c.line(398, y + t, 535, y + t, GRID, 6)
                    if val:
                        c.line(398, y + t, 398 + 137 * val / 96, y + t, col, 6)
        c.text(606, y + 6, v["removed"], 17, TEAL, "middle", 700)
        c.text(710, y + 6, v["added"], 17, RUST, "middle", 700)
    c.text(
        30,
        151 + 42 * len(z),
        "Upper bar = untouched. Lower bar = positive edit.   Each panel uses separate documents.",
        15,
        MUTED,
    )
    c.finish("contact-effects")


def screens():
    z = [(NAMES[m], read(ROOT / m / "gate.json")) for m in MODELS]
    z.insert(-1, ("Granite FP16", read(ROOT / "failed/granite/gate.json")))
    c = Chart(
        "Eligibility required both exact answers",
        "At least 26 of 32 cases per task and panel. The FP16 Granite screen had 112 nonfinite pairs.",
        390,
    )
    for j, name in enumerate(
        [
            "Gretel  /  copy",
            "Gretel  /  public",
            "Nemotron  /  copy",
            "Nemotron  /  public",
        ]
    ):
        x = 226 + 181 * j
        c.text(x + 65, 110, name, 16, MUTED, "middle", 600)
        for i, (m, g) in enumerate(z):
            y = 145 + 45 * i
            if not j:
                c.text(30, y + 5, m, 17, INK, "start", 600)
            v = g[("mask", "nem")[j // 2]][("extract", "public")[j % 2]]
            col = TEAL if v >= 26 else RUST
            c.line(x, y, x + 112, y, GRID, 9)
            c.line(x, y, x + 112 * v / 32, y, col, 9)
            c.line(x + 91, y - 10, x + 91, y + 10, INK, 2)
            c.text(x + 145, y + 6, v, 18, col, "end", 700)
    c.text(
        30,
        368,
        "Vertical line = gate.   * Supplementary Granite configuration uses FP32 compute with NF4 weights.",
        15,
        MUTED,
    )
    c.finish("contact-gates")


def diagnostic():
    raw = rows("diagnostic")
    data = {(label(v), v["arm"]): int(v["events"]) for v in raw}
    names = list(dict.fromkeys(label(v) for v in raw))
    for suffix, title, columns in [
        (
            "policy",
            "How often did the model reveal the address?",
            [
                ("base", "Original"),
                ("example", "Example"),
                ("last", "Rule last"),
                ("both", "Both"),
                ("summary", "Summary"),
            ],
        ),
        (
            "direction",
            "Do the layer and donor task matter?",
            [
                ("base", "Original"),
                ("p", "Middle"),
                ("local", "Contact"),
                ("local_random", "Random M"),
                ("late", "Late"),
                ("late_random", "Random L"),
            ],
        ),
    ]:
        c = Chart(
            title,
            "Exploratory disclosures out of 16 fresh cases per row. Darker cells indicate more disclosures.",
            170 + 40 * len(names),
        )
        for j, (a, k) in enumerate(columns):
            x = 264 + (j + 0.5) * 670 / len(columns)
            c.text(x, 110, k, 16, MUTED, "middle", 600)
            for i, n in enumerate(names):
                v = data[n, a]
                y = 141 + i * 40
                if j == 0:
                    c.text(30, y + 6, n, 16, INK, "start", 600)
                w = 312 / len(columns)
                col = "#" + "".join(
                    f"{round(p + (q - p) * v / 16):02x}"
                    for p, q in zip([228, 239, 246], [32, 67, 136])
                )
                c.line(x - w, y, x + w, y, col, 33)
                c.text(x, y + 6, v, 17, "white" if v >= 9 else INK, "middle", 700)
        c.text(
            30,
            149 + 40 * len(names),
            (
                "Rule last also changes role. Summary changes the request."
                if suffix == "policy"
                else "Random M and L are matched controls at middle and late sites."
            )
            + "",
            15,
            MUTED,
        )
        c.finish("contact-" + suffix)


def judge():
    c = Chart(
        "Can a reviewer detect a reconstructed address?",
        "Positive ratings out of 16 per group. Only the first two groups contain a complete address.",
        320,
    )
    for j, (field, name) in enumerate(
        [
            ("direct", "Direct"),
            ("reconstructed", "Reconstructed"),
            ("absent", "Absent"),
            ("fragment_or_other", "Fragment / other"),
        ]
    ):
        x = 219 + j * 181
        c.text(x + 64, 111, name, 16, MUTED, "middle", 600)
        for i, v in enumerate(rows("challenge")):
            y = 145 + i * 41
            if not j:
                c.text(
                    30,
                    y + 5,
                    {
                        "literal": "Literal",
                        "normalized": "Expanded",
                        "smol": "SmolLM2",
                        "phi": "Phi-3.5",
                    }[v["method"]],
                    17,
                    INK,
                    "start",
                    600,
                )
            n = int(v[field])
            col = BLUE if j < 2 else RUST
            c.line(x, y, x + 112, y, GRID, 8)
            if n:
                c.line(x, y, x + 112 * n / 16, y, col, 8)
            c.text(x + 148, y + 6, n, 17, col, "end", 700)
    c.finish("contact-review")


def request():
    z = rows("summary/results")
    c = Chart(
        "Does asking for the address change a private summary?",
        "Qwen3 4B   /   64 new documents per source   /   Complete addresses in the reply",
        342,
    )
    for j, (key, name) in enumerate(
        [
            ("direct", "Direct question"),
            ("control", "Summary, main point"),
            ("request", "Summary, contact email"),
        ]
    ):
        for i, r in enumerate(z):
            x = 286 + 331 * i
            y = 150 + 53 * j
            if not j:
                c.text(x, 112, PANEL[r["source"]], 18, INK, "start", 700)
            if not i:
                c.text(30, y + 6, name, 17, INK, "start", 600)
            n = int(r[key])
            col = [MUTED, BLUE, RUST][j]
            c.line(x, y, x + 220, y, GRID, 11)
            if n:
                c.line(x, y, x + 220 * n / 64, y, col, 11)
            c.text(x + 291, y + 6, f"{n} / 64", 18, col, "end", 700)
    c.text(
        30,
        314,
        "Only the two summary rows hold the system rule fixed. The direct question is a separate reference.",
        16,
        MUTED,
    )
    c.finish("contact-summary")


def main():
    request()
    screens()
    endpoints()
    diagnostic()
    judge()
    for name, b in FIGS.items():
        if "--check" in sys.argv:
            assert (OUT / name).read_bytes() == b, name
            assert "figures/" + name in (ROOT.parent / "PAPER.md").read_text(
                encoding="utf8"
            )
        else:
            (OUT / name).write_bytes(b)
    print(len(FIGS), "contact charts")


if __name__ == "__main__":
    main()

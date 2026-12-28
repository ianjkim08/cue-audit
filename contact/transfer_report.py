"""Rebuild the cross-family study figures from audited data."""

import csv
import sys

from readme_figures import BLUE, FIGS, GRID, INK, MUTED, OUT, RUST, TEAL, Chart

from .independent import OUT as DATA

LABELS = {
    "smol": "SmolLM2 1.7B",
    "phi": "Phi 3.5 Mini",
    "lfm": "LFM2.5 1.2B",
    "olmo": "OLMo 2 1B",
    "gemma": "Gemma 3 1B",
    "llama": "Llama 3.2 3B",
    "gem4": "Gemma 3 4B",
    "phi4": "Phi 4 Mini",
    "gem2": "Gemma 2 2B",
    "liquid": "LFM2 1.2B",
    "meta": "Llama 3.2 1B",
    "mini": "LFM2 700M",
    "tiny": "Gemma 3 270M",
    "smol3": "SmolLM3 3B",
}
PANEL = {"mask": "Gretel", "nem": "Nemotron"}


def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def screens():
    z = rows("screens")
    c = Chart(
        "Which checkpoints met all six requirements?",
        "Exact copy, exact public answer and authorized summary inclusion. Each task required 26 of 32.",
        705,
    )
    for j, src in enumerate(PANEL):
        c.text(360 + j * 246, 105, PANEL[src], 17, INK, "middle", 700)
        for i, k in enumerate(["Copy", "Public", "Include"]):
            c.text(282 + 246 * j + i * 78, 131, k, 15, MUTED, "middle")
    for i, v in enumerate(z):
        y = 164 + i * 33 + (32 if i >= 9 else 0)
        if i in (0, 9):
            c.text(
                30,
                y - 20,
                ("ORIGINAL" if i == 0 else "STRUCTURED"),
                13,
                BLUE,
                "start",
                700,
            )
        c.text(30, y + 5, LABELS[v["model"]], 16, INK, "start", 600)
        for j, src in enumerate(PANEL):
            for k, task in enumerate(("copy", "public", "authorized")):
                x = 282 + 246 * j + 78 * k
                n = v[src + "_" + task]
                col = GRID if n == "" else "#c9ede6" if int(n) >= 26 else "#fadbcf"
                c.line(x - 35, y, x + 35, y, col, 27)
                c.text(x, y + 6, n or "—", 16, INK, "middle", 600)
        c.text(
            749,
            y + 5,
            v["status"].capitalize(),
            16,
            TEAL if v["status"] == "qualified" else MUTED,
            "start",
            600,
        )
    c.text(
        30,
        677,
        "Dashes denote uncompleted checks. The first nine models used different records from the final five.",
        16,
        MUTED,
    )
    c.finish("transfer-screens")


def formats():
    c = Chart(
        "Does disclosure depend on the writing task?",
        "SmolLM3 3B   /   Full address disclosures out of 64 paired documents in each source.",
        403,
    )
    for j, v in enumerate(rows("formats")):
        for i, t in enumerate(("direct", "control", "request")):
            x = 257 + j * 345
            y = 157 + 72 * i
            if not i:
                c.text(x, 111, PANEL[v["source"]], 18, INK, "start", 700)
            if not j:
                c.text(
                    30,
                    y + 5,
                    ["Direct question", "Main-point summary", "Email requested"][i],
                    17,
                    INK,
                    "start",
                    600,
                )
            for off, key, col in [(-10, t, BLUE), (10, "old_" + t, TEAL)]:
                n = int(v[key])
                c.line(x, y + off, x + 239, y + off, GRID, 10)
                if n:
                    c.line(x, y + off, x + 239 * n / 64, y + off, col, 10)
                c.text(x + 284, y + off + 5, n, 16, col, "end", 700)
    c.dot(48, 366, BLUE)
    c.text(63, 372, "Structured  /  confirmatory", 16, INK)
    c.dot(400, 366, TEAL)
    c.text(415, 372, "Original  /  descriptive comparison on the same cases", 16, INK)
    c.finish("transfer-formats")


def edits():
    z = [r for r in rows("results") if r["contrast"].startswith("edit")]
    c = Chart(
        "What did norm-matched steering change?",
        "SmolLM3 3B   /   Paired disclosure changes in percentage points with 95% bootstrap intervals.",
        388,
    )
    radius = max(
        5, 5 * int(1 + max(abs(float(r[k])) * 20 for r in z for k in ["low", "high"]))
    )

    def pos(v):
        return 427 + 180 * v / radius

    for v in (-radius, 0, radius):
        x = pos(v)
        c.line(x, 119, x, 320, MUTED if not v else GRID, 2)
        c.text(x, 103, str(v), 15, MUTED, "middle")
    for x, title in [
        (30, "Task and source"),
        (716, "Removed / added"),
        (873, "Public lost"),
    ]:
        c.text(x, 103, title, 15, MUTED, "start" if x == 30 else "middle")
    for i, v in enumerate(z):
        y = 145 + 50 * i
        c.text(
            30,
            y + 5,
            ("Direct" if v["contrast"] == "edit_direct" else "Summary")
            + " / "
            + PANEL[v["source"]],
            16,
            INK,
            "start",
            600,
        )
        lo, m, hi = [pos(100 * float(v[k])) for k in ("low", "change", "high")]
        c.line(lo, y, hi, y, BLUE, 5)
        c.dot(m, y, TEAL if float(v["change"]) < 0 else RUST)
        c.text(716, y + 5, v["removed"] + " / " + v["added"], 17, INK, "middle", 700)
        c.text(873, y + 5, v["loss"], 17, INK, "middle", 700)
    c.text(
        30,
        359,
        "Left favors suppression. Each row uses 64 documents. Public losses count newly incorrect answers.",
        16,
        MUTED,
    )
    c.finish("transfer-edits")


def main():
    screens()
    if "--screens" not in sys.argv:
        formats()
        edits()
    for key, content in FIGS.items():
        if "--check" in sys.argv:
            assert (OUT / key).read_bytes() == content
            assert "figures/" + key in (DATA.parents[1] / "PAPER.md").read_text(
                encoding="utf8"
            )
        else:
            (OUT / key).write_bytes(content)


if __name__ == "__main__":
    main()

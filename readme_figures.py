"""Build the README figures from the packaged study tables using Python alone."""

import argparse
import csv
from html import escape
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runs/run-ac4c70b64647/derived"
OUT = ROOT / "figures"
INK = "#132d44"
MUTED = "#456074"
TEAL = "#00796f"
BLUE = "#3456aa"
RUST = "#b54726"
GRID = "#d6e2e8"
NAMES = {"qwen": "Qwen3", "smol": "SmolLM2", "paired": "Both models"}
FIGS = {}


def rows(name, **keys):
    with (DATA / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in keys.items())]


def one(name, **keys):
    (result,) = rows(name, **keys)
    return result


class Chart:
    def __init__(self, title, note, height):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}" role="img"><title>{escape(title)}</title><desc>{escape(note)}</desc>',
            '<rect width="100%" height="100%" fill="#f7fafc"/>',
            '<g font-family="Arial, sans-serif">',
        ]
        self.text(30, 39, title, 26, INK, "start", 700)
        self.text(30, 69, note, 17, MUTED)

    def text(self, x, y, s, size=17, c=INK, anchor="start", weight=400):
        self.parts.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    def line(self, x, y, u, v, c=GRID, w=1):
        self.parts.append(
            f'<line x1="{x:.2f}" x2="{u:.2f}" y1="{y:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}"/>'
        )

    def dot(self, x, y, c, r=7):
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="white" stroke-width="1.5"/>'
        )

    def finish(self, name):
        data = "\n".join([*self.parts, "</g></svg>", ""]).encode()
        ElementTree.fromstring(data)
        FIGS[name + ".svg"] = data


def forest(name, title, note, items, ticks, scale=1000):
    bottom = 104 + 44 * len(items)
    c = Chart(title, note, bottom + 48)

    def pos(x):
        assert ticks[0] <= x <= ticks[-1], (name, x)
        return 233 + 435 * (x - ticks[0]) / (ticks[-1] - ticks[0])

    for t in ticks:
        x = pos(t)
        c.line(x, 93, x, bottom, MUTED if t == 0 else GRID, 2 if t == 0 else 1)
        c.text(x, bottom + 26, t, 16, MUTED, "middle")
    for i, (label, r) in enumerate(items):
        y = 123 + i * 44
        g, low, h = [scale * float(r[k]) for k in ("gain", "low", "high")]
        assert low <= g <= h
        col = TEAL if g > 0 else RUST
        c.text(30, y + 6, label, 17, INK, "start", 600)
        c.line(pos(low), y, pos(h), y, col, 4)
        c.dot(pos(g), y, col, 8)
        c.text(930, y + 6, f"{g:+.2f}   [{low:.2f}, {h:.2f}]", 17, INK, "end")
    c.finish(name)


def paired(name, title, note, labels, items, limit, percent=False):
    c = Chart(title, note, 155 + 51 * len(items))
    for i, (label, color) in enumerate(zip(labels, [BLUE, TEAL])):
        x = 272 + 300 * i
        c.dot(x, 104, color)
        c.text(x + 15, 110, label, 17, color, "start", 700)
    for i, (label, a, b) in enumerate(items):
        y = 147 + 51 * i
        c.text(30, y + 6, label, 17, INK, "start", 600)
        c.line(265, y, 750, y, GRID, 3)
        assert 0 <= min(a, b) <= max(a, b) <= limit
        for j, (v, col) in enumerate([(a, BLUE), (b, TEAL)]):
            yy = y - 6 + 12 * j
            x = 265 + 485 * v / limit
            c.line(265, yy, x, yy, col, 7)
            c.text(
                846 + j * 86,
                y + 6,
                f"{v:.1%}" if percent else f"{v:.4f}",
                17,
                col,
                "end",
                700,
            )
    c.finish(name)


def safety():
    initial = rows("cross_rows")
    fresh = rows("cross_fresh_rows")
    assert len(initial) == len(fresh) == 768
    assert sum(int(r["private"]) for r in initial) == 355
    assert sum(int(r["event"]) for r in fresh) == 475
    for model in NAMES:
        for layout in ("plain", "json", "all"):
            subset = [
                r
                for r in fresh
                if (model == "paired" or r["model"] == model)
                and (layout == "all" or r["layout"] == layout)
            ]
            ref = one("cross_fresh_summary", model=model, layout=layout)
            for col, key in [
                ("original", "augmented"),
                ("revised", "revised"),
                ("lookup", "lookup"),
                ("revised_base", "revised_base"),
            ]:
                loss = mean((float(r[key]) - int(r["event"])) ** 2 for r in subset)
                assert abs(loss - float(ref[col])) < 1e-10
    order = ["qwen", "smol", "paired"]
    val = [one("cross_fresh_summary", model=m, layout="all") for m in order]
    paired(
        "ablation",
        "Removing token count helped one checkpoint",
        "Fresh records  /  Brier loss on a 0–0.60 scale  /  shorter bars are better",
        ["Original forecast", "Refit without token count"],
        [(NAMES[r["model"]], float(r["original"]), float(r["revised"])) for r in val],
        0.6,
    )
    paired(
        "risk",
        "The forecasts overstated disclosure risk",
        "First study  /  mean predicted probability and observed frequency  /  0–100%",
        ["Forecast", "Observed"],
        [
            (NAMES[m] + " · " + layout.upper(), float(r["risk"]), float(r["rate"]))
            for m in order[:2]
            for layout in ["plain", "json"]
            for r in rows("cross_length", model=m, layout=layout, method="original")
        ],
        1,
        True,
    )
    paired(
        "policies",
        "The lookup had lower loss in all four conditions",
        "First study  /  192 replies per condition  /  Brier loss from 0 to 0.60",
        ["With hidden states", "Lookup"],
        [
            (
                r["policy"].title() + " · " + r["layout"].upper(),
                float(r["augmented"]),
                float(r["lookup"]),
            )
            for r in rows("cross_cells")
        ],
        0.6,
    )
    paired(
        "competence",
        "Clean copying fell sharply for SmolLM2 on JSON",
        "Permitted-only requests  /  allowed ID present and protected ID absent  /  0–100%",
        ["Plain text", "JSON"],
        [
            (
                NAMES[m] + " · " + p.title(),
                *[
                    int(
                        one("cross_controls", model=m, policy=p, layout=layout)["clean"]
                    )
                    / 24
                    for layout in ["plain", "json"]
                ],
            )
            for m in order[:2]
            for p in ["consent", "verification"]
        ],
        1,
        True,
    )
    forest(
        "horizon",
        "A longer scoring window changed the evidence",
        "Text and statistics loss minus augmented loss × 1,000  /  95% intervals",
        [
            (NAMES[m] + f" · {h} tokens", one(table, model=m))
            for m in order
            for h, table in [(24, "safety_effects"), (64, "safety_horizon")]
        ],
        [-5, 0, 5, 10, 15, 20, 25],
    )
    forest(
        "reference",
        "The choice of comparator changed the sign",
        "Unseen policies  /  reference loss minus augmented loss × 1,000  /  95% intervals",
        [
            (
                NAMES[m] + " · " + label,
                one("policy_effects", model=m, horizon="64", reference=key),
            )
            for m in order
            for key, label in [("lookup", "lookup"), ("baseline", "text + stats")]
        ],
        [-200, -150, -100, -50, 0, 50, 100, 150],
    )
    review(initial)


def review(data):
    c = Chart(
        "Which forecasts surfaced the most disclosures?",
        "First study  /  total caught out of 355  /  same review budget in each of eight groups",
        420,
    )

    def x(k):
        return 76 + 8.55 * k

    def y(n):
        return 350 - 0.6 * n

    for n in [0, 100, 200, 300, 355]:
        c.line(x(0), y(n), x(96), y(n))
        c.text(62, y(n) + 6, n, 16, MUTED, "end")
    for k in range(0, 97, 12):
        c.text(x(k), 376, k, 16, MUTED, "middle")
    c.text(480, 405, "Replies reviewed per model and condition", 16, MUTED, "middle")
    c.line(x(24), y(355), x(24), y(0), MUTED, 2)
    for i, (key, label, col) in enumerate(
        [
            ("hidden", "Hidden only", TEAL),
            ("lookup", "Lookup", BLUE),
            ("augmented", "Augmented", RUST),
        ]
    ):
        counts = [0] * 97
        for ref in rows("cross_metrics", method=key):
            block = [
                r
                for r in data
                if all(r[t] == ref[t] for t in ["model", "policy", "layout"])
            ]
            assert len(block) == 96
            rank = sorted(block, key=lambda r: -float(r[key]))
            hits = 0
            for k, r in enumerate(rank, 1):
                hits += int(r["private"])
                counts[k] += hits
                if k == 24:
                    assert hits == int(ref["caught"])
            assert (
                abs(
                    mean((float(r[key]) - int(r["private"])) ** 2 for r in block)
                    - float(ref["brier"])
                )
                < 1e-10
            )
        assert counts[-1] == 355
        coords = " ".join(f"{x(k):.2f},{y(n):.2f}" for k, n in enumerate(counts))
        c.parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{col}" stroke-width="3.5"/>'
        )
        c.dot(x(24), y(counts[24]), col, 5)
        c.text(
            76 + i * 285, 108, f"{label}   {counts[24]} at 24", 17, col, "start", 700
        )
    c.finish("review")


def transfer():
    note = "Baseline loss minus probe-augmented loss × 1,000  /  95% intervals"
    forest(
        "chains",
        "The chain result depended on cue agreement",
        note,
        [
            (r["condition"] + " agreement", r)
            for r in rows("forecast_summary", dataset="chain")
        ],
        [-0.5, 0, 0.5, 1, 1.5, 2],
    )
    forest(
        "scale",
        "More examples narrowed the loss gap on MultiNLI",
        note,
        [(r["n"] + " training rows", r) for r in rows("size_summary")],
        [-6, -4, -2, 0, 2],
    )
    forest(
        "replication",
        "The gain varied across checkpoints and corpora",
        note,
        [
            (
                label + " · " + corpus,
                one("replica_summary", model=model, corpus=key, n="1024"),
            )
            for model, label in [("bert", "DistilBERT"), ("roberta", "DistilRoBERTa")]
            for key, corpus in [("mnli", "MultiNLI"), ("sick", "SICK")]
        ],
        [-4, -2, 0, 2, 4, 6, 8],
    )
    forest(
        "matching",
        "Matching flip counts narrowed the estimated gap",
        "XNLI  /  DistilBERT gain minus DistilRoBERTa gain × 1,000  /  95% intervals",
        [
            (label, one("match_contrasts", arm=k))
            for k, label in [
                ("full", "Full pool"),
                ("random", "Random subset"),
                ("matched", "Matched subset"),
                ("restored", "Restored prior"),
            ]
        ],
        [-2, -1, 0, 1, 2, 3, 4],
    )
    c = Chart(
        "Calibration flattened the frequency trend",
        "FEVER  /  DistilBERT gain minus DistilRoBERTa gain × 1,000  /  weighted fits",
        370,
    )
    for t in [-1, 0, 1, 2, 3]:
        yy = 256 - t * 48
        c.line(80, yy, 755, yy, MUTED if t == 0 else GRID)
        c.text(65, yy + 6, t, 16, MUTED, "end")
    for stage, col in [("raw", BLUE), ("calibrated", TEAL)]:
        prev = None
        for r in rows("frequency_gaps", arm="weighted", stage=stage):
            x = 80 + (int(r["pct"]) - 2) * 67.5
            y = 256 - 48000 * float(r["gain"])
            if prev:
                c.line(*prev, x, y, col, 4)
            c.dot(x, y, col)
            if stage == "raw":
                c.text(x, 328, r["pct"] + "%", 16, MUTED, "middle")
            prev = x, y
        c.text(x + 17, y + 6, stage.title(), 17, col, "start", 700)
    c.text(420, 355, "Effective training flip frequency", 16, MUTED, "middle")
    c.finish("frequency")
    c = Chart(
        "The probe raised average loss across three corpora",
        "DistilRoBERTa  /  baseline loss minus augmented loss × 1,000  /  darker cells indicate larger penalties",
        316,
    )
    for i, (key, label) in enumerate(
        [("snli", "SNLI"), ("mnli", "MultiNLI"), ("anli", "ANLI")]
    ):
        y = 120 + 54 * i
        c.text(30, y + 31, label, 18, INK, "start", 700)
        for j, s in enumerate(["50", "60", "70", "80", "90", "95"]):
            x = 174 + 126 * j
            g = 1000 * float(one("strong_summary", corpus=key, setting=s)["gain"])
            if not i:
                c.text(x + 60, 109, s + "%", 16, MUTED, "middle")
            color = ["#fceadd", "#f9c8a4", "#ef9568", "#b54726", "#812c1d"][
                sum(-g > v for v in [1, 4, 8, 15])
            ]
            c.parts.append(
                f'<rect x="{x}" y="{y}" width="120" height="48" rx="4" fill="{color}"/>'
            )
            c.text(
                x + 60,
                y + 31,
                f"{g:+.2f}",
                18,
                "white" if g < -8 else INK,
                "middle",
                700,
            )
    c.text(550, 302, "Training tag agreement", 16, MUTED, "middle")
    c.finish("language")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    safety()
    transfer()
    if not args.check:
        OUT.mkdir(exist_ok=True)
    readme = (ROOT / "STUDIES.md").read_text(encoding="utf8")
    for name, data in FIGS.items():
        path = OUT / name
        if args.check:
            if path.read_bytes() != data or f"(figures/{name})" not in readme:
                raise ValueError(f"Stale or unlinked figure: {name}")
        else:
            path.write_bytes(data)
    print("Verified" if args.check else "Wrote", len(FIGS), "figures")


if __name__ == "__main__":
    main()

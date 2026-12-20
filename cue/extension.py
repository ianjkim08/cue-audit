"""Combine single-presentation forecasts and the independent language pilot."""

import json
from base64 import b64encode
from pathlib import Path

import pandas as pd

from .analysis import interval
from .runner import digest
from .scoring import score


def language_rows():
    rows = []
    for seed in range(4):
        path = Path("language") / ("smoke.json" if not seed else f"seed{seed}.json")
        meta = json.loads(path.read_bytes())
        assert meta["script"] == digest(Path("cue/language.py").read_bytes())
        assert meta["seed"] == seed and meta["premises"] == (500 if seed else 100)
        for mode in ["visible", "clean", "randomized"]:
            v = meta[mode].copy()
            assert v["n"] == meta["counts"][2]
            layers = v.pop("layers")
            rows.append(
                dict(
                    seed=seed,
                    mode=mode,
                    train=meta["counts"][0],
                    calibration=meta["counts"][1],
                    **v,
                    **{f"L{i}": a for i, a in enumerate(layers)},
                )
            )
    return pd.DataFrame(rows)


def sensitivity():
    source = next(Path("forecast").glob("chain-*"))
    key = digest(
        Path("cue/sensitivity.py").read_bytes()
        + (source / "manifest.json").read_bytes()
    )
    data = []
    for seed in range(100, 120):
        meta = json.loads((Path("robustness") / key[:12] / f"{seed}.json").read_bytes())
        assert meta["key"] == key and meta["result"]["seed"] == seed
        data.append(meta["result"])
    return pd.DataFrame(data)


def forest(rows, tree):
    items: list = [
        (f"{r.dataset.title()} {r.condition}", r.gain, r.low, r.high)
        for r in rows.itertuples()
        if r.condition != "masked"
    ]
    items.append(("Chain · trees", *interval(tree.gain)))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 530 300" role="img" aria-label="Brier gain in thousandths, with paired 95% intervals. Tree interval crosses zero."><rect width="530" height="300" fill="#f4f4ee"/><g font-family="system-ui,sans-serif" font-size="15" fill="#17394a">'
    ]
    for i in range(6):
        x = 160 + i * 68
        svg.append(
            f'<path d="M{x} 20v230" stroke="{"#17394a" if not i else "#c5d3d3"}"/><text x="{x}" y="266" text-anchor="middle">{i}</text>'
        )
    for j, (name, mean, lo, hi) in enumerate(items):
        y = 35 + j * 38
        color = "#a0462a" if j == 5 else "#00685d"
        svg.append(
            f'<text x="12" y="{y + 5}">{name}</text><path d="M{160 + 68000 * lo} {y}H{160 + 68000 * hi}" stroke="{color}" stroke-width="3"/><circle cx="{160 + 68000 * mean}" cy="{y}" r="6" fill="{color}"/>'
        )
    return (
        "".join(svg)
        + '<text x="330" y="291" text-anchor="middle">Brier loss reduction × 1,000</text></g></svg>'
    )


def section(emit, table):
    raw, summary, bins = score()
    tree = sensitivity()
    lang = language_rows()
    svg = forest(summary, tree)
    emit("forecast.svg", svg.encode())
    links = []
    for name, frame in [
        ("forecast_seeds", raw),
        ("forecast_summary", summary),
        ("confidence", bins),
        ("tree", tree),
        ("language", lang),
    ]:
        csv = frame.to_csv(index=False, lineterminator="\n").encode()
        emit(name + ".csv", csv)
        links.append(
            f'<a download="{name}.csv" href="data:text/csv;base64,{b64encode(csv).decode()}">{name.replace("_", " ")}</a>'
        )
    r = summary.query("dataset=='chain' and condition=='90%'").iloc[0]
    avg, low, high = interval(tree.gain)
    pilot = lang[lang.seed > 0]
    return f"""<p><b>One presentation gave a small improvement.</b> Across 20 disjoint blocks of nine-entity chains, adding the probe reduced Brier loss from {r.baseline:.6f} to {r.augmented:.6f}. The gain was {r.gain:.6f} [{r.low:.6f}, {r.high:.6f}], below the 0.001 practical reference. It helped in {int(r.wins)} of 20 seeds.</p>
    <h2>Before the tag changes</h2><p>Each forecast used the starting tag, task confidence, prediction agreement with the tag and, for chains, distance. The added feature was the decoder logit signed by the starting tag. Only after every forecast was made did the opposite tag reveal the outcome.</p>
    {svg}<p>Dots give mean reductions in squared probability error. Lines span 95% paired seed bootstrap intervals. Only the 90% chain logistic comparison was primary. The exploratory boosted-tree comparison at 90% gave {avg:.6f} [{low:.6f}, {high:.6f}]. Image examples recur across seeds. The chart scales reductions by 1,000. Tables use original units.</p>
    {table(summary.set_index(["dataset", "condition"])[["seeds", "examples", "flip", "accuracy", "baseline", "augmented", "gain", "wins"]])}
    <details><summary>See the 20 primary seed results</summary>{table(raw.query("dataset=='chain' and condition=='90%'").set_index("seed")[["n", "flip", "baseline", "augmented", "gain", "random", "shuffle"]])}</details>
    <details><summary>Inspect confidence strata</summary><p>Each row averages seed-specific losses. Counts sum over seeds. Upper limits are inclusive.</p>{table(bins.groupby("confidence").agg(examples=("n", "sum"), baseline=("baseline", "mean"), augmented=("augmented", "mean"), gain=("gain", "mean")))}</details>
    <h2>Language pilot</h2><p>Three runs fine-tuned MiniLM on 500 SNLI premises per seed. Each has 90% agreement, fixed-token and exploratory randomized-tag training arms. All get the two varying tokens at evaluation. The clean arm encounters previously unused metadata IDs. Small grouped samples and a new classification head limit interpretation. The separate 100-premise smoke run is excluded below.</p>
    {table(pilot.set_index(["seed", "mode"])[["n", "aligned", "conflict", "balanced", "flip", "shift", "L6"]])}
    <p>The 90% arm followed the tag on every pair. No variation remained for ranking flip risk. L6 is final CLS tag decoding. Balanced is average task accuracy over the two tags. Download CSV files including all layers and the smoke run.</p><p>{" · ".join(links)}</p>
    <h2>Earlier paired study · eight entities</h2><p>These ten-seed results used both tag states for the example score and a distance-only baseline. Their gains are not directly comparable with the single-presentation test above.</p>"""

"""Render the fixed-head learning curve without a network connection."""

from base64 import b64encode

from .size_diagnostics import diagnostic
from .size_results import tables


def chart(summary):
    lo = min(0, summary.low.min())
    hi = max(0.001, summary.high.max())

    def x(v):
        return 80 + 340 * (v - lo) / (hi - lo)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 530 246" role="img" aria-label="Brier gain and paired block bootstrap intervals by forecast training size"><rect width="530" height="246" rx="8" fill="#f1f3ec"/><g font-family="system-ui" font-size="14" fill="#143541"><text x="14" y="24">Fit rows</text><text x="85" y="24">Brier gain × 1,000</text><text x="515" y="24" text-anchor="end">Mean</text>'
    ]
    for val, color in [(0, "#183646"), (0.001, "#197869")]:
        parts.append(
            f'<path stroke="{color}" stroke-dasharray="4 3" d="M{x(val)} 36v162"/><text x="{x(val)}" y="223" text-anchor="middle">{val * 1000:g}</text>'
        )
    for i, row in enumerate(summary.itertuples()):
        y = 57 + 40 * i
        color = "#006358" if row.gain >= 0 else "#ac4930"
        parts.append(
            f'<text x="14" y="{y + 5}">{row.n}</text><path stroke="{color}" stroke-width="3" d="M{x(row.low)} {y}H{x(row.high)}"/><circle cx="{x(row.gain)}" cy="{y}" r="6" fill="{color}"/><text x="515" y="{y + 5}" text-anchor="end">{row.gain * 1000:+.3f}</text>'
        )
    return "".join(parts) + "</g></svg>"


def section(emit, table, root, source):
    data = tables(root, source)
    data.update(diagnostic(root, source))
    counts = data["size_review"].groupby("model").found.sum()
    links = []
    for name, df in data.items():
        csv = df.to_csv(index=False, lineterminator="\n").encode()
        emit(name + ".csv", csv)
        links.append(
            f'<a download="{name}.csv" href="data:text/csv;base64,{b64encode(csv).decode()}">{name.replace("_", " ")}</a>'
        )
    s = data["size_summary"]
    r = s.iloc[-1]
    b = data["size_blocks"].query("n==1024").set_index("seed")
    plot = chart(s)
    emit("size_curve.svg", plot.encode())
    result = "met" if r.success else "missed"
    verdict = "exceeded" if r.gain >= 0.001 else "fell below"
    return f"""<p><b>With eight times as many training examples, the probe {result} the planned improvement criterion.</b> We predicted whether changing one prefix would reverse an entailment decision. For each of 36 fixed classifiers we trained forecasts on SNLI and tested them on fresh MultiNLI premises.</p>
    <p>At 1,024 examples, starting confidence, decision and tag gave Brier loss {r.baseline:.6f}. Adding a hidden-state score gave {r.augmented:.6f}. Lower loss is better. The gain of {r.gain:+.6f} {verdict} the practical reference of 0.001.</p>
    {plot}
    <p>Dots show average reductions in loss. Lines show 95% intervals from resampling whole blocks. Zero indicates a tie. One on this scale is the practical reference. Only the final row was the primary test.</p>
    <p>The probe won {int(r.wins)} of 12 blocks. Its 95% interval was [{r.low:+.6f}, {r.high:+.6f}] with two-sided sign-flip p = {r.p:.4f}. Paired task accuracy was {r.balanced:.2%}. The same 1,728 distinct premises served all four sizes and three agreement rates. Both corpus families appear in checkpoint training.</p>
    {table(s.set_index("n")[["events", "baseline", "augmented", "gain", "anchor_gain", "tree_gain"]])}
    <p>Events gives the mean number of training flips. Anchor adds the frozen model’s starting margin to both forecasts. Tree uses boosted trees. Extra examples came from SNLI train, while the initial 128 came from SNLI test.</p>
    <details><summary>Inspect the 12 primary blocks</summary>{table(b[["events", "flip", "balanced", "baseline", "augmented", "gain", "without"]])}<p>Without shows mean gain after excluding that block.</p></details>
    <details><summary>How useful are the probabilities for review?</summary>
    <p>Exploratory check using 14 reviews per 144 cases. Ranking by the baseline caught {counts["baseline"]} flips. Ranking by the probe forecast caught {counts["augmented"]}. The bands below are right-closed. Compare the average forecast with the observed flip rate.</p>
    {table(data["size_calibration"].set_index(["model", "band"]))}</details>
    <p>Download tables · {" · ".join(links)}</p>
    <h2>Earlier study · 128 examples on the original holdout</h2>"""

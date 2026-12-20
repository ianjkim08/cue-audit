"""Standalone results panel for the competent-encoder sweep."""

from base64 import b64encode

from .analysis import interval
from .pooling import scores
from .runner import dump
from .strong_results import tables


def seed_plot(data):
    def x(v):
        return 377 + 13750 * v

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MultiNLI Brier loss reduction in thousandths, by seed. Points left of zero indicate worse forecasts." viewBox="0 0 530 368"><rect width="530" height="368" rx="8" fill="#f3f4ee"/><g font-family="system-ui,sans-serif" font-size="14" fill="#19394a">',
        '<text x="14" y="26">Seed</text><text x="102" y="26" fill="#9e442c">Worse with probe</text><text x="395" y="26" fill="#006655">Better</text>',
    ]
    for v in [-20, -15, -10, -5, 0, 5]:
        a = x(v / 1000)
        parts.append(
            f'<path d="M{a} 38v270" stroke="{"#17394a" if not v else "#d0d9d3"}"/><text x="{a}" y="330" text-anchor="middle">{v}</text>'
        )
    for i, r in enumerate(data.itertuples()):
        y = 51 + 22 * i
        color = "#a7472f" if r.gain < 0 else "#007064"
        parts.append(
            f'<text x="18" y="{y + 5}">{r.seed}</text><path d="M377 {y}H{x(r.gain)}" stroke="{color}" stroke-width="4"/><circle cx="{x(r.gain)}" cy="{y}" r="4" fill="{color}"/><text x="518" y="{y + 5}" text-anchor="end">{r.gain * 1000:+.2f}</text>'
        )
    return (
        "".join(parts)
        + '<text x="275" y="357" text-anchor="middle">Brier loss reduction × 1,000</text></g></svg>'
    )


def section(emit, table, root):
    data, gate = tables(root)
    data["pool_runs"], data["pool_summary"] = scores(root)
    emit("competence.json", dump(gate))
    raw = data["strong_runs"]
    summary = data["strong_summary"]
    primary = summary[summary.setting == "60–80"].set_index("corpus")
    mn = primary.loc["mnli"]
    blocks = data["strong_blocks"].query("corpus=='mnli'").set_index("seed")
    plot = seed_plot(blocks.reset_index())
    emit("strong_seeds.svg", plot.encode())
    sweep = summary[
        (summary.corpus == "mnli") & (summary.setting != "60–80")
    ].set_index("setting")
    delta = interval(data["strong_mitigation"].query("corpus=='mnli'").flip)
    links = []
    for name, frame in data.items():
        csv = frame.to_csv(index=False, lineterminator="\n").encode()
        emit(name + ".csv", csv)
        if name != "pool_runs":
            links.append(
                f'<a download="{name}.csv" href="data:text/csv;base64,{b64encode(csv).decode()}">{name.replace("_", " ")}</a>'
            )
    show = raw[
        [
            "corpus",
            "seed",
            "rate",
            "n",
            "flips",
            "balanced",
            "decode",
            "baseline",
            "augmented",
            "gain",
            "anchor_gain",
            "tree_gain",
        ]
    ].copy()
    show["corpus"] = show.corpus.str.upper()
    fields = " ".join(
        f'<label>{col} <select data-column="{i + 1}"><option value="">All</option>'
        + "".join(f"<option>{v}</option>" for v in sorted(show[col].unique()))
        + "</select></label>"
        for i, col in enumerate(show.columns[:3])
    )
    return f"""<p><b>The stronger classifier passed its competence check. The probe failed to improve the forecast.</b> On mismatched MultiNLI, adding a decoder of the metadata token changed mean Brier loss from {mn.baseline:.6f} to {mn.augmented:.6f}. Lower loss means a better probability forecast.</p>
    <p>We predict whether swapping one prefix token changes the answer to an entailment question. The baseline already sees the starting tag, decision and confidence. The probe adds one score from the adapted classifier’s hidden layer. We learned both forecasts on SNLI and applied them unchanged to the other corpora.</p>
    <h2>What changed across 12 seeds?</h2>
    {plot}
    <p>Each seed averages 60%, 70% and 80% training agreement. The probe helped in {int(mn.wins)} of 12 blocks. Mean reduction was {mn.gain:+.6f}, with a 95% seed bootstrap interval [{mn.gain_low:+.6f}, {mn.gain_high:+.6f}]. The two-sided sign-flip reference was {mn.p:.3f}. The result misses the preregistered improvement rule. The evidence for harm is less clear than the negative average suggests.</p>
    <details><summary>Inspect seed influence and alternative baselines</summary>{table(blocks[["flip", "balanced", "baseline", "augmented", "gain", "tree_gain", "anchor_gain", "without"]])}<p>Without gives the mean gain after omitting that seed. Anchor gain adds the probe to a forecast that already sees the frozen model’s logit. Tree gain compares boosted trees.</p></details>
    <h2>Independent competence check</h2>
    <p>The untagged DistilRoBERTa model answered {gate["hits"]} of {gate["n"]} binary SNLI questions correctly ({gate["accuracy"]:.2%}, Wilson interval {gate["ci"][0]:.2%} to {gate["ci"][1]:.2%}). All {gate["passes"]} primary heads met the 80% target on the same separate block. Their average accuracy over both tags was {gate["adapted"]:.2%}. This block was excluded from all fitting and final testing.</p>
    <h2>Transfer varied by corpus</h2>
    <p>Each row combines 36 runs on 12 disjoint premise blocks. Each premise recurs at three rates. Balanced means average accuracy across the two tags. Decode measures whether the starting tag can be read from the hidden state. Mismatched MultiNLI (mnli) is primary. The ANLI task score limits what that stress test establishes.</p>
    {table(primary[["pairs", "events", "flip", "balanced", "decode", "prevalence", "baseline", "augmented", "gain"]])}
    <p>Prevalence is the loss from always predicting the training flip frequency. SNLI and MultiNLI were among the checkpoint’s training sources. These evaluation premises are fresh to this project. Prior exposure elsewhere cannot be ruled out.</p>
    <h2>Can training reduce sensitivity?</h2>
    {table(sweep[["flip", "balanced", "aligned", "conflict", "shift", "decode", "gain"]])}
    <p>On MultiNLI, alternating the two tags across training epochs reduced flips by {-delta[0]:.2%} of examples compared with 90% training agreement. Paired accuracy moved from {sweep.loc["90", "balanced"]:.2%} to {sweep.loc["paired", "balanced"]:.2%}. Shift is mean absolute probability movement.</p>
    <details><summary>Explore pooling and stronger regularization</summary><p>The training blocks contained few flips. As an exploratory check, we pooled more SNLI training blocks. We kept all evaluation outcomes separate. Smaller C means stronger regularization. Compare absolute loss as well as gain.</p>{table(data["pool_summary"].query("corpus=='mnli'").set_index(["blocks", "c"]))}</details>
    <h2>Inspect every evaluation</h2>
    <p>Rate gives training agreement in percent. Paired denotes alternating tags. All probabilities and losses in the tables are fractions. The raw CSV files preserve full precision.</p>
    <div id="strongFilters" hidden>{fields}<output aria-live="polite"></output></div>
    <div id="strongRows">{table(show)}</div><p>Download CSV files · {" · ".join(links)}</p>
    <script>(()=>{{const box=document.querySelector('#strongFilters'),inputs=[...box.querySelectorAll('select')],rows=[...document.querySelectorAll('#strongRows tbody tr')];box.hidden=false;const count=()=>{{let n=0;for(const row of rows){{row.hidden=inputs.some(s=>s.value&&s.value!==row.cells[s.dataset.column].textContent);if(!row.hidden)n++}}box.querySelector('output').textContent=n+' rows'}};box.onchange=count;count()}})();</script>
    <h2>Earlier study · MiniLM and two-layer BERT</h2>"""

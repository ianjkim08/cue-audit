"""Offline language sweep section and annotated seed plot."""

from base64 import b64encode

from .language_results import rates, results


def plot(raw):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 330" role="img" aria-label="SNLI flip percentages by training agreement. Dots are seeds, diamonds are means. The 55 percent follow-up is exploratory."><rect width="520" height="330" fill="#f4f4ee"/><g font-family="system-ui,sans-serif" font-size="14" fill="#17394a">'
    ]
    for j in range(5):
        x = 100 + 91 * j
        parts.append(
            f'<path d="M{x} 38v246" stroke="#c5d3d3"/><text x="{x}" y="310" text-anchor="middle">{25 * j}%</text>'
        )
    parts.append(
        '<text x="10" y="23">Training</text><text x="100" y="23" fill="#00685d">● MiniLM</text><text x="220" y="23" fill="#a0462a">● BERT L2</text><text x="370" y="23">◆ Mean</text>'
    )
    for j, r in enumerate(rates("mini")):
        y = 57 + 40 * j
        parts.append(f'<text x="10" y="{y + 4}">{r}%{"*" if r == 55 else ""}</text>')
        for name, color, offset in [("mini", "#00685d", -8), ("tiny", "#a0462a", 8)]:
            v = raw[
                (raw.corpus == "snli") & (raw.rate == r) & (raw.encoder == name)
            ].flip
            if v.empty:
                continue
            a = y + offset
            parts.append(
                f'<path d="M{100 + 364 * v.min()} {a}H{100 + 364 * v.max()}" stroke="{color}" opacity=".45"/>'
            )
            for i, k in enumerate(v):
                parts.append(
                    f'<circle cx="{100 + 364 * k}" cy="{a + 2 * i - 5}" r="2.7" fill="{color}"/>'
                )
            parts.append(
                f'<path d="M{100 + 364 * v.mean()} {a - 6}l6 6 -6 6 -6 -6Z" fill="#17394a" stroke="white"/>'
            )
    return "".join(parts) + "</g></svg>"


def section(emit, table, root):
    raw, summary, blocks = results(root)
    mid = summary[summary.setting == "60–80"].set_index(["encoder", "corpus"])
    primary = mid.loc[("mini", "snli")]
    totals = blocks.groupby(["encoder", "corpus"]).gain.transform("sum")
    blocks["gain_without_seed"] = (totals - blocks.gain) / 5
    focus = blocks.query("encoder=='mini' and corpus=='snli'").set_index("seed")
    influential = focus.gain.idxmax()
    reduced = focus.loc[influential, "gain_without_seed"]
    links = []
    for name, df in [
        ("language_sweep", raw),
        ("language_summary", summary),
        ("language_blocks", blocks),
    ]:
        data = df.to_csv(index=False, lineterminator="\n").encode()
        emit(name + ".csv", data)
        links.append(
            f'<a href="data:text/csv;base64,{b64encode(data).decode()}" download="{name}.csv">{name.replace("_", " ")}</a>'
        )
    svg = plot(raw)
    emit("language_sweep.svg", svg.encode())
    display = raw[
        [
            "encoder",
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
            "baseline_auc",
            "augmented_auc",
        ]
    ].copy()
    display["encoder"] = display.encoder.map({"mini": "MiniLM", "tiny": "BERT L2"})
    display["corpus"] = display.corpus.str.upper()
    selectors = " ".join(
        f'<label>{k} <select data-column="{i + 1}"><option value="">All</option>'
        + "".join(f"<option>{item}</option>" for item in sorted(display[k].unique()))
        + "</select></label>"
        for i, k in enumerate(display.columns[:4])
    )
    return f"""<p>A flip means the classifier changed its answer after we swapped a metadata token while keeping the sentence pair fixed. Can a decoder of that token help predict a flip before the swap?</p>
    <h2>Limited evidence of transfer</h2>
    <p>For MiniLM on SNLI, the mean Brier reduction was <b>{primary.gain:+.6f}</b> with a 95% seed interval [{primary.gain_low:+.6f}, {primary.gain_high:+.6f}]. Adding the probe helped in {int(primary.wins)} of six blocks. Positive values favor the probe. The practical reference was 0.001.</p>
    <p>The primary analysis weights 60%, 70% and 80% agreement equally within each seed. It keeps all 18 runs, including {int(primary.constant_runs)} with no variation in flip outcomes. A forecaster can score well simply by predicting a constant in those runs. Ranking is undefined there.</p>
    <p>The exact two-sided sign-flip reference gives p = {primary.sign_p:.3f}. Removing the largest contribution (seed {influential}) leaves a gain of {reduced:.6f}. Most of the benefit came at 60% agreement. Average paired task accuracy was only {primary.balanced:.2%}. This tests a shortcut in a weak task model.</p>
    {svg}<p>SNLI decision flips across six seeds. Each line spans a seed range. The 55% MiniLM row (*) was added after inspecting early runs. All other settings were fixed before training.</p>
    <h2>Three ways to test transfer</h2>
    <p>For each encoder, the SNLI forecaster learned from separate SNLI premises. We applied it unchanged to MultiNLI (mnli). Chain columns use forecasts learned from nine-entity synthetic data, keeping a language-specific decoder. The task classifier always trained on SNLI. Mini denotes MiniLM and tiny denotes two-layer BERT.</p>
    {table(mid[["constant_runs", "flip", "balanced", "baseline", "augmented", "gain", "chain_base", "chain_probe", "chain_gain", "tree_gain"]])}
    <p>Baseline uses starting confidence, its relation to the tag and the tag itself. Augmented adds one decoder score. Gain is baseline loss minus augmented loss. Tree gain repeats the comparison with boosted trees. Balanced averages task accuracy across both tags.</p>
    <p>The SNLI-trained forecast improved on MultiNLI by {mid.loc[("mini", "mnli"), "gain"]:.6f} for MiniLM. The chain-trained forecast lost accuracy on SNLI when given the probe. The second encoder showed no consistent gain.</p>
    <details><summary>Inspect all six primary contrasts</summary><p>The last column gives the mean gain over the five other blocks.</p>{table(focus[["flip", "baseline", "augmented", "gain", "tree_gain", "chain_gain", "gain_without_seed"]])}</details>
    <h2>Explore the language sweep</h2>
    <p>Each row covers one model evaluated on one corpus. Rate gives target agreement in percent. Decode measures starting-tag accuracy. Each evaluation premise contributes one pair per setting. Blank AUROC values indicate constant outcomes.</p>
    <div id="languageFilters" hidden>{selectors}<output aria-live="polite"></output></div>
    <div id="languageRows">{table(display)}</div><p>Download CSV files · {" · ".join(links)}</p>
    <script>(()=>{{const box=document.querySelector('#languageFilters'),inputs=[...box.querySelectorAll('select')],rows=[...document.querySelectorAll('#languageRows tbody tr')];box.hidden=false;const count=()=>{{let n=0;for(const row of rows){{row.hidden=inputs.some(s=>s.value&&s.value!==row.cells[s.dataset.column].textContent);if(!row.hidden)n++}}box.querySelector('output').textContent=n+' rows'}};box.onchange=count;count()}})();</script>
    <h2>Earlier single-presentation study · nine entities</h2>"""

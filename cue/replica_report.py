"""Display the crossed model and destination comparison."""

from base64 import b64encode

from .replica_results import tables


def forest(s):
    span = max(0.0012, max(abs(s.low)), max(abs(s.high))) * 1.08

    def px(v):
        return 370 + 118 * v / span

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 610 255" role="img" aria-label="Mean reduction in Brier loss and 95 percent seed intervals"><rect width="610" height="255" rx="8" fill="#eff2ec"/><g font-family="system-ui" font-size="15" fill="#153442"><text x="14" y="27">Classifier</text><text x="148" y="27">Corpus</text><text x="256" y="27">Worse</text><text x="439" y="27">Better</text><text x="594" y="27" text-anchor="end">Gain</text><path d="M370 40v161" stroke="#183646" stroke-dasharray="4 3"/>'
    ]
    for i, (_, r) in enumerate(s.iterrows()):
        y = 62 + i * 40
        name = "DistilBERT" if r.model == "bert" else "DistilRoBERTa"
        corpus = "SICK" if r.corpus == "sick" else "MultiNLI"
        color = "#006358" if r.gain >= 0 else "#a7472f"
        parts.append(
            f'<text x="14" y="{y + 5}">{name}</text><text x="148" y="{y + 5}">{corpus}</text><path d="M{px(r.low)} {y}H{px(r.high)}" stroke="{color}" stroke-width="3"/><circle cx="{px(r.gain)}" cy="{y}" r="6" fill="{color}"/><text x="594" y="{y + 5}" text-anchor="end">{r.gain * 1000:+.3f}</text>'
        )
    parts.append(
        f'<text x="252" y="229">−{span * 1000:.2f}</text><text x="370" y="229" text-anchor="middle">0</text><text x="488" y="229" text-anchor="end">+{span * 1000:.2f}</text><text x="14" y="229">Brier gain × 1,000</text></g></svg>'
    )
    return "".join(parts)


def section(emit, table, root, curve):
    data = tables(root, curve)
    links = []
    for name, df in data.items():
        csv = df.to_csv(index=False, lineterminator="\n").encode()
        emit(name + ".csv", csv)
        links.append(
            f'<a download="{name}.csv" href="data:text/csv;base64,{b64encode(csv).decode()}">{name.replace("replica_", "")}</a>'
        )
    s = data["replica_summary"]
    primary = s.query("model=='bert' and corpus=='sick'")
    b = primary.iloc[-1]
    full = s.query("n==1024").sort_values(["model", "corpus"], ascending=[True, False])
    plot = forest(full)
    emit("replica_forest.svg", plot.encode())
    gate = data["replica_gate"].iloc[0]
    flag = "met" if gate.primary_success else "missed"
    cases = data["replica_runs"].query("model=='bert' and corpus=='sick' and n==1024")
    blocks = data["replica_blocks"].query(
        "model=='bert' and corpus=='sick' and n==1024"
    )
    return f"""<p><b>The independent DistilBERT replication {flag} the planned criterion for a useful probe.</b> We forecast whether changing one prefix token would reverse an entailment decision. We fit the forecasts on SNLI and evaluated them on 1,296 fresh SICK pairs. Starting confidence, decision and tag gave Brier loss {b.baseline:.6f}. Adding the hidden-state score gave {b.augmented:.6f}. Lower is better.</p>
    <p>The estimated reduction was {b.gain:+.6f} [{b.low:+.6f}, {b.high:+.6f}]. The probe won {int(b.wins)} of 12 blocks. Two-sided sign-flip p = {b.p:.4f}. The practical reference was 0.001. Each model used the same examples and 1,024 forecast training rows per classifier.</p>
    {plot}
    <p>The first row is primary. The others help separate the effects of changing model and corpus. Lines give 95% block bootstrap intervals. The final row repeats the earlier experiment. Each block averages 60%, 70% and 80% agreement. The trials within a block share premises.</p>
    <h2>Did the new classifier solve the task?</h2>
    <p>Untagged DistilBERT accuracy was {gate.snli:.2%} on the separate SNLI check and {gate.sick:.2%} on binary SICK. After adaptation, paired SICK accuracy was {gate.adapted_sick:.2%}. Recall was {gate.adapted_neg:.2%} for contradiction and {gate.adapted_pos:.2%} for entailment. Both checkpoints had prior MultiNLI training. We cannot exclude earlier exposure to similar captions.</p>
    <details><summary>Compare training sizes on SICK</summary>{table(primary.set_index("n")[["events", "flip", "baseline", "augmented", "gain", "low", "high"]])}<p>Events gives mean training flips per head. Flip gives the evaluation flip rate.</p></details>
    <details><summary>Inspect the 12 primary blocks</summary>{table(blocks.set_index("seed")[["events", "balanced", "flip", "baseline", "augmented", "gain", "without"]])}<p>Without gives mean gain after excluding each block.</p></details>
    <details><summary>Check calibration and review coverage</summary><p>Reviewing the top 11 of 108 per head caught {int(cases.baseline_caught.sum())} of {int(cases.flips.sum())} flips with the confidence model and {int(cases.augmented_caught.sum())} with the probe. This analysis is secondary.</p>{table(data["replica_calibration"].query("model=='bert' and corpus=='sick'").set_index(["method", "band"])[["rows", "flips", "forecast", "actual"]])}</details>
    <details><summary>Why did the loss change?</summary>
    <p>Let a be the baseline forecast, d the probe forecast minus a and y the flip indicator. The reduction in loss is exactly 2(y − a)d − d². The first term rewards moving toward the actual outcome. The second charges for the size of that change. On the primary comparison these terms averaged {b.alignment:+.7f} and {b.cost:.7f} respectively. The difference gives the observed gain. This is descriptive accounting, with no claim about the model’s internal mechanism.</p></details>
    <p>Download replication tables · {" · ".join(links)}</p>
    <h2>Earlier study · increasing forecast training size</h2>"""

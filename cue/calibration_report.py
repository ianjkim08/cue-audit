"""Render the calibration and prevalence comparison."""

from base64 import b64encode

from .calibration_results import tables
from .frequency_checks import diagnostics


def plot(gaps):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 570 310" role="img" aria-label="Difference in probe gains across four training frequencies, before and after calibration, with 95 percent block intervals"><rect width="570" height="310" rx="10" fill="#edf3f0"/><g font-family="system-ui" font-size="14" fill="#183744"><text x="18" y="26">Gap × 1,000</text><text x="226" y="26" fill="#90542b">● Raw</text><text x="338" y="26" fill="#006358">● Calibrated</text>'
    ]

    def y(value):
        return 177 - 22 * value * 1000

    for j in (6, 4, 2, 0, -2):
        h = y(j / 1000)
        parts.append(
            f'<path stroke="{"#344d57" if j == 0 else "#cddbd6"}" d="M48 {h}H548"/><text x="34" y="{h + 4}" text-anchor="end">{j}</text>'
        )
    for stage, color, dx in [("raw", "#a2592e", -10), ("calibrated", "#006358", 10)]:
        points = []
        for i, r in enumerate(
            gaps[gaps.stage == stage].sort_values("pct").itertuples()
        ):
            x = 97 + 132 * i + dx
            points.append(f"{x},{y(r.gain)}")
            parts.append(
                f'<path stroke="{color}" stroke-width="2" opacity=".65" d="M{x} {y(r.low)}V{y(r.high)}"/><circle cx="{x}" cy="{y(r.gain)}" r="5" fill="{color}"/>'
            )
            if dx > 0:
                parts.append(
                    f'<text x="{x - dx}" y="268" text-anchor="middle">{r.pct}%</text>'
                )
        parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
    return (
        "".join(parts)
        + '<text x="285" y="297" text-anchor="middle">Effective training flip frequency</text></g></svg>'
    )


def section(emit, table, root, source):
    data = tables(root, source)
    data["frequency_checks"], err = diagnostics(root)
    links = []
    for name, df in data.items():
        raw = df.to_csv(index=False, lineterminator="\n").encode()
        emit(name + ".csv", raw)
        links.append(
            f'<a download="{name}.csv" href="data:text/csv;base64,{b64encode(raw).decode()}">{name[10:]}</a>'
        )
    w = data["frequency_gaps"].query("arm=='weighted'")
    svg = plot(w)
    emit("frequency_curve.svg", svg.encode())
    effects = data["frequency_effects"]
    r = effects.query("arm=='weighted' and stage=='calibrated'").iloc[0]
    influence = data["frequency_influence"].query(
        "arm=='weighted' and stage=='calibrated'"
    )
    losses = data["frequency_summary"].query("arm=='weighted' and stage=='calibrated'")
    return f"""<p><b>The difference between classifiers grew as training flips became more frequent, but the primary test was inconclusive.</b> A probe reads a hidden state to forecast whether switching one prefix reverses a decision. We compared the probe’s benefit over starting confidence for two classifiers. The gap is DistilBERT’s benefit minus DistilRoBERTa’s.</p>
    <p>Increasing the effective flip frequency from 2% to 12% changed that gap by {r.gain:+.6f} after calibration. The paired 95% interval was [{r.low:+.6f}, {r.high:+.6f}] and the two-sided sign-flip p was {r.p:.3f}. The practical reference was 0.001.</p>
    {svg}
    <p>Dots show the gap at each frequency. Bars show 95% intervals across twelve blocks. The primary test compares the two teal endpoints within blocks. Calibration used 1,536 FEVER articles. Evaluation used 960 different articles. No MultiNLI evaluation cases entered this study.</p>
    <details><summary>Compare absolute losses at each frequency</summary>{table(losses.set_index(["pct", "model"])[["base", "probe", "gain", "predicted", "prevalence"]])}<p>Gain is baseline minus probe Brier loss. Predicted is mean calibrated probe probability. Prevalence is the observed flip rate.</p></details>
    <details><summary>Check task competence</summary>{table(data["frequency_gates"].set_index("model"))}<p>Negative and positive are recall for refuted and supported claims. Constant counts test conditions without flips.</p></details>
    <details><summary>Inspect all primary blocks</summary>{table(influence.set_index("seed")[["bert", "roberta", "effect", "without"]])}<p>Each model column shows the change in gain from 2% to 12%. Without omits the named seed.</p></details>
    <details><summary>Do calibration and sampling choices matter?</summary>{table(effects.set_index(["arm", "stage"])[["gain", "low", "high", "p"]])}<p>Weighted fits keep all SNLI training rows. Counts uses samples of 1,000 with replacement. Repeated rows add no independent examples. In an exploratory check, an unpenalized intercept removed a pure odds shift within {err:.1e} probability units.</p></details>
    <p>Download frequency tables · {" · ".join(links)}</p>
    <h2>Earlier study · shared training rows on English XNLI</h2>"""

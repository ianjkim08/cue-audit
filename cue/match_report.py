"""Render matched frequency results and check the exploratory weighting files."""

from base64 import b64encode
from pathlib import Path

import numpy as np
import pandas as pd

from .match_results import tables
from .replica_results import contrast
from .runner import digest


def weighted(root):
    folder = root / "weighted"
    if (folder / "code.sha256").read_text() != digest(
        Path("cue/match_weight.py").read_bytes()
    ):
        raise ValueError("changed weighting code")
    raw = pd.read_csv(folder / "scores.csv", float_precision="round_trip")
    with np.load(folder / "probabilities.npz", allow_pickle=False) as archive:
        p = archive["p"]
    if p.shape != (216, 128, 2) or len(raw) != 216 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("bad weighted predictions")
    for (s, r), g in raw.groupby(["seed", "rate"]):
        d = pd.read_csv(root / "jobs" / f"{s}-{r}-test.csv.gz")
        for m, v in g.groupby("model"):
            y = d[d.model == m].flip.to_numpy()
            losses = ((p[v.index] - y[None, :, None]) ** 2).mean(axis=1)
            np.testing.assert_allclose(losses, v[["baseline", "augmented"]], atol=1e-12)
            np.testing.assert_allclose(losses[:, 0] - losses[:, 1], v.gain, atol=1e-12)
        if not g.groupby("target").frequency.nunique().eq(1).all():
            raise ValueError("unequal prevalence")
    result = []
    for t in ("lower", "midpoint", "upper"):
        q = raw[raw.target == t]
        d = q.groupby(["seed", "model"]).gain.mean().unstack()
        result.append(
            dict(
                target=t,
                frequency=q.frequency.mean(),
                bert=d.bert.mean(),
                roberta=d.roberta.mean(),
                **contrast(d.bert - d.roberta),
            )
        )
    return pd.DataFrame(result)


def chart(df):
    labels = {
        "matched": "Same rows, equal flips",
        "random": "Random rows",
        "separate": "Separate rows, equal flips",
        "restored": "Original odds restored",
        "full": "All training rows",
    }

    def x(v):
        return 310 + 49000 * v

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 610 294" role="img" aria-label="Difference in probe benefit, in thousandths of Brier loss. Horizontal bars show seed bootstrap intervals"><rect width="610" height="294" rx="10" fill="#eef2ec"/><g font-family="system-ui" font-size="15" fill="#183744"><text x="15" y="26">Training sample</text><text x="235" y="26">Gap × 1,000</text><text x="590" y="26" text-anchor="end">Mean</text><rect x="6" y="40" width="598" height="38" fill="#d7e8e1"/>'
    ]
    for j in range(-1, 5):
        a = x(j / 1000)
        parts.append(
            f'<path d="M{a} 40v204" stroke="{"#183744" if not j else "#c6d4ce"}"/><text x="{a}" y="271" text-anchor="middle">{j}</text>'
        )
    for i, (arm, title) in enumerate(labels.items()):
        y = 59 + 41 * i
        row = df.loc[arm]
        color = "#006358" if not i else "#47647b"
        parts.append(
            f'<text x="15" y="{y + 5}">{title}</text><path stroke="{color}" stroke-width="3" d="M{x(row.low)} {y}H{x(row.high)}"/><circle cx="{x(row.gain)}" cy="{y}" r="6" fill="{color}"/><text x="590" y="{y + 5}" text-anchor="end">{row.gain * 1000:+.3f}</text>'
        )
    return "".join(parts) + "</g></svg>"


def section(emit, table, root, source):
    data = tables(root, source)
    data["match_weighted"] = weighted(root)
    links = []
    for name, frame in data.items():
        csv = frame.to_csv(index=False, lineterminator="\n").encode()
        emit(name + ".csv", csv)
        links.append(
            f'<a download="{name}.csv" href="data:text/csv;base64,{b64encode(csv).decode()}">{name[6:]}</a>'
        )
    c = data["match_contrasts"].set_index("arm")
    m = c.loc["matched"]
    plot = chart(c)
    emit("match_gap.svg", plot.encode())
    summary = data["match_summary"]
    rows = summary.query("arm=='matched'").set_index("model")
    change = c.loc["matched_minus_random"]
    return f"""<p><b>Matching training flips left a small, uncertain difference between the classifiers.</b> We asked whether a hidden-state probe helps predict a decision reversal more for DistilBERT than for DistilRoBERTa. On 1,536 fresh English XNLI pairs, the estimated gap was {m.gain:+.6f} [{m.low:+.6f}, {m.high:+.6f}], with a two-sided sign-flip p of {m.p:.3f}.</p>
    <p>Both forecasts used the same 768 training examples and exactly the same number of flips per matched fit. Neither model improved on average when the probe was added. A positive gap means DistilBERT had the more favorable change in loss.</p>
    {plot}
    <p>The highlighted row is primary. Dots show differences in Brier gain and bars show 95% intervals across 12 blocks. Zero means identical gains. We averaged ten draws and three training agreement rates within each block.</p>
    {table(rows[["events", "baseline", "augmented", "gain", "low", "high"]])}
    <p>Events gives the mean number of training flips. Gain subtracts the probe loss from baseline loss. The matched gap minus the random-sample gap was {change.gain:+.6f} [{change.low:+.6f}, {change.high:+.6f}]. We cannot establish that matching caused the reduction.</p>
    <details><summary>Inspect the 12 paired blocks</summary>{table(data["match_blocks"].query("arm=='matched'").set_index("seed")[["bert", "roberta", "gap", "without"]])}<p>Without gives the gap after excluding that block.</p></details>
    <details><summary>Check destination competence and calibration</summary>{table(data["match_gates"].set_index("model"))}<p>Negative and positive are contradiction and entailment recalls. Restoring the training odds changes the probabilities while preserving each forecast’s ranking. This is a sensitivity check. The matched rows depend on outcomes from both models.</p>{table(summary.set_index(["arm", "model"])[["events", "forecast", "baseline", "augmented", "gain"]])}</details>
    <details><summary>Keep all rows and vary the common flip frequency</summary><p>This exploratory analysis weights flips and non-flips separately to reach the lower, midpoint or upper frequency of each training pair. The gain column is the difference between models.</p>{table(data["match_weighted"].set_index("target"))}</details>
    <p>Download tables · {" · ".join(links)}</p>
    <h2>Earlier study · independent classifier on SICK</h2>"""

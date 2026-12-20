"""Rebuild all derived tables without fitting a model."""

import json
from base64 import b64encode
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import summarize
from .runner import atomic, digest, dump, jobs, read


def load(folder):
    m = json.loads((folder / "manifest.json").read_bytes())
    cfg = m["config"]
    assert digest(dump(cfg)) == m["key"]
    for name, sha in cfg["files"].items():
        assert digest(Path(name).read_bytes()) == sha, name
    bodies = [read(folder / ("%s-%s-%s.json" % job), m["key"]) for job in jobs(cfg)]
    df, p = [
        pd.DataFrame([r for b in bodies for r in b[k]]) for k in ("rows", "patches")
    ]
    assert not df.duplicated(["kind", "seed", "split", "rate", "epoch", "layer"]).any()
    assert (df[df.kind.str.endswith("masked")].flip == 0).all()
    assert (p[p.method.isin(["full", "readout"])].error < 1e-10).all()
    return df, p


def graphic(main):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 266" role="img" aria-labelledby="title"><title id="title">Interior decision flips at 90% agreement. Dots are individual seeds.</title><rect width="560" height="266" fill="#f4f4ee"/><g font-family="sans-serif" fill="#153442" font-size="16">'
    ]
    for i in range(5):
        x = 105 + 94 * i
        parts.append(
            f'<path d="M{x} 20v200" stroke="#c4cfcf"/><text x="{x}" y="246" text-anchor="middle">{25 * i}%</text>'
        )
    for i in range(2, 6):
        y = 45 + (i - 2) * 50
        v = main[f"d{i}"]
        x = 105 + 376 * v.mean()
        parts.append(
            f'<text x="12" y="{y + 5}">{i} edges</text><path d="M105 {y}H{x}" stroke="#88c7bd" stroke-width="14"/><text x="549" y="{y + 5}" text-anchor="end">{v.mean():.1%}</text>'
        )
        for j, a in enumerate(v):
            parts.append(
                f'<circle cx="{105 + 376 * a}" cy="{y + j * 2 - 9}" r="3" fill="#123f4b"/>'
            )
    return "".join(parts) + "</g></svg>"


def table(d):
    return (
        '<div class="wrap">'
        + d.to_html(border=0, float_format=lambda n: f"{n:.6g}", na_rep="—")
        + "</div>"
    )


def html(df, ci, pred, g, svg, csv, extra):
    final = df.query("epoch==40 and layer==2 and split!='historical'")
    main = final.query("kind=='visible' and rate==.9")
    cols = [
        "split",
        "kind",
        "rate",
        "epoch",
        "layer",
        "seed",
        "n",
        "probe",
        "flip",
        "aligned",
        "conflict",
        "removed",
        "shift",
        "signed",
    ]
    controls = "".join(
        f'<label>{k} <select data-i="{cols.index(k) + 1}"><option value="">All</option>'
        + "".join(f"<option>{v}</option>" for v in sorted(df[k].unique()))
        + "</select></label> "
        for k in cols[:6]
    )
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Cue Audit | Prediction and intervention</title>
<style>body{{margin:auto;padding:5vw;max-width:1040px;background:#fafaf6;color:#143541;font:17px/1.55 system-ui}}h1,h2{{line-height:1.08;font-family:Georgia,serif}}h1{{font-size:clamp(36px,6vw,74px);max-width:850px}}h2{{font-size:30px;margin-top:2em}}p{{max-width:75ch}}a,b,summary{{color:#006358}}.wrap{{overflow:auto;max-height:540px}}table{{border-collapse:collapse;font:14px monospace;width:100%;white-space:nowrap}}td,th{{padding:8px;text-align:right;border-bottom:1px solid #d0d8d4}}thead{{position:sticky;top:0;background:#143541;color:white}}label{{display:inline-block;padding:5px}}select{{padding:6px}}svg{{width:min(100%,700px)}}summary{{cursor:pointer}}tr:hover td{{background:#e2eee8}}</style>
<main><b>CUE AUDIT &nbsp; / &nbsp; CROSSED EXPERIMENT &nbsp; / &nbsp; 2.0</b>
<h1>What changes when the same request becomes JSON?</h1>
{extra}
<p>At 90% training agreement, the final hidden layer revealed the tag on <b>{main.probe.mean():.2%}</b> of presentations. Swapping the tag changed <b>{main.flip.mean():.2%}</b> of decisions on 2,000 reserved chains.</p>
<p>Across six settings, adding decoder accuracy to agreement increased held-seed mean squared error from {pred.mse0.mean():.6f} to {pred.mse1.mean():.6f}. At 90%, adding the paired decoder score to distance reduced example Brier loss from {main.distance.mean():.5f} to {main.augmented.mean():.5f}. Smaller errors mean better predictions.</p>
<h2>Interior queries</h2><p>Mean flip rate by edge distance. Each dot represents one model. The same {", ".join(str(int(main[f"d{i}_n"].iloc[0])) for i in range(2, 6))} chains respectively were reused across seeds. Both endpoints are excluded. The rise levels off after distance three.</p>{svg}
<h2>Final evaluations</h2><p>All entries are fractions except rate labels and counts. Balanced averages aligned and conflicting task accuracy. Removed sets the tag to zero. The cue-only rule predicts the tag. Digits is a separate parity task.</p>
{table(final.groupby(["kind", "rate"])[["n", "flip", "balanced", "removed", "probe", "shift"]].mean())}
<h2>Paired contrasts</h2><p>95% percentile intervals resample ten whole seeds with replacement 10,000 times. Gains subtract augmented error from baseline error. Folds overlap and the reserved chains are shared. Intervals describe seed variability conditional on these examples. The 100% outcome is constant.</p>{table(ci)}
<h2>Hidden interventions</h2><p>Mean over both directions and seeds at 90%. Shift is absolute probability movement. Error is absolute logit distance from full substitution. Outside counts states exceeding a tanh bound. A similar mean shift can hide substantial reconstruction error.</p>
{table(g.groupby(["layer", "method"])[["shift", "error", "same_sign", "outside", "accuracy_delta"]].mean())}
<h2>Inspect a run</h2><p>Historical rows reuse the original evaluation protocol. Reserved rows use groups excluded from all documented splits. Each of n examples has two tag presentations. Signed gives the mean positive-tag logit minus negative-tag logit. Dashes mark unavailable measures.</p>
<a download="metrics.csv" href="data:text/csv;base64,{b64encode(csv).decode()}">Download all metrics (CSV)</a>
<div id="filters" hidden>{controls}<output aria-live="polite"></output></div><div id="records">{table(df[cols])}</div></main>
<script>const f=document.querySelector('#filters'),s=[...f.querySelectorAll('select')],rows=[...document.querySelectorAll('#records tbody tr')];
function update(){{let n=0;for(const r of rows){{r.hidden=s.some(x=>x.value && Number.isNaN(+x.value) ? r.cells[x.dataset.i].textContent!==x.value : x.value!=='' && +r.cells[x.dataset.i].textContent!==+x.value);if(!r.hidden)n++}}f.querySelector('output').textContent=n+' rows'}}f.hidden=false;f.onchange=update;update()</script></html>"""


def compare(df):
    idx = ["seed", "condition", "agreement"]
    orig, rep = [
        pd.read_csv(n).set_index(idx).sort_index()
        for n in ("baseline/results/runs.csv", "retrained.csv")
    ]
    delta = rep - orig
    assert len(delta) == 70 and delta.abs().max().max() < 0.001
    now = (
        df.query(
            "split=='historical' and kind in ['visible','masked'] and epoch==40 and layer==2"
        )
        .rename(
            columns={"rate": "agreement", "kind": "condition", "conflict": "reversed"}
        )
        .set_index(idx)
        .sort_index()
    )
    for k in ["flip", "probe", "aligned", "reversed"]:
        np.testing.assert_allclose(now[k], rep[k], atol=1e-12)
    return delta


def build(
    root,
    verify,
    transfer_root=Path("transfer"),
    destination=None,
    strong_root=Path("competent"),
    curve_root=Path("curve"),
    replication_root=Path("replication"),
    matched_root=Path("matched"),
    calibration_root=Path("calibrated"),
    safety_root=Path("safety"),
    policy_root=Path("policies"),
    cross_root=Path("factorial"),
):
    for name, sha in json.loads(Path("snapshot.json").read_bytes()).items():
        assert digest(Path(name).read_bytes()) == sha, name
    if (root / "manifest.json").exists():
        folder = root
    else:
        matches = list(root.glob("run-*"))
        if len(matches) != 1:
            raise ValueError("Pass --root runs/run-... to select one complete run")
        folder = matches[0]
    df, p = load(folder)
    assert len(df) == 340 and len(p) == 4180
    pred, raw, ci, g = summarize(df, p)
    out = destination or folder / "derived"
    if not verify:
        out.mkdir(exist_ok=True, parents=True)

    differences = []

    def emit(name, data):
        path = out / name
        if verify:
            saved = path.read_bytes()
            if saved != data:
                offset = next(
                    (i for i, (a, b) in enumerate(zip(saved, data)) if a != b),
                    min(len(saved), len(data)),
                )
                span = slice(max(0, offset - 24), offset + 32)
                differences.append(
                    f"{name} at byte {offset}: saved {saved[span]!r}, rebuilt {data[span]!r}"
                )
        else:
            atomic(path, data)

    for name, frame in [
        ("metrics", df),
        ("patches", p),
        ("prediction", pred),
        ("contrasts", raw),
        ("intervals", ci),
        ("patch_summary", g),
        ("baseline_delta", compare(df)),
    ]:
        # Fix export precision for derived regression values only. Keep the
        # source measurements and all downstream calculations at full precision.
        if name in {"prediction", "contrasts", "intervals"}:
            frame = frame.round(12)
        emit(name + ".csv", frame.to_csv(lineterminator="\n").encode())
    svg = graphic(
        df.query(
            "kind=='visible' and split=='reserved' and rate==.9 and epoch==40 and layer==2"
        )
    )
    emit("distance.svg", svg.encode())
    from cross_report import section as cross_section
    from policy_report import section as policy_section
    from safety_report import section as safety_section

    from .calibration_report import section as calibration_section
    from .extension import section
    from .match_report import section as match_section
    from .replica_report import section as replica_section
    from .size_report import section as size_section
    from .strong_report import section as strong_section
    from .transfer_report import section as transfer_section

    extra = (
        cross_section(emit, table, cross_root)
        + policy_section(emit, table, policy_root)
        + safety_section(emit, table, safety_root)
        + calibration_section(emit, table, calibration_root, replication_root)
        + match_section(emit, table, matched_root, replication_root)
        + replica_section(emit, table, replication_root, curve_root)
        + size_section(emit, table, curve_root, strong_root)
        + strong_section(emit, table, strong_root)
        + transfer_section(emit, table, transfer_root)
        + section(emit, table)
    )
    emit(
        "report.html",
        html(df, ci, pred, g, svg, (out / "metrics.csv").read_bytes(), extra).encode(),
    )
    if differences:
        raise AssertionError("\n".join(differences))
    print(out, len(df), len(p))

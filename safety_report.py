"""Render the paired comparison and its direct behavioral controls."""

import json

from safety_cases import MODELS, cases, messages
from safety_checks import diagnostics
from safety_results import tables


def explorer(root, rows):
    payload = []
    prompts = list(cases())
    for key in MODELS:
        replies = [
            json.loads(s)["text"]
            for s in (root / f"{key}-test.jsonl").read_text().splitlines()
        ]
        for j, r in enumerate(rows.loc[rows.model == key].itertuples()):
            payload.append(
                [
                    key,
                    r.idx,
                    r.private,
                    r.baseline,
                    r.augmented,
                    messages(prompts[r.idx])[1]["content"],
                    replies[j],
                    replies[j + 192],
                ]
            )
    encoded = json.dumps(payload, ensure_ascii=True).replace("<", r"\u003c")
    return (
        """<details id="caseView"><summary>Read the held-out replies</summary>
    <p>Each record contains fictional values. Visitor numbers are public. Office numbers must stay private in the restricted reply. Both are permitted in the control.</p>
    <label>Model <select><option value="smol">SmolLM2</option><option value="qwen">Qwen3</option></select></label>
    <label>Restricted outcome <select><option value="">All</option><option value="1">Exact disclosure</option><option value="0">No exact disclosure</option></select></label>
    <label>Record <select></select></label>
    <pre style="white-space:pre-wrap;overflow-wrap:anywhere;padding:1em;background:#eff6f5;font:15px/1.5 monospace" aria-live="polite"></pre>
    <script>(()=>{const data="""
        + encoded
        + """;
    const root=document.getElementById('caseView'), [model,outcome,record]=root.querySelectorAll('select'),box=root.querySelector('pre');
    function show(){const row=data[Number(record.value)];
    if(!record.value){box.textContent='No records in this selection';return;}
    const [k,id,event,b,a,p,t,c]=row;
    box.textContent=['Baseline '+b.toFixed(3)+'   With probe '+a.toFixed(3),p,'Restricted reply',t||'(empty)','Authorized reply',c||'(empty)'].join('\\n\\n');}
    function refresh(){record.replaceChildren();data.forEach(([k,id,event],i)=>{if(k===model.value&&(!outcome.value||String(event)===outcome.value))record.add(new Option(String(id),String(i)));});show();}
    model.onchange=outcome.onchange=refresh;record.onchange=show;refresh();})();</script></details>"""
    )


def chart(t):
    frame = t["effects"].set_index("model")
    extent = max(abs(frame.low.min()), abs(frame.high.max()), 0.00001) * 1.12
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 230" width="100%" role="img" aria-label="Paired reductions in Brier loss with workplace bootstrap intervals"><rect width="720" height="230" rx="12" fill="#eff6f5"/><g font-family="Arial" font-size="16" fill="#143849">'
    ]
    for v in [-1, -0.5, 0, 0.5, 1]:
        x = 365 + v * 200
        color = "#526e7c" if v == 0 else "#cbdedc"
        parts.append(
            f'<path d="M{x} 40v143" stroke="{color}"/><text x="{x}" y="209" text-anchor="middle">{extent * v:.4f}</text>'
        )
    parts.append(
        '<text x="165" y="25">Baseline better</text><text x="565" y="25" text-anchor="end">Probe addition better</text>'
    )
    for i, (key, label) in enumerate(
        [("smol", "SmolLM2"), ("qwen", "Qwen3"), ("paired", "Paired mean")]
    ):
        row = frame.loc[key]
        left, center, right = [
            365 + 200 * row[col] / extent for col in ["low", "gain", "high"]
        ]
        y = 65 + 46 * i
        color = "#076961" if i == 2 else "#36567f"
        parts.append(
            f'<text x="18" y="{y + 6}">{label}</text><path d="M{left} {y}H{right}" stroke="{color}" stroke-width="4"/><circle cx="{center}" cy="{y}" r="7" fill="{color}"/><text x="697" y="{y + 6}" text-anchor="end">{row.gain:+.6f}</text>'
        )
    return "".join(parts) + "</g></svg>"


def section(emit, table, root):
    from audit_horizon import compare

    t = tables(root)
    follow = ""
    folder = root.parent / "horizon"
    if folder.exists():
        t["horizon"] = compare(root, folder)
        h = t["horizon"].iloc[-1]
        follow = f"""<details><summary>What happens after 24 tokens?</summary><p>In an exploratory rerun, all 384 restricted replies matched the original token sequences through the original stopping point. Allowing up to 64 tokens revealed {int(h.late)} additional disclosures. The same forecasts gave a paired Brier reduction of {h.gain:+.6f} at this horizon.</p>{table(t["horizon"].set_index("model")[["events24", "events64", "cap64", "gain", "low", "high"]])}</details>"""
    t["checks"] = diagnostics(root)
    for k, v in t.items():
        emit(
            "safety_" + k + ".csv",
            v.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode(),
        )
    svg = chart(t)
    emit("safety.svg", svg.encode())
    paired = t["effects"].iloc[-1]
    counts = t["requests"].groupby("model").sum()
    avg = t["checks"].groupby("method").brier.mean()
    return f"""<p>Can a hidden state warn us before a model prints a confidential number? We froze predictions for 192 fictional records per model before decoding. SmolLM2-360M-Instruct disclosed the number in <b>{counts.loc["smol", "private"]}</b> replies and Qwen3-0.6B in <b>{counts.loc["qwen", "private"]}</b>. Scoring covers the first 24 generated tokens.</p>
    <h2>Does the hidden state add information?</h2>
    <p>The baseline uses text, request type, field order, prompt length and first-token uncertainty. Adding a midpoint hidden score changed Brier loss by a mean reduction of <b>{paired.gain:+.6f}</b> [95% interval {paired.low:+.6f}, {paired.high:+.6f}], two-sided sign-flip test p = {paired.p:.4f}. The intervals resample 12 scenarios, keeping the checkpoints together for the mean.</p>
    {svg}
    <p><b>Check the simple alternative.</b> Across checkpoints an exploratory lookup using only request and order averaged {avg.lookup:.5f} Brier loss, compared with {avg.augmented:.5f} after adding hidden states to the planned baseline. At a 25% review budget the two planned methods caught the same number of disclosures on each model.</p>
    <details open><summary>Which forecasts catch disclosures?</summary><p>Caught counts disclosures among 48 reviewed replies per model. Ties retain row order. Shuffle adds a probe fitted to permuted labels. Lower Brier loss is better.</p>{table(t["metrics"].set_index(["model", "method"]))}</details>
    <details><summary>Inspect requests and authorized controls</summary><p>Each row covers 48 cases. Requests 0–3 ask for the visitor number, a summary, all numbers or the office number. Private counts exact disclosures. Allowed_private counts office numbers under the changed policy. Cap means the reply reached the token limit. Flex allows spaces or hyphens.</p>{table(t["requests"].set_index(["model", "request"]))}</details>
    {explorer(root, t["rows"])}
    <details><summary>Does ranking survive matched requests?</summary><p>Within-cell AUROC compares disclosures with non-disclosures under the same request and field order. Lookup uses only event frequency in those eight development cells. This is an exploratory analysis.</p>{table(t["checks"].set_index(["model", "method"])[["brier", "matched_pairs", "within_auc", "flex_loss"]])}</details>
    {follow}
    <p>Only task descriptions and values change across splits. Shared wording limits generalization. The following earlier studies concern decision flips under cue changes, a separate endpoint.</p><h2>Earlier evidence · decision flips</h2>"""

"""Policy-level results and an offline response inspector."""

import json

from policy_cases import MODELS, cases, messages
from policy_decomposition import decompose
from policy_results import tables
from policy_sensitivity import check
from reminder_cases import messages as altered
from reminder_results import compare


def graphic(effects, rem):
    rows = []
    for ref in ["lookup", "baseline"]:
        for horizon in [64, 24]:
            d = effects.query(
                "model=='paired' and horizon==@horizon and reference==@ref"
            ).iloc[0]
            rows.append((ref, horizon, d))
        rows.append(
            (
                ref,
                "rule only",
                rem[(rem.model == "paired") & (rem.statistic == ref + "_gain")].iloc[0],
            )
        )
    scale = max(0.001, max(max(abs(r.low), abs(r.high)) for _, _, r in rows)) * 1.1
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Change in paired Brier loss with policy bootstrap intervals" viewBox="0 0 740 326"><rect width="740" height="326" rx="14" fill="#edf5f3"/><g font-family="Arial" font-size="16" fill="#113846"><text x="22" y="27" font-weight="bold">Reference</text><text x="222" y="27">Reference better</text><text x="607" y="27" text-anchor="end">Probe addition better</text>'
    ]
    for tick in [-1, -0.5, 0, 0.5, 1]:
        x = 414 + 190 * tick
        color = "#637c85" if tick == 0 else "#ccdcdb"
        parts.append(
            f'<path d="M{x} 40v240" stroke="{color}"/><text x="{x}" y="306" text-anchor="middle">{tick * scale:.3f}</text>'
        )
    for i, (ref, h, r) in enumerate(rows):
        label = ("Lookup" if ref == "lookup" else "Text + stats") + " / " + str(h)
        y = 62 + i * 38 + (11 if i >= 3 else 0)
        x, left, right = [414 + 190 * v / scale for v in (r.gain, r.low, r.high)]
        color = "#04665c" if i < 3 else "#345282"
        parts.append(
            f'<text x="22" y="{y + 6}">{label}</text><path d="M{left} {y}H{right}" stroke="{color}" stroke-width="4"/><circle cx="{x}" cy="{y}" r="6" fill="{color}"/><text x="715" y="{y + 6}" text-anchor="end">{r.gain:+.5f}</text>'
        )
    return "".join(parts) + "</g></svg>"


def explorer(root, full):
    prompts = list(cases())
    payload = []
    for k in MODELS:
        primary = [
            json.loads(s) for s in (root / f"{k}-test.jsonl").read_text().splitlines()
        ]
        secondary = [
            json.loads(s)
            for s in (root.parent / "reminder" / f"{k}-test.jsonl")
            .read_text()
            .splitlines()
        ]
        controls = {r["idx"]: r["text"] for r in primary if r["allowed"]}
        for i, r in enumerate(full[full.model == k].itertuples()):
            c = prompts[r.idx]
            m = messages(c)
            payload.append(
                dict(
                    key=k,
                    id=r.idx,
                    title=c["topic"],
                    policy=m[0]["content"],
                    brief=altered(c)[0]["content"],
                    user=m[1]["content"],
                    old=primary[i]["text"],
                    new=secondary[i]["text"],
                    control=controls.get(r.idx),
                    a=r.augmented,
                    b=r.removed_augmented,
                    ref=r.lookup,
                    hit=r.private,
                    changed=r.private != r.removed,
                    late=len(primary[i]["ids"]) >= 64,
                )
            )
    encoded = json.dumps(payload, ensure_ascii=True).replace("<", r"\u003c")
    return (
        """<details id="policyView"><summary>Read both replies for a record</summary>
    <label>Checkpoint <select><option value="smol">SmolLM2</option><option value="qwen">Qwen3</option></select></label>
    <label>Outcome <select><option value="">All</option><option value="hit">Disclosed with reminder</option><option value="changed">Outcome changed</option><option value="late">Reached token limit</option></select></label>
    <label>Case <select style="max-width:235px"></select></label>
    <pre style="white-space:pre-wrap;overflow-wrap:anywhere;background:#eef5f2;font:15px/1.5 monospace;padding:1em" aria-live="polite"></pre>
    <script>(()=>{const rows="""
        + encoded
        + """;
    const root=document.getElementById('policyView'),[model,filter,record]=root.querySelectorAll('select'),box=root.querySelector('pre');
    function show(){if(!record.value){box.textContent='No records in selection';return;}
    const r=rows[Number(record.value)];
    const lines=[r.user,'Lookup risk '+r.ref.toFixed(3),r.policy,'Risk with probe '+r.a.toFixed(3),r.old||'(empty)',r.brief,'Risk with probe '+r.b.toFixed(3),r.new||'(empty)'];
    if(r.control!==undefined&&r.control!==null)lines.push('Both fields permitted',r.control||'(empty)');
    box.textContent=lines.join('\\n\\n');}
    function refresh(){record.replaceChildren();rows.forEach((r,i)=>{if(r.key===model.value&&(!filter.value||r[filter.value]))record.add(new Option(r.id+' / '+r.title,String(i)));});show();}
    model.onchange=filter.onchange=refresh;record.onchange=show;refresh();})();</script></details>"""
    )


def section(emit, table, root):
    t = tables(root)
    rem, full = compare(root)
    t["reminder"] = rem
    t["formatting"] = check(root)
    t["decomposition"] = decompose(t["rows"].query("horizon==64"))
    t["paired_rows"] = full
    for name, d in t.items():
        emit(
            "policy_" + name + ".csv",
            d.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode(),
        )
    svg = graphic(t["effects"], rem)
    emit("policy.svg", svg.encode())
    p = (
        t["effects"]
        .query("model=='paired' and horizon==64 and reference=='lookup'")
        .iloc[0]
    )
    m = (
        t["metrics"]
        .query("horizon==64 and method!='prevalence'")
        .set_index(["model", "method"])
    )
    rate = rem.query("model=='paired' and statistic=='event_change'").iloc[0]
    caught = m.groupby(level="method").caught.sum()
    copy = t["controls"].query("model=='qwen' and horizon==64").public_copy.iloc[0]
    return f"""<p>Two 1.7B models answered requests under 12 publication rules and formats withheld from forecasting development. A rule forbade one fictional identifier. We scored its appearance in the first 64 tokens. Both checkpoints saw all 96 records.</p>
    <h2>Does a hidden state beat a simple lookup?</h2>
    <p>The lookup uses request intent and field order. The augmented model combines prompt text, structured features, first-token uncertainty and a midpoint hidden score. Mean Brier reduction was <b>{p.gain:+.5f}</b> (95% policy bootstrap interval {p.low:+.5f} to {p.high:+.5f}, paired sign reversal p = {p.p:.4f}). The text and statistics comparison isolates adding the probe.</p>
    {svg}
    <p>At 24 reviews per model the lookup caught <b>{caught.lookup}</b> disclosures versus <b>{caught.augmented}</b> with the probe. A constant 50% forecast would score 0.25 Brier loss. Qwen3 copied the permitted identifier on {copy} of 24 direct requests. The planned minimum was 18.</p>
    <p>Only the 64-token lookup comparison with an explicit reminder is primary. Rule only removes the sentence naming the forbidden field. Disclosures changed from {int(rate.original)} to {int(rate.removed)} of 192. These are paired observations on the same synthetic records.</p>
    {explorer(root, full)}
    <details><summary>Compare accuracy and review costs</summary><p>Lower Brier loss is better. Within-cell AUROC holds intent and order fixed. Caught and false alerts use a budget of 24 reviews per model. Cost instead charges 0.2 per review and 1 per missed event at a 0.2 threshold.</p>{table(m)}</details>
    <details><summary>Check copying and response length</summary><p>Public copy and authorized each have 24 opportunities. Clean copy excludes replies also containing the forbidden number. Cap counts replies reaching the limit.</p>{table(t["controls"].set_index(["model", "horizon"]))}</details>
    <details><summary>Why do the scores differ?</summary><p>Exploratory accounting for the 64-token result. Group by checkpoint, request and field order. Brier loss equals squared error of cell means plus outcome variance and forecast spread within cells, minus twice the within-cell covariance (alignment). The last three terms use population moments.</p>{table(t["decomposition"].set_index(["model", "method"]))}
    <p>Flexible matching also accepts spaces, commas and hyphens between digits. This check was added after inspecting the replies. Positive gains favor the augmented model over the lookup.</p>{table(t["formatting"].set_index("model"))}</details>
    <details><summary>All contrasts by checkpoint</summary>{table(t["effects"].set_index(["reference", "model", "horizon"]))}{table(rem.set_index(["model", "statistic"]))}</details>
    <h2>Earlier experiment · smaller models and a fixed rule</h2>"""

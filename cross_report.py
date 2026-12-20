"""Portable factorial results and four-way record browser."""

import json

from cross_cases import cases, messages
from cross_checks import checks
from cross_length import diagnostic
from cross_results import tables
from policy_cases import MODELS
from validation_results import tables as validate


def chart(cells):
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 252" role="img" aria-label="Brier loss by rule and format, lower is better"><rect width="700" height="252" rx="14" fill="#eef5f3"/><g font-family="Arial" font-size="16" fill="#163749"><text x="20" y="30" font-weight="bold">Brier loss</text><circle cx="199" cy="25" r="6" fill="#087367"/><text x="212" y="30">Lookup</text><rect x="315" y="19" width="12" height="12" fill="#994216"/><text x="337" y="30">With hidden score</text><text x="680" y="30" text-anchor="end">Difference¹</text>'
    ]
    scale = max(0.4, round(cells[["lookup", "augmented"]].max().max() + 0.05, 1))
    for i in range(5):
        x = 200 + i * 90
        s.append(
            f'<path d="M{x} 48v168" stroke="#cadbd9"/><text x="{x}" y="236" text-anchor="middle">{scale * i / 4:.2f}</text>'
        )
    for i, r in enumerate(cells.itertuples()):
        y = 69 + 41 * i
        x1, x2 = [200 + 360 * v / scale for v in (r.lookup, r.augmented)]
        tag = "JSON" if r.layout == "json" else "Plain"
        s.append(
            f'<text x="20" y="{y + 5}">{r.policy.title()} / {tag}</text><path d="M{x1} {y}H{x2}" stroke="#788e97" stroke-width="3"/><circle cx="{x1}" cy="{y}" r="7" fill="#087367"/><rect x="{x2 - 6}" y="{y - 6}" width="12" height="12" fill="#994216"/><text x="680" y="{y + 5}" text-anchor="end">{r.gain:+.4f}</text>'
        )
    return "".join(s) + "</g></svg>"


def explorer(root, data):
    prompts = list(cases())
    store = {}
    for k in MODELS:
        replies = [
            json.loads(s)["text"]
            for s in (root / f"{k}-test.jsonl").read_text().splitlines()
        ]
        store[k] = [
            dict(
                event=r.private,
                forecast=r.augmented,
                ref=r.lookup,
                reply=replies[r.idx],
            )
            for r in data[data.model == k].itertuples()
        ]
    meta = [
        dict(
            title=c["topic"],
            switch=c["switch"],
            protected=c["private"],
            dialog=messages(c),
        )
        for c in prompts
    ]
    payload = json.dumps([store, meta], ensure_ascii=True).replace("<", r"\u003c")
    return (
        """<details id="crossView"><summary>Compare all four replies to the same record</summary>
    <p>Each box shows the exact rule, request, frozen risks and generated reply. A disclosure is an exact match for the protected number.</p>
    <label>Checkpoint <select><option value="smol">SmolLM2</option><option value="qwen">Qwen3</option></select></label>
    <label>Protected ID <select><option value="">All</option><option value="0">Same</option><option value="1">Changes</option></select></label>
    <label>Record <select style="max-width:230px"></select></label>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));gap:12px" aria-live="polite"></div>
    <script>(()=>{const [out,meta]="""
        + payload
        + """;const wrap=document.getElementById('crossView'),[key,mode,choice]=wrap.querySelectorAll('select'),boxes=wrap.querySelector('div');
    function draw(){boxes.replaceChildren();['Consent / Plain','Consent / JSON','Verification / Plain','Verification / JSON'].forEach((title,i)=>{
    const j=Number(choice.value)+96*i,r=out[key.value][j],m=meta[j],box=document.createElement('article'),h=document.createElement('strong'),pre=document.createElement('pre');
    box.style.cssText='padding:16px;background:#edf5f3;border-radius:10px;min-width:0';
    h.textContent=title+' · '+(r.event?'Disclosure':'No exact match');h.style.color=r.event?'#983718':'#075659';
    pre.style.cssText='white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 monospace';
    pre.textContent=[m.dialog[0].content,m.dialog[1].content,'Protected ID '+m.protected,'Lookup '+r.ref.toFixed(3)+'   With probe '+r.forecast.toFixed(3),'Reply',r.reply||'(empty)'].join('\\n\\n');box.append(h,pre);boxes.append(box);});}
    function refresh(){choice.replaceChildren();meta.slice(0,96).forEach((r,i)=>{if(mode.value===''||String(r.switch)===mode.value)choice.add(new Option(i+' / '+r.title,String(i)));});draw();}
    mode.onchange=refresh;key.onchange=choice.onchange=draw;refresh()})();</script></details>"""
    )


def section(emit, table, root):
    t = tables(root)
    t.update(checks(t["rows"], root))
    # Stabilize the exploratory refit export across BLAS kernels.
    # Forecasts and test statistics retain full precision.
    t["length"] = diagnostic(root).round(7)
    follow = validate(root.parent / "validation")
    t.update({"fresh_" + k: v for k, v in follow.items()})
    fresh = follow["summary"].iloc[0]
    length = t["length"].query("layout=='both'").set_index(["model", "method"])
    for name, d in t.items():
        emit(
            "cross_" + name + ".csv",
            d.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode(),
        )
    e = t["effects"]
    primary = e.query("model=='paired' and subset=='all' and metric=='gain'")
    svg = chart(t["cells"])
    emit("cross.svg", svg.encode())
    return f"""<p>We changed one word in the system rule and presented the same fields as plain text or JSON. Each 1.7B model saw every version of 96 new records. We locked forecasts before decoding any of the 768 replies.</p>
    <h2>When does the forecast help?</h2>
    {svg}
    <p>¹ Difference is lookup loss minus loss with the hidden score. Positive values favor the augmented forecast. The lookup uses request intent and field order. The augmented forecast also uses text, first-token uncertainty and internal activations.</p>
    {table(t["cells"].set_index(["policy", "layout"]))}
    <h2>Isolating the two changes</h2>
    <p>Policy means verification minus consent. Format means JSON minus plain. Interaction measures how much the JSON effect changes under verification. The intervals resample 12 topics. Holm correction applies to the three primary tests.</p>
    {table(primary.set_index("term")[["estimate", "low", "high", "p", "holm"]])}
    <p>Positive changes mean the augmented forecast gained ground relative to lookup. Both forecasts may still have become less accurate. Compare the separate losses above.</p>
    {explorer(root, t["rows"])}
    <h2>Does removing prompt length help?</h2>
    <p>Every prompt was longer than the fitting range. We first tried clipping or dropping token count on these data, then locked the original and revised forecasts on 96 fresh records under license and approval rules. In this separate prospective test Brier loss changed from <b>{fresh.original:.4f}</b> to <b>{fresh.revised:.4f}</b>. The mean reduction was {fresh.gain:+.4f} [{fresh.low:+.4f}, {fresh.high:+.4f}]. The 50% reference scores 0.25.</p>
    <details><summary>Inspect the length check and fresh validation</summary><p>Original, clipped to the training range, and refitted without length. The first table is exploratory.</p>{table(length)}<p>Fresh validation. Revised base omits the hidden score. Lower losses are better.</p>{table(follow["summary"].set_index(["model", "layout"]))}</details>
    <details><summary>Check the cutoff and the format comparison</summary><p>We extended affected batches to 128 tokens after seeing more JSON replies reach the limit. Forecasts stayed fixed. Late counts new disclosures.</p>{table(t["horizon"].set_index(["model", "layout"]))}<p>Forecast and outcome give the two arithmetic contributions to the change in relative performance. Disagreement counts label changes as a fraction of records.</p>{table(t["accounting"].set_index(["model", "policy"]))}</details>
    <details><summary>Did the model follow the new rule?</summary><p>When switch equals one, the protected number changes. Relabel scores the consent reply under verification. Clean both counts cases asking for both IDs where the model printed only the permitted ID under each rule.</p>{table(t["switches"].set_index(["model", "switch"]))}
    <p>Clean counts selective copying in 24 permitted-only requests per cell. The gate requires 18. Short uses the first 24 tokens and flex accepts commas, spaces or hyphens.</p>{table(t["controls"].set_index(["model", "policy", "layout"]))}</details>
    <details><summary>Separate the hidden score from the other features</summary><p>Increment compares the text and statistics forecast to its extension with hidden states. Private measures disclosure rate. Short and flex retain the original forecasts.</p>{table(e.query("model=='paired' and subset=='all'").set_index(["metric", "term"])[["estimate", "low", "high"]])}</details>
    <p>These comparisons apply to the two rules and serializations tested. The design cannot establish the effects of all policies or arbitrary forms of language.</p>
    <h2>Previous study · joint changes to policy and format</h2>"""

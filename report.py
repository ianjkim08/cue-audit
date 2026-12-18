"""Generate the standalone research brief and seed summary from recorded runs."""
from pathlib import Path
from base64 import b64encode
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from audit import RATES, OUT

raw = pd.read_csv(OUT/'runs.csv')
assert not raw.duplicated(['condition','agreement','seed']).any()
assert set(raw.seed) == set(range(10)) and len(raw) == 70
vis = raw[raw.condition == 'visible'].drop(columns=['condition','seed']).groupby('agreement')
assert tuple(vis.groups) == RATES and (vis.size() == 10).all()
assert (raw.query("condition == 'masked'").flip == 0).all()
s = vis.mean()*100
vis.agg(['mean','min','max']).to_csv(OUT/'summary.csv')
base = raw.query("condition == 'masked'").balanced.mean()*100
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
for ax, title, lines in zip(axes, ['Can the model read the cue?', 'When does the answer change?'],
        [('probe','Cue probe accuracy','flip','Decision flips'),
         ('indirect_flip','Two or more steps','direct_flip','One step')]):
    ax.set_title(title, loc='left', fontweight='bold', pad=14)
    for col, lab, color in zip(lines[::2], lines[1::2], ['#006e67','#b24020']):
        for i, rate in enumerate(RATES):
            a = vis.get_group(rate)[col]*100
            ax.vlines(i, a.min(), a.max(), color=color, alpha=.4, lw=5)
        ax.plot(range(6), s[col], color=color, label=lab, lw=2.4, marker='o')
    ax.set_xticks(range(6), [f'{r:.0%}' for r in RATES])
    ax.set_yticks(range(0,101,25), [f'{v}%' for v in range(0,101,25)])
    ax.set_ylim(-5,105)
    ax.set_xlabel('Training cue agreement  ·  discrete settings', labelpad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', alpha=.22)
    ax.legend(loc='upper left' if ax is axes[1] else 'center left', frameon=False)
fig.savefig(OUT/'audit.png',dpi=160)
image = b64encode((OUT/'audit.png').read_bytes()).decode()
cols = ['aligned','reversed','flip','probe','direct_flip','indirect_flip']
table = s[cols].copy()
table.columns = ['Aligned','Reversed','Flips','Probe','1-step flips','2+ step flips']
table.index = [f'{r:.0%}' for r in RATES]
def render(df):
    return df.to_html(float_format=lambda x:f'{x:.2f}', border=0)
x = s.loc[.9]
patch = pd.DataFrame([
    ['Strong (C=.001)',x.strong_acc,x.strong_patch],
    ['Default (C=1)',x.probe,x.probe_patch],
    ['Weak (C=1000)',x.weak_acc,x.weak_patch]],
    columns=['L2 penalty','Probe accuracy (%)','Mean absolute shift (pp)']).set_index('L2 penalty')
html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cue Audit | Decoding and reliance</title>
<style>body{{margin:5% auto;max-width:960px;padding:0 4%;font:17px/1.55 system-ui;color:#182e39}}
h1{{font: bold clamp(36px,5vw,56px)/1.08 Georgia;letter-spacing:-1.3px;margin:15px 0}}
h2{{margin:32px 0 8px;line-height:1.2}}strong,small{{color:#006e67}}small{{letter-spacing:2px;font-weight:bold}}
img,table{{width:100%}}table{{border-collapse:collapse;font-size:15px}}td,th{{padding:7px;text-align:right;border-bottom:1px solid #ccd9dc}}
th:first-child{{text-align:left}}thead,aside{{background:#eaf4f1}}aside{{padding:16px;border-left:4px solid #006e67}}
div{{overflow:auto}}figcaption,footer{{font-size:14px;color:#526776}}footer{{margin:32px 0}}@media print{{table,img,aside{{break-inside:avoid}}}}</style>
<small>CUE AUDIT &nbsp; / &nbsp; SYNTHETIC ENTAILMENT</small>
<h1>Reading a cue and relying on it are different questions</h1>
<p>Suppose A is taller than C, and C is taller than B. Is A taller than B? Now imagine a source tag that usually hints at the right answer. If the tag changes, a reliable judge should give the same answer.</p>
<aside>At 90% training agreement, a linear probe decoded the tag with <strong>{x.probe:.1f}% accuracy</strong>.
Changing only the tag flipped <strong>{x.flip:.1f}% of decisions</strong>. Almost all of the sensitivity appeared on comparisons requiring multiple steps.</aside>
<h2>Where the shortcut matters</h2>
<img src="data:image/png;base64,{image}" alt="Line charts of cue decoding and flip rates across six settings. Exact means follow.">
<figcaption>Dots show ten-seed means. Vertical bands show the full seed range. The horizontal axis uses equal spacing for the six experimental settings.</figcaption>
<p>Accuracy at 90% agreement fell from {x.aligned:.1f}% when the tag pointed to the right answer to {x.reversed:.1f}% when it pointed the wrong way. A control trained and tested with the tag set to zero scored {base:.1f}%. At perfect agreement the model followed the tag almost exclusively.</p>
<div>{render(table)}</div><figcaption>All entries are percentages. Rows give the target training agreement. A flip counts any decision change, in either direction. The first two columns are task accuracies.</figcaption>
<h2>Which hidden direction carries the effect?</h2>
<p>For each matched pair we took the hidden state for the negative tag and replaced just its component along a chosen direction with the corresponding positive-tag component. We then measured the absolute change in predicted probability. At 90% training agreement the full tag swap moved predictions by {x.probability_shift:.2f} percentage points on average. Patching the mean paired difference moved them by {x.mean_patch:.2f} points, the default probe direction by {x.probe_patch:.2f}, and random directions by {x.random_patch:.2f}.</p>
<div>{render(patch)}</div>
<p>The table varies the probe penalty after the initial analysis. A direction useful for decoding may have little overlap with the classifier's output weights. Similar average shifts do not establish that two interventions agree on each example.</p>
<h2>Design and limits</h2>
<p>Each seed uses 5,000 training chains, 1,000 calibration chains and 2,000 held-out chains of eight entities. Reversals stay in the same split. Models see 28 signed adjacency features and one binary cue. The network has two tanh layers of 64 and 32 units. Probes use only calibration states. Each seed shares the split and initialization across training conditions.</p>
<p>The test measures sensitivity to one deliberately planted shortcut in a structured input. It cannot establish language understanding, prove the model performs transitive reasoning, or predict effects in an LLM. The task can reward positional heuristics. Patches may produce hidden states outside the training distribution. The seed range describes run variability, not a population confidence interval.</p>
<footer>70 fitted classifiers · 10 seeds · 6 agreement settings + masked control · AI-generated implementation and analysis. See README for reproduction instructions.</footer></html>"""
Path('Cue-Audit.html').write_text(html)

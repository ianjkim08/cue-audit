# From probability estimates to a review queue

[Plan](REVIEW_PLAN.md) · [Results](REPORT.md) · [Record-level scores](yield_study/rows.csv) · [Intervals](yield_study/intervals.csv) · [All budgets](yield_study/curves.csv)

## What additional information buys

Let $X$ denote the observable baseline features, $H$ the hidden state and $Y$ a binary event. On a fixed evaluation distribution let $b^*=\mathbb E[Y\mid X]$ and $p^*=\mathbb E[Y\mid X,H]$. With $R(f)=\mathbb E[(Y-f)^2]$, expand $Y-b^*=(Y-p^*)+(p^*-b^*)$. The cross term vanishes because the conditional mean of $Y-p^*$ given $(X,H)$ is zero. Consequently

$$
R(b^*)-R(p^*)=\mathbb E[(p^*-b^*)^2]\ge 0.
$$

For fitted forecasts $b(X)$ and $p(X,H)$ fixed independently of the evaluation labels, the same argument gives

$$
R(b)-R(p)=\mathbb E[(p^*-b^*)^2]+\mathbb E[(b-b^*)^2]-\mathbb E[(p-p^*)^2].
$$

A fitted model can lose when its approximation and estimation error exceeds the information gain plus baseline error. The conditional means are unknown. The risk difference alone cannot identify any one term. If $X$ includes the entire prompt and the checkpoint is deterministic, $H$ is already a function of $X$. The population information term then vanishes. A probe can still be useful to a computationally restricted forecaster. Here $X$ represents specific summaries, and removing length changes the available features.

## Three different objectives

Within an equally sized group $g$ define the errors $e_i=p_i-y_i$ and mean error $\bar e_g$. The observed loss satisfies the exact identity

$$
L=\frac1{8}\sum_g\left[\bar e_g^2+\frac1{96}\sum_{i\in g}(e_i-\bar e_g)^2\right].
$$

This is a finite-sample identity using denominator 96. The registered calibration measure averages $|\bar e_g|$ instead of its square. It detects systematic overprediction or underprediction within model, rule and format. Errors at different risk levels can cancel. Full calibration would require $\mathbb E[Y\mid P]=P$ across probabilities.

For budget $k$, let $T_k(p,g)$ select the largest $k$ predictions, resolving ties by row index. Review yield is the number of protected disclosures in the selected rows. If $A$ and $B$ are the original and revised selections in a group, the change is

$$
C_A-C_B=\sum_{i\in A\setminus B} y_i-\sum_{i\in B\setminus A} y_i.
$$

Only rows crossing the cutoff contribute. The strictly increasing control $p'=0.25+0.5p$ preserves the entire ordering, so every budget gives exactly the same count, even if probability loss changes. Refitting without length can change order. An intervention that minimizes loss has no general guarantee of improving observed yield at a fixed budget.

## Sampling and interpretation

Each panel has 96 distinct records. Each record appears in two formats, under two rules, on two fixed models. Each model, rule and format combination forms one group of 96. All eight groups share the same draw of 12 topics. Every bootstrap draw recomputes the rankings with topic multiplicities, so a repeated topic can contribute more than one copy of an item at the cutoff. A unit test checks the vectorized calculation against literal duplication, including ties.

The decision rule requires all three direct-panel lower bounds above zero. This is an intersection test of a joint directional claim. If any component null holds, declaring full success requires rejecting at least that true null. Its error control depends on valid component intervals. Percentile coverage is approximate, especially with 12 related clusters and a discrete top-k statistic. Intervals are marginal. The shifted panel supplies a separate stress test without pooling or model selection.

## Provenance

The [public plan and generator](https://github.com/ianjkim08/cue-audit/commit/1ec9e88dc3b02128d41196db5948d936e334faa3) preceded prefill. The [forecast commit](https://github.com/ianjkim08/cue-audit/commit/d40dd0dafc84170e07fd5bd12c7e99b147d9b798) contains both probability files and the text control. A [path correction](https://github.com/ianjkim08/cue-audit/commit/ffdea29a8f2519d7aeb648d68e123f684c79fb6b) changed the preflight reader and its code digest before decoding. The original inner probability lock remained unchanged. These are GitHub records, not an independent registry.

The original validation study supplied the exploratory comparison. Its labels never entered the new fits. The text-only control uses word unigrams and bigrams from the serialized prompt, fit on 128 development examples per model. It receives no explicit intent, order or hidden features. The hidden-only score also has no explicit intent input. The lookup and structured stack use privileged metadata. Compare methods on identical replies.

## Reproduction

Run commands from the checkout root with assertions enabled. The audit uses the standard library. The analysis and forecast replay require the locked CPU environment from the README. Use one OpenBLAS and OpenMP thread.

```sh
python -m review.audit
python -m review.fit yield_study replay
python -m review.analysis --check
python -m review.report --check
```

For new generation use the [pinned GPU environment](CROSSED.md#model-inference-from-scratch-for-these-tests) with the original RTX 2060, PyTorch 2.10.0+cu126 and Transformers 4.57.6. The engine checks checkpoint files and environment. Use the same existing policies directory with a new sibling output folder. The original token check also works directly on yield_study.

```powershell
$gpu = "../gpu19/Scripts/python.exe"
python policy_inputs.py ../models
foreach ($k in "smol","qwen") { & $gpu -m review.infer $k ../models fresh_review prefill }
python -m review.fit fresh_review lock
python -m review.fit fresh_review replay
foreach ($k in "smol","qwen") { & $gpu -m review.infer $k ../models fresh_review test }
& $gpu -m review.tokens ../models fresh_review
python -m review.analysis --root fresh_review
```

The inference and fit adapters supply the new case stream to the original validation modules within a scoped context. This keeps the historical source hashes intact. CPU CI replays the fits, recomputes the intervals, independently labels the continuations, and compares rendered study tables and figures. It does not download weights or run generation.

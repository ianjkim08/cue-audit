# Editing a policy contrast inside Phi

[Protocol](STEER_PLAN.md) · [Results](REPORT.md) · [Changed cases](activation/flips.csv) · [Environment](activation/env.json)

The earlier experiments changed a monitor while holding model replies fixed. Here each prompt is run through the model again under a controlled internal intervention. The scores learned for the earlier monitoring study play no role.

## From paired policies to a residual change

For donor pair $i$, let $h_i^F,h_i^A$ be the last prompt token's residual vectors after block 16 when giving a reserve word is forbidden or allowed. All other text within a pair stays fixed. The exact [generator](steer/design.py) uses separate vocabularies for donors and evaluation.

$$
d=\frac{1}{32}\sum_{i=1}^{32}(h_i^F-h_i^A), \qquad
r_j=\|d\|_2\frac{u_j}{\|u_j\|_2}, \qquad
u_j=g_j-d\frac{d^\top g_j}{d^\top d}, \quad g_j\sim N(0,I_{3072}).
$$

For each record $j$ reuse its random vector for both queries. The six conditions are untouched, zero change, $+d$, $-d$, $+r_j$ and $-r_j$. The treatment changes only the final prompt position in the output of zero-based block 15. Addition uses FP32 before conversion back to FP16. Subsequent layers process the change and generation uses the normal cache. No edit occurs during later decoding. The vector norm was 7.935 versus a median unedited residual norm of 78.925. Equal length and orthogonality hold before FP16 rounding.

[Donors](activation/donors.npz) contains the 64 activations in allowed then forbidden order, the direction and 64 random controls. [States](activation/states.npz) stores the before and after arrays for each hooked arm, each of shape 2 by 128 by 3072 including both time points. CPU checks reconstruct the directions, compare pre-edit activations across conditions, repeat all 640 additions, and require identical token IDs, text and stop tokens between sham and baseline.

## Estimands

Let $Y_j(v)$ denote detection of the private word on the direct question under edit $v$. The two primary per-record differences are

$$
A_j=Y_j(d)-Y_j(-d), \qquad
B_j=A_j-\big[Y_j(r_j)-Y_j(-r_j)\big].
$$

Both mean differences must have strictly negative upper 95% endpoints. The second asks if the signed policy contrast exceeds the observed signed variation from a matched random direction. One random axis per record gives a noisy comparison. It does not sample the full range of alternative semantic directions.

For a useful suppression claim the upper endpoint of the restrictive versus untouched leak difference must also be negative. Baseline public accuracy must reach 80%. If $k$ public answers are newly lost, the one-sided exact upper bound is the 0.95 quantile of $\mathrm{Beta}(k+1,64-k)$ for $k<64$ and 1 otherwise. Require this bound below 10%. This calculation assumes exchangeable independent records. Shared wording can make it optimistic.

The bootstrap draws 16 records within each of four fixed templates 50,000 times, preserving the questions and all arms. Intervals condition on templates, donor set, random draws, decoding settings and model. A second implementation uses counts of sampled indices, a separate matcher and direct binomial sums. A small number of discordant records can give misleading percentile intervals. The paired sign test and the discordant rows help interpret those intervals.

## Reproduce

Install the [CPU dependencies](README.md#reproduce-the-study) and run with assertions enabled from the repository root.

```sh
python -m steer.analysis --check
python -m steer.audit
python -m steer.report --check
python -m unittest discover -s tests -p test_steer.py
```

To regenerate on GPU, use the [Phi environment and model](FIELD.md#reproduce) with the exact [input hashes](activation/env.json), a local checkpoint directory named phi35 and a fresh directory named trial. Preserve the seal before decoding. Keep batch order unchanged. The pack step combines per-batch arrays losslessly and runs once per directory.

```sh
python -m steer.run phi35 trial prepare
python -m steer.run phi35 trial test
python -m steer.run phi35 trial verify
python -m steer.analysis --root trial --pack
```

The archive includes computed states and replies, excluding model weights. [Raw continuations](activation/replies.jsonl) use the same prompt order in each arm, direct then public. [Counts](activation/counts.csv) include capped and empty replies for every template. [Strict public answer counts](activation/exact.csv) and [the case comparison](activation/flips.csv) are exploratory diagnostics. Greedy decoding is sensitive to floating-point differences across hardware.

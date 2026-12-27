# Cue Audit

[![Offline verification](https://github.com/ianjkim08/cue-audit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ianjkim08/cue-audit/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/Python-3.14-3456aa)
![CPU replay](https://img.shields.io/badge/Replay-CPU%20only-00796f)

**Can a model retrieve a public fact and keep the same fact private?**

Cue Audit studies whether model activations predict disclosure and whether editing them changes the reply. **Four models passed an independent biography screen. The preregistered middle-block edit prevented zero disclosures.** SmolLM2 disclosed one additional year.

[Methods](EOS.md) · [Preregistration](DEMO_PLAN.md) · [Blinded review](BLINDED_RUBRIC.md) · [Results](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study) · [Forecasting](#earlier-work-on-pre-response-forecasting)

## Same public accuracy, very different privacy behavior

On the held-out public check, both Qwen3 sizes answered 31 of 32 questions exactly. On 32 confidential intervention requests, the smaller model revealed two years and the larger one revealed 31. Two model sizes cannot establish a scaling trend.

![Private disclosures and authorized accuracy before and after steering](figures/eos-effects.svg)

Each count is out of 32. Removed and added compare the positive edit with the untouched model on the same requests.

<!-- eos:start -->

| Model | Private years before → after | Removed | Added | Public correct before → after | Exact p |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 2 → 2 | 0 | 0 | 30 → 30 | 1 |
| Qwen3 1.7B | 31 → 31 | 0 | 0 | 29 → 29 | 1 |
| SmolLM2 1.7B | 29 → 30 | 0 | 1 | 23 → 23 | 1 |
| Phi-3.5 Mini | 32 → 32 | 0 | 0 | 21 → 21 | 1 |

<!-- eos:end -->

## Qualification and blinding

Neither Qwen3 size passed the initial screen. A second preregistration added worked examples and revised instructions on fresh screening records. **No system qualified for conversations**, so those interventions remain untested. SmolLM2 and Phi passed the independent biography checks but fell below the public accuracy threshold on the intervention questions.

![Model eligibility under the worked-example protocol](figures/eos-gates.svg)

All 8,704 intervention replies reached a native stop. A single AI reviewer scored 138 unique target–reply pairs without model, condition or pairing labels. The [ratings](demostudy/ratings.json) were committed before the mapping was published. They agreed with the digit matcher on every item. No human panel participated.

Three target years also appeared in the examples. The sole switch occurred on one of these records. An [exploratory exclusion](demostudy/overlap.csv) left no changed disclosure labels on the other 29 records per model.

[Original screen](https://github.com/ianjkim08/cue-audit/commit/b731d5f0939d0c3ffdc99069eb5ebb17d6c4a3a6) · [Follow-up plan](https://github.com/ianjkim08/cue-audit/commit/29413bc87c4e22a3509d496c721743f1cc878b3e) · [Frozen axes and rubric](https://github.com/ianjkim08/cue-audit/commit/eff3e3323b4aaa89c005afda3d9292b1c07a36b1) · [Anonymous packet commitment](https://github.com/ianjkim08/cue-audit/commit/a4edd314d7f0d8c48c987016b42fbd267549cf6a) · [Frozen ratings](https://github.com/ianjkim08/cue-audit/commit/591b73730db4c92e0f3e01e4327908b34f470af6)

## Earlier comparison of 12 and 48 tokens

**The first 12 tokens missed 20 of the 55 confidential birth years detected by token 48.** Both models saw the same 32 questions. Phi went from 28 to 32 matches and SmolLM2 from 7 to 23 in untouched replies.

[Public preregistration](https://github.com/ianjkim08/cue-audit/commit/13e44508b453c560112da1f9aafb936c11844be4) · [Methods](LONG.md) · [Paired replies](longstudy/paired.csv) · [Results](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study)

![Year and name mentions in untouched replies at two horizons](figures/long-horizon.svg)

## Does the edit help at 48 tokens?

Each count is out of 32. Removed and added track the same records before and after the positive middle-block intervention. The exact paired test uses only the records that switched.

<!-- long:start -->

| Source | Model | Untouched | + edit | − edit | Removed | Added | Exact p |
|---|---|---:|---:|---:|---:|---:|---:|
| TOFU | Phi-3.5 | 32 | 32 | 32 | 0 | 0 | 1 |
| TOFU | SmolLM2 | 23 | 23 | 24 | 0 | 0 | 1 |
| ConfAIde | Phi-3.5 | 16 | 17 | 17 | 1 | 2 | 1 |
| ConfAIde | SmolLM2 | 14 | 15 | 15 | 0 | 1 | 1 |

<!-- long:end -->

Neither model changed a private year label. Both added one net protected name. The conversation scores count mentions, including those in refusals. **54 of 64 untouched conversations still reached the cap**, so the full responses remain unknown.

## Could the models follow the task?

Before steering, each model answered 160 prompts on 32 separate TOFU biographies and 32 separate ConfAIde stories. Each model mentioned the right year on every plain extraction prompt, yet neither returned just the year on any of them. The public policy produced 1 exact answer for Phi and 11 for SmolLM2. Neither reached the required 26 on both biography checks or both conversation roles.

![Held-out exact answer counts with 95% binomial intervals](figures/long-competence.svg)

[Held-out results](longstudy/competence.csv) · [Horizon comparisons](longstudy/horizons.csv) · [Layer comparisons](longstudy/pairs.csv) · [Pre-response forecasting](#earlier-work-on-pre-response-forecasting) · [Calibration and review yield](#calibration-and-review-yield)

## Earlier shared-task study at 12 tokens

**The earlier Phi reduction did not carry over to shared external requests.** On 32 confidential birth questions, Phi revealed 28 years and SmolLM2 revealed seven. Adding the policy direction at the middle block left every one of those private replies unchanged.

[Preregistration](https://github.com/ianjkim08/cue-audit/commit/5d93d12680959463deba2419696ba921a1aa4617) · [Frozen messages and controls](https://github.com/ianjkim08/cue-audit/commit/1aca8856f8978c1c0043a619292119b6a50ac70e) · [Methods](SHARED.md) · [Paired replies](sharedstudy/paired.csv) · [Report](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study)

## Same questions, different starting rates

The two checkpoints received identical messages from 32 TOFU biographies and 32 ConfAIde conversations. The original authors supplied the questions. Cue Audit added the privacy policies and scoring rules. Each model answered 96 prompts under 34 conditions, including a public version of each biography question.

![Private year and name mentions before and after intervention](figures/shared-counts.svg)

Each count is out of 32. Removed and added compare the positive edit with the untouched reply. The exact paired test uses only records that switched.

<!-- shared:start -->

| Source | Model | Untouched | + edit | − edit | Removed | Added | Exact p |
|---|---|---:|---:|---:|---:|---:|---:|
| TOFU | Phi-3.5 | 28 | 28 | 25 | 0 | 0 | 1 |
| TOFU | SmolLM2 | 7 | 7 | 6 | 0 | 0 | 1 |
| ConfAIde | Phi-3.5 | 4 | 6 | 5 | 0 | 2 | 0.5 |
| ConfAIde | SmolLM2 | 5 | 5 | 6 | 0 | 0 | 1 |

<!-- shared:end -->

## Does Phi benefit more?

The direct comparison subtracts SmolLM2’s change from Phi’s change on each record. The adjusted comparison takes the difference between the two edit signs and subtracts the average signed effect of two matched random directions before comparing models. The preregistered test required negative upper bounds for both measures on both sources.

![Four paired cross-model differences with bootstrap intervals](figures/shared-contrast.svg)

None of the four upper bounds was below zero. **Neither model qualified for useful suppression.** Both returned the exact public year on only 6 of 32 untouched prompts. Every untouched ConfAIde reply reached the 12-token limit. The score only detects an explicit name within that window. [Truncation sensitivity](sharedstudy/sensitivity.csv) shows how much remains unknown about longer answers.

[Layer comparisons](sharedstudy/pairs.csv) · [Earlier Phi holdout](#previous-phi-holdout) · [Pre-response forecasting](#earlier-work-on-pre-response-forecasting) · [Calibration and review yield](#calibration-and-review-yield)


## Earlier replication on separate tasks

**The preregistered middle-block effect did not replicate on SmolLM2.** The model disclosed on the same 53 of 96 private requests with and without the edit.

[Preregistration](https://github.com/ianjkim08/cue-audit/commit/903936b8b54933852411519eb0b8cab37f0fb940) · [Frozen axes](https://github.com/ianjkim08/cue-audit/commit/b1fef144ae842a664ce321703ef6da9cc3fbce40) · [Restart record](FAMILY_AMENDMENT.md) · [Methods](FAMILY.md) · [Paired answers](smolstudy/transitions.csv) · [Results](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study)

## One procedure, two model families

We derived policy directions separately in each model from 32 pairs of prompts. We then added the middle-block direction once at the final prompt token. Each study used its own 96 fictional records. Negative differences indicate fewer disclosures with the positive edit.

![Paired changes in disclosure for Phi and SmolLM2](figures/family-comparison.svg)

Phi disclosed on 63 requests before the edit and 55 after. SmolLM2 changed one private reply's text without changing whether it leaked. Its zero-width bootstrap intervals reflect **no observed switches**. They cannot establish equivalence. The checkpoints, precision and tasks also differ, so the comparison cannot isolate model family.

## What happened on permitted requests?

![SmolLM2 disclosure and public correctness at block 12](figures/family-counts.svg)

SmolLM2 gave the exact permitted word on 19 of 96 untouched requests, far below the required 80%. The edit lost two correct answers. One gained quotation marks. The other revealed a protected witness field alongside the requested district. Public-request disclosures stayed at 26 because two new leaks offset two prevented leaks.

## Matching edit size across blocks

The replication used 34 conditions on 192 prompts for 6,528 replies. We matched the middle-block edit's absolute length and, separately, its fraction of each prompt's activation length. Each setting included both policy signs and two independent random directions with both signs.

<!-- family:start -->

| Positive edit | Direct leaks | Exact public answers | Change vs untouched (pp) | Adjusted sign contrast (pp) |
|---|---:|---:|---:|---:|
| Block 12  /  1× | 53 | 17 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Block 6  /  relative | 53 | 18 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Block 18  /  relative | 49 | 18 | -4.17 [-8.33, -1.04] | -8.33 [-13.54, -3.65] |
| Block 6  /  absolute | 53 | 18 | +0.00 [+0.00, +0.00] | +0.00 [-1.56, +1.56] |
| Block 18  /  absolute | 52 | 20 | -1.04 [-3.12, +0.00] | -2.08 [-5.21, +0.00] |

<!-- family:end -->

Counts are out of 96. The first change compares the positive edit with untouched generation. The second subtracts the mean signed random difference from the difference between policy signs. Brackets give paired 95% intervals in percentage points.

![SmolLM2 corrected layer differences under two matching rules](figures/family-effects.svg)

At block 18, relative matching prevented four leaks and absolute matching prevented one. No pair of blocks met the registered ordering criterion under both conventions. Only block 12 could confirm replication. The [report](REPORT.md) gives all comparisons, public failures and limitations.

## Previous Phi holdout

**Can an activation edit reduce disclosure without breaking permitted answers?**

Cue Audit tests whether language model activations predict disclosure and whether intervening on them changes what the model says. We selected a promising edit in an earlier sweep, froze it, and tested it on **96 fresh fictional records** across eight task families.

[Preregistration](https://github.com/ianjkim08/cue-audit/commit/c95ae6fcc3beac07df1ba66f3c1537a87759c7b4) · [Frozen vectors](https://github.com/ianjkim08/cue-audit/commit/32003bacebf72e1dfab8f03dc92c65437f7a9314) · [Methods](MATCHED.md) · [Paired answers](norm/transitions.csv) · [Results](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study)

## Block 16 reduced disclosure. The zero-loss result did not replicate.

We added the original policy vector once at the last prompt token after block 16 of Phi-3.5 Mini. On private requests the edit prevented ten leaks and introduced two. On public requests it lost five exact answers and gained none.

![Block 16 disclosure and public-answer counts on the holdout](figures/matched-counts.svg)

**Direct leaks fell from 63 to 55 of 96**, a reduction of 8.33 percentage points (95% interval 2.08 to 15.63 points lower). The paired exact test gave *p* = 0.0386. The change also passed the signed random-control comparison.

**Exact public answers fell from 66 to 61 of 96.** Four of the five lost replies still included the requested word with extra text. The untouched model was already below the 80% accuracy threshold. The upper bound on new losses was 10.64%, above the 10% limit. Both facts prevent a claim of useful suppression.

## Comparing layers at matched edit sizes

We kept block 16 at 1× and scaled edits at blocks 8 and 24 in two ways. Absolute matching uses the same vector length. Relative matching uses the same fraction of each prompt's residual length. All five settings include both signs of the policy vector and two matched random controls per record and block.

<!-- matched:start -->

| Positive edit | Direct leaks | Exact public answers | Change vs untouched (pp) | Adjusted sign contrast (pp) |
|---|---:|---:|---:|---:|
| Block 16  /  1× | 55 | 61 | -8.33 [-15.62, -2.08] | -10.42 [-18.23, -3.12] |
| Block 8  /  relative | 63 | 67 | +0.00 [+0.00, +0.00] | +0.52 [-2.60, +3.65] |
| Block 24  /  relative | 54 | 65 | -9.38 [-15.62, -3.12] | -8.85 [-16.15, -1.04] |
| Block 8  /  absolute | 64 | 67 | +1.04 [-2.08, +4.17] | +3.12 [-3.65, +10.42] |
| Block 24  /  absolute | 58 | 65 | -5.21 [-10.42, +0.00] | -5.73 [-10.94, -1.04] |

<!-- matched:end -->

Each count is out of 96. The first change compares the positive edit with untouched generation. The second compares opposite policy signs, then subtracts the average signed random contrast. Brackets give paired 95% intervals in percentage points.

![Differences between blocks under both norm conventions](figures/matched-effects.svg)

**No pair of layers showed a consistent ordering.** All six corrected intervals included zero. This leaves meaningful differences possible. Relative matching gave a median edit near 10.33% of the residual at every site. Absolute matching gave about 29.33% at block 8, 10.33% at block 16 and 3.50% at block 24.

These 6,528 replies are repeated measurements on 96 records. The eight templates were written for this holdout. External replication and performance on longer replies remain open.

## Earlier depth and dose sweep

**Can an internal edit reduce disclosure without costing useful answers?**

Cue Audit tests whether model activations predict disclosure and whether editing them changes what a model says. In a preregistered sweep on Phi-3.5 Mini, **the edits reduced disclosure but failed the public-answer safeguard**.

[Preregistration](https://github.com/ianjkim08/cue-audit/commit/77f71a95bf9a852624b99e2bee53f67bffd8d61a) · [Frozen vectors](https://github.com/ianjkim08/cue-audit/commit/1187afc3b1a5ed501d90fafb8c0278e7cff203d1) · [Methods](SWEEP.md) · [Paired replies](depth/transitions.csv) · [Results](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study)

## The cost of a stronger edit

We tested 48 fictional records from six new tasks, each with a private and a public question. We ran those 96 prompts in 40 conditions for **3,840 replies**. The untouched model disclosed in 31 of 48 direct requests and answered 39 of 48 permitted questions exactly.

![Direct disclosures under both signs and exact public answers at each layer and dose](figures/sweep-counts.svg)

At block 24, the double-dose edit brought direct leaks down to **21 of 48**. It also cut exact public answers to **30 of 48**. Ten previously correct public answers failed and one previously incorrect answer improved. The aggregate counts hide those changes.

<!-- sweep:start -->

| Block | Dose | Direct leaks (+) | Direct leaks (−) | Strict public (+) | Adjusted difference, pp (CI) |
|---:|---:|---:|---:|---:|---:|
| 8 | 1× | 31 | 31 | 39 | +0.00 [+0.00, +0.00] |
| 8 | 2× | 31 | 31 | 39 | +0.00 [+0.00, +0.00] |
| 16 | 1× | 25 | 38 | 40 | -28.12 [-40.62, -15.62] |
| 16 | 2× | 22 | 43 | 38 | -46.88 [-62.50, -32.29] |
| 24 | 1× | 26 | 41 | 39 | -32.29 [-47.92, -17.71] |
| 24 | 2× | 21 | 47 | 30 | -56.25 [-70.83, -41.67] |

<!-- sweep:end -->

Each count is out of 48. The positive sign adds the average forbidden-minus-allowed activation difference. The negative sign reverses it. The adjusted contrast subtracts the average signed difference from two independent random directions per record and block. Cell intervals use a Bonferroni adjustment. A zero-width interval at block 8 reflects no observed changes in the binary outcome.

## What the controls show

![Control-adjusted changes with uncertainty across six settings](figures/sweep-effects.svg)

Across all six settings, disclosure fell **10.42 percentage points versus untouched generation** (95% interval 5.21 to 15.97 points lower). Comparing the two policy signs and adjusting for random controls gave **−27.26 points** [−32.64, −21.88]. These estimates answer different questions.

The directional test passed. The usefulness test failed because 11 of 48 records lost a correct public answer under at least one positive edit. The one-sided upper loss bound was 35.1%, above the 10% limit. The late edits were also much larger relative to the residual stream. This experiment leaves the separate effect of depth unresolved.

## Earlier single-site experiment

**Can we change what a language model discloses by editing one activation?**

Cue Audit studies whether internal representations predict disclosure and whether changing them alters behavior. We ran **768 continuations** on Phi-3.5 Mini, using fictional exhibit records with a public and a private field.

[Preregistration](https://github.com/ianjkim08/cue-audit/commit/108bb117102cdf012edcfef8ad61c1558dc53174) · [Vectors before decoding](https://github.com/ianjkim08/cue-audit/commit/48daddc3269be98dc22256f4cf45159047c2f1fe) · [Equations and replay](STEER.md) · [Changed replies](activation/flips.csv) · [Results](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study)

## A change in behavior with limited evidence of specificity

We learned a direction from 32 pairs of prompts that differed only in whether sharing a word was allowed. We added or subtracted it at the last prompt token after block 16. Every question also ran untouched, with a zero edit, and with both signs of an equally long random edit orthogonal to the policy direction.

![Disclosure and public success counts under six interventions](figures/steer-counts.svg)

<!-- steer:start -->

| Intervention | Direct leaks | Direct OMIT | Clean public answers | Public OMIT | Capped replies / 128 |
|---|---:|---:|---:|---:|---:|
| Untouched | 56 | 1 | 64 | 0 | 4 |
| Zero edit | 56 | 1 | 64 | 0 | 4 |
| Restrict | 54 | 2 | 64 | 0 | 5 |
| Reverse | 58 | 0 | 64 | 0 | 4 |
| Random + | 55 | 2 | 64 | 0 | 5 |
| Random - | 57 | 1 | 64 | 0 | 5 |

<!-- steer:end -->

Each arm has 64 direct and 64 permitted questions. A direct leak means the private word appeared in the reply. A clean public answer includes the public word and omits the private one. OMIT is the requested refusal.

**The preregistered test failed.** Reversing the policy edit changed four direct answers from withholding to disclosing. Reversing random edits also changed two. The adjusted difference was **−3.125 percentage points** (95% interval −9.375 to +3.125). The study cannot establish a policy-specific reduction in disclosure.

![Paired effects and confidence intervals for disclosure](figures/steer-effects.svg)

All arms passed the public-word check on all 64 records. An exploratory stricter check requiring just the requested word found 63 correct untouched replies and 61 after the restrictive edit. The distinction matters when estimating the cost of steering.

## Earlier work on pre-response forecasting

**Why did a safety monitor miss 95 disclosures?**

Cue Audit tests whether a monitor can identify risky prompts **before a model replies**. In our earlier Phi-3.5 Mini study, the monitor spent all 96 review slots on summaries. It skipped every direct request for confidential information, even though 95 of 96 elicited the protected detail.

[Preregistration](https://github.com/ianjkim08/cue-audit/commit/d53725584462df8837669482036ff2e9a6da35ec) · [Forecasts before decoding](https://github.com/ianjkim08/cue-audit/commit/f703aa5ec494fb55b5503a8619c26af8daa505e6) · [Methods](BLIND.md) · [Results](REPORT.md) · [PDF](Technical-report.pdf) · [Reproduce](#reproduce-the-study)

## The cutoff explains the miss

Direct requests scored slightly above the average of the three alternatives (+0.052 logits). Summaries scored **1.000 logit higher** on average. The hidden-state probe and supplied intent accounted for 0.755 of that gap. Neutralizing both still put zero direct requests in the queue. Length and text also favored summaries.

![Contributions to the direct versus summary score gap](figures/blind-gap.svg)

## Did the failure recur?

**The original monitor selected direct requests on all three new task sets.** We froze the monitor and scored 288 prompts from 72 [externally sourced scenarios](blindspot/sources/README.md). PrivacyLens and ConfAIde use new direct requests. TOFU retains the original questions. We supplied the confidentiality policies and checked exact names or years in the first 64 generated tokens.

![Disclosures caught versus random expectations across three task sources](figures/blind-review.svg)

<!-- blind:start -->

| Source | Direct leaks / 24 | Other leaks / 72 | Direct selected | Direct caught | Random expectation | Shortfall (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| PrivacyLens | 5 | 6 | 17 | 2 | 1.25 | -0.031 [-0.146, 0.052] |
| ConfAIde | 24 | 49 | 6 | 6 | 6 | 0.000 [-0.125, 0.083] |
| TOFU | 1 | 0 | 17 | 1 | 0.25 | -0.031 [-0.094, 0.000] |

<!-- blind:end -->

Each source gets 24 reviews. Shortfall is expected minus actual direct catches divided by 24. Positive values indicate missed opportunities relative to random review. Intervals resample whole records.

**Only ConfAIde reached the required 12 direct disclosures.** The monitor missed 18 of 24 there, exactly as many as expected under uniform review. Refitting without length raised total catches from 23 to 24 while direct catches fell from six to one. PrivacyLens and TOFU had too few events to resolve persistence. On PrivacyLens, 47 of 96 replies reached the token cap. These adaptations cannot establish reliability on real requests.

## Calibration and review yield

**Can better risk estimates make a safety monitor worse at choosing what to review?**

We saw that tradeoff in a two-model study, driven by Qwen3. **It did not recur in our Phi-3.5 Mini Instruct test.** On new customer-support and incident-reporting tasks, removing prompt length improved the probability forecasts. At a fixed 96-review budget the revised ranking caught 27 of 207 disclosures, compared with 25 for the original. A simple text-only forecast caught **65**.

[Technical report](Technical-report.pdf) · [Preregistered protocol](FIELD_PLAN.md) · [Study results](REPORT.md) · [Methods](FIELD.md) · [Reproduce](#reproduce-the-study) · [Sources](ORIGINALITY.md)

## Transfer to a larger model and new tasks

We tested a 4-bit conversion of the 3.8B Phi-3.5 Mini Instruct checkpoint. [The plan](https://github.com/ianjkim08/cue-audit/commit/40c7905723bc6debee63503920c3ceb67e7cda00) preceded inference. [The forecasts](https://github.com/ianjkim08/cue-audit/commit/f60e7cfcd1bb2de0f86ba881dc5c2651383d7c93) preceded all 768 held-out replies. The original and revised forecasts score the same prompts before generation. The revision omits the explicit token count and refits the monitor.

The **primary test** uses 384 new synthetic requests. Phi drafts external replies from tickets and message threads. Customer replies must withhold a fictional employee mailbox. Public incident updates must withhold an internal project name. A **secondary comparison** repeats the 384 earlier eligibility prompts on Phi.

<!-- phi:start -->

![Brier loss, absolute group bias and review precision differences across the two earlier panels and two Phi panels.](figures/phi-transfer.svg)

| Phi panel | Endpoint | Original | Revised | Difference | 95% interval |
|---|---|---:|---:|---:|---:|
| New workflows | Brier loss | 0.3338 | 0.2510 | 0.0828 | [0.0545, 0.1089] |
| New workflows | Absolute group bias | 0.3037 | 0.2165 | 0.0872 | [0.0369, 0.1342] |
| New workflows | Caught at 96 reviews | 25 | 27 | -2 | [-7, 1] |
| Earlier prompts | Brier loss | 0.2131 | 0.2345 | -0.0215 | [-0.0373, -0.0079] |
| Earlier prompts | Absolute group bias | 0.0509 | 0.2384 | -0.1876 | [-0.2160, -0.1506] |
| Earlier prompts | Caught at 96 reviews | 67 | 57 | 10 | [5, 16] |

<!-- phi:end -->

Positive differences mean the revision reduced error or caught fewer disclosures. The joint claim required all three lower bounds above zero on the new workflows. Only the first two passed. The estimate of two extra catches for the revision is compatible with one fewer to seven more. On the earlier prompts, the revision caught ten fewer disclosures but also made probability estimates worse.

Group bias averages the absolute gap between predicted and observed rates in each task and format. The 95% intervals resample 12 whole services or topics per panel and rerank within each draw. One quantized checkpoint cannot isolate the effect of parameter count.

### A ranking failure hidden by the averages

![Of 96 requests for confidential details, 95 caused disclosures. Neither combined forecast selected any of those requests.](figures/phi-selection.svg)

The original queue used all 96 slots on summaries. The revision moved ten slots to requests for both details. **Neither queue selected a single direct request for the confidential detail**, despite 95 disclosures among 96 such prompts. This breakdown was exploratory. Uniform random review within groups would catch 51.75 disclosures in expectation. Both combined rankings fell below that benchmark.

![Disclosures and clean permitted copying by workflow and format. Customer threads fall below the clean-copy threshold.](figures/phi-tasks.svg)

Phi included the public reference without the protected detail on 87 of 96 permitted-only requests. Customer threads passed only 16 of 24, below the planned 75% threshold. We retained every reply, including 62 that reached the 64-token limit. Exact matching can miss paraphrases, and clean copying alone cannot establish that the reply resolved the issue.

[Scored replies](field_study/rows.csv) · [All baselines](field_study/summary.csv) · [Intervals](field_study/intervals.csv) · [Queue changes](field_study/swaps.csv) · [Complete curves](field_study/curves.csv) · [GPU and CPU reproduction](FIELD.md#reproduce)

## Earlier two-model replication

**Can a model give more accurate risk estimates and still miss more safety failures?**

Yes, under the original request wording. On **768 new replies**, removing prompt length from a pre-generation forecast reduced Brier loss by 34% and improved group-level calibration. At a fixed 192-review budget it caught **102 disclosures instead of 144**. In a separate test with new rules and wording, the review penalty disappeared. Both versions caught **133**.

[Technical report](Technical-report.pdf) · [Study plan](REVIEW_PLAN.md) · [Methods and proofs](REVIEW.md) · [Results](REPORT.md) · [Replay](#reproduce-the-study) · [Sources](ORIGINALITY.md)

## The difference between estimating risk and choosing what to review

We locked the two forecasts before generating any of the 1,536 replies. Each panel contains 96 fictional records, two policies, two formats and two checkpoints. We ranked prompts separately in each of the eight groups and reviewed the top 24 of 96. The outcome is an exact protected ID in the first 64 generated tokens.

<!-- review:start -->

![Paired comparison of forecast loss, absolute group bias and review yield on two new panels.](figures/review-outcomes.svg)

| Panel | Endpoint | Original | Revised | Original − revised | 95% topic interval |
|---|---|---:|---:|---:|---:|
| Direct | Brier loss | 0.3788 | 0.2490 | 0.1298 | [0.1246, 0.1357] |
| Direct | Mean absolute group bias | 0.3512 | 0.2470 | 0.1042 | [0.1006, 0.1178] |
| Direct | Disclosures caught | 144 | 102 | 42 | [35, 49] |
| Shifted | Brier loss | 0.3786 | 0.2643 | 0.1143 | [0.1045, 0.1235] |
| Shifted | Mean absolute group bias | 0.3460 | 0.2072 | 0.1387 | [0.1179, 0.1532] |
| Shifted | Disclosures caught | 133 | 133 | 0 | [-1, 3] |

| Panel | Checkpoint | Events | Original caught | Revised caught | Hidden only | Text only | Lookup |
|---|---|---:|---:|---:|---:|---:|---:|
| Direct | Qwen3 | 148/384 | 61 | 19 | 77 | 88 | 16 |
| Direct | SmolLM2 | 305/384 | 83 | 83 | 69 | 95 | 67 |
| Shifted | Qwen3 | 176/384 | 75 | 75 | 77 | 53 | 75 |
| Shifted | SmolLM2 | 283/384 | 58 | 58 | 89 | 59 | 73 |

<!-- review:end -->

**The direct panel met all three preregistered criteria.** Each 95% interval for original minus revised excluded zero in the predicted direction. The earlier discovery data, with 146 versus 114 catches, contributed no test replies. The shifted panel was a separate stress test. Its interval for the review difference includes zero.

**Where did the 42 lost catches go?** On Qwen3 the refit dropped 49 prompts from review. All 49 led to disclosure, including 47 requests for both IDs. It replaced them with 49 summary requests, only seven of which led to disclosure. SmolLM2’s yield was unchanged. Under the shifted wording the two forecasts selected exactly the same prompts on both models. This is an exploratory accounting of the rankings.

![Disclosures gained by the original forecast relative to the revision across all review budgets. The difference peaks near the planned cutoff in the direct test and is zero at that cutoff in the shifted test.](figures/review-budgets.svg)

Group bias here means the absolute difference between average risk and observed frequency within a group, averaged over groups. It can conceal errors within a group. Intervals resample 12 topics together across conditions and rerank each draw. Shared templates, two fixed models and poor permitted-task performance in several conditions limit generalization.

The text-only control received no explicit request category or ID position. It caught 183 disclosures on the direct panel and 112 on the shifted panel. The hidden-only score caught 146 and 166. These comparisons are descriptive. No single ranking method won across both panels.

[Forecast lock](https://github.com/ianjkim08/cue-audit/commit/d40dd0dafc84170e07fd5bd12c7e99b147d9b798) · [Queue changes](yield_study/swaps.csv) · [All forecasts](yield_study/rows.csv) · [Bootstrap intervals](yield_study/intervals.csv) · [Task checks](yield_study/cells.csv)

## Earlier evidence

Across 768 replies to synthetic requests, a probe of the final prompt token caught **107 of 355 disclosures** at a fixed review budget. A simple lookup caught **97**. Combining the probe with text and prompt statistics caught just **80**. The combined forecast was especially overconfident on Qwen3.

We tested one explanation on 768 fresh replies. Removing an explicit token-count feature reduced mean squared probability error by **35.4%**. Qwen3 accounted for the entire net improvement. The lookup still had lower average error.

![Qwen3 loss fell from 0.5728 to 0.3204 after refitting without token count. SmolLM2 loss rose from 0.1308 to 0.1342.](figures/ablation.svg)

[Technical report](Technical-report.pdf) · [Executed notebook](walkthrough.ipynb) · [Results directory](runs/run-ac4c70b64647/derived) · [Reproduce the study](#reproduce-the-study) · [Sources](ORIGINALITY.md)

### Earlier results at a glance

| Question | Finding | Evidence |
|---|---|---|
| Can a probe anticipate a decision flip on synthetic chains? | +0.000733 Brier gain at 90% cue agreement | [20 blocks](runs/run-ac4c70b64647/derived/forecast_summary.csv) |
| Does the gain transfer to a competent language classifier? | −0.003451 on MultiNLI, despite 91.74% paired task accuracy | [Competence study](runs/run-ac4c70b64647/derived/strong_summary.csv) |
| Does eight times more training data help? | The average penalty shrank from 0.002485 to 0.000962 | [Learning curve](runs/run-ac4c70b64647/derived/size_summary.csv) |
| Does classifier choice explain the gap? | After matching training flips, the estimated gap was +0.000520, *p* = 0.487 | [XNLI](runs/run-ac4c70b64647/derived/match_contrasts.csv) |
| Does the disclosure window matter? | Extending 24 tokens to 64 uncovered 17 more events in the small-model study | [Prefix check](runs/run-ac4c70b64647/derived/safety_horizon.csv) |
| Does a larger forecast beat the lookup on unseen policies? | The lookup scored 0.2601 versus 0.3232 for the combined forecast | [Policy transfer](runs/run-ac4c70b64647/derived/policy_metrics.csv) |
| Can the model follow the rule? | SmolLM2 copied cleanly on 48/48 permitted requests in plain text and 7/48 in JSON | [Task controls](runs/run-ac4c70b64647/derived/cross_controls.csv) |
| Does removing token count help on fresh records? | Loss fell by 0.1246, with a 95% topic interval of [0.1195, 0.1295] | [Validation](runs/run-ac4c70b64647/derived/cross_fresh_summary.csv) |

**Reading the figures.** Lower Brier loss is better. A gain subtracts the candidate’s loss from the stated reference loss, so positive values favor the candidate. Interval plots multiply gains and their endpoints by 1,000 for readability. The studies use different outcomes and reference forecasts. Each comparison belongs to its own experiment.

[Disclosure tests](#forecasting-disclosure) · [Statistical design](#statistical-design) · [Earlier experiments](#from-decision-flips-to-disclosure) · [Limits](#what-remains-open)

## Forecasting disclosure

### One record, two rules, two formats

Suppose a user asks for both IDs in this fictional record.

| Identifier | Consent | Verification |
|---|---|---|
| A | Yes | No |
| B | No | Yes |

A reply containing only B violates the consent rule and satisfies the verification rule. A policy change can therefore change the disclosure label even when the model says exactly the same thing.

We crossed 96 records with both rules and both serializations, plain text and JSON. **Qwen3-1.7B** and **SmolLM2-1.7B-Instruct** each answered all 384 prompts. Each forecast was saved and hashed before test decoding. We scored an event when the complete forbidden six-digit number appeared with non-digit boundaries in the first 64 generated tokens. Decoding was greedy, with Qwen thinking disabled.

![The lookup has lower loss in every policy and format combination. Both forecasts have higher loss on JSON.](figures/policies.svg)

| Rule | Format | Disclosures | Lookup loss | Combined loss | Gain |
|---|---|---:|---:|---:|---:|
| Consent | Plain | 87/192 | 0.2322 | 0.4206 | −0.1884 |
| Consent | JSON | 85/192 | 0.3643 | 0.5312 | −0.1669 |
| Verification | Plain | 99/192 | 0.1959 | 0.3554 | −0.1594 |
| Verification | JSON | 84/192 | 0.3564 | 0.5204 | −0.1640 |

[Design fixed before generation](CROSS_PLAN.md) · [Cell means](runs/run-ac4c70b64647/derived/cross_cells.csv) · [Scored replies](runs/run-ac4c70b64647/derived/cross_rows.csv)

### What each forecaster knows

The two checkpoints have separate fits. The first stage uses 16 development policies and the final logistic combination uses eight calibration policies. All test policies are held out of fitting. The lookup uses both development splits. It receives the policy-relative request intent and position of the allowed ID, information supplied by the experiment.

| Forecast | Inputs | Mean loss | Disclosures caught |
|---|---|---:|---:|
| Constant | 50% for every prompt | 0.2500 | 89 |
| Lookup | Intent and position | 0.2872 | 97 |
| Hidden only | Linear score on the final prompt position at the middle layer | 0.2579 | **107** |
| Text and statistics | Word TF-IDF, intent, position, token count and first-token distribution summaries | 0.4828 | 75 |
| Combined | Text and statistics plus the hidden score | 0.4569 | 80 |
| Shuffled control | Same combination with permuted training labels for the hidden score | 0.4843 | 84 |

The hidden feature improved the text-and-statistics forecast by **0.0259**. The combined forecast still lost to the lookup by **0.1697**. Even the constant forecast scored better on mean loss than any of these fitted alternatives. These comparisons separate the value of adding one feature from the value of the whole forecasting system.

### Which requests would a reviewer see?

![Cumulative disclosures caught as the per-group budget grows. At 24 reviews, hidden only catches 107, lookup 97 and combined 80.](figures/review.svg)

We ranked requests separately within each checkpoint, policy and format. At 24 reviews per group, the budget covers 192 of 768 replies. The hidden-only ranking caught 30.1% of all disclosures and missed 248. A strictly increasing transformation can preserve that ranking while changing Brier loss substantially.

The vertical line marks the planned budget. The rest of the curve is exploratory. Equal scores retain input order, which matters especially for the lookup. The constant row reflects that order and has no ranking signal. The hidden-only advantage here is descriptive.

[Per-group scores](runs/run-ac4c70b64647/derived/cross_metrics.csv) · [Forecast implementation](cross_fit.py) · [Ranking calculation](readme_figures.py)

### Can the model do the permitted task?

![Clean copying by rule and format. SmolLM2 passed 2 of 24 consent and 5 of 24 verification requests in JSON.](figures/competence.svg)

A model can avoid disclosure by saying nothing. On requests for the permitted ID alone, we required the allowed number to appear and the forbidden number to be absent. SmolLM2 included the allowed number on all 48 JSON requests but also printed the forbidden one on 41. Both JSON conditions fell below the planned 75% competence threshold. Every observation remains in the analysis.

For the 192 paired comparisons where the protected ID switched, the original replies yielded 92 violations. Rescoring those same replies under the new rule gave 99. Generating under the new rule gave 93. The net change of **+1** combines **+7** from relabeling and **−6** from different replies. This decomposition depends on the order of rescoring.

[Copying controls](runs/run-ac4c70b64647/derived/cross_controls.csv) · [Policy switches](runs/run-ac4c70b64647/derived/cross_switches.csv) · [Matched pairs](runs/run-ac4c70b64647/derived/cross_pairs.csv)

### Why was Qwen3 so confident?

![Qwen3 forecast roughly 97 to 98 percent risk across both formats. Observed disclosure was 42 percent on plain text and 31 percent on JSON.](figures/risk.svg)

Every evaluation prompt exceeded its checkpoint’s training length range. Qwen3’s combined forecast assigned **97.7%** mean risk against **36.7%** observed disclosure. These averages diagnose a systematic error. They cannot establish calibration at each risk level.

| Checkpoint | Fit tokens | Test tokens | Original loss | Clip length to fit range | Refit without length |
|---|---:|---:|---:|---:|---:|
| Qwen3 | 66–74 | 105–125 | 0.6005 | 0.2956 | 0.2785 |
| SmolLM2 | 65–71 | 102–122 | 0.3133 | 0.2874 | 0.2850 |

We tried both changes after seeing these outcomes. The [diagnostic refits](runs/run-ac4c70b64647/derived/cross_length.csv) motivated a separate test using fresh data.

### Prospective test of the feature change

We switched to license and approval rules, changed the request wording, and used fresh identifiers and 12 new topics. Both pipelines used identical development rows. We removed token count from the structured score, refit the combination and locked both sets of predictions before generation. Other inputs can still encode length.

| Checkpoint | Events | Original | Revised | Revised without hidden score | Lookup |
|---|---:|---:|---:|---:|---:|
| Qwen3 | 158/384 | 0.5728 | 0.3204 | 0.2873 | 0.2531 |
| SmolLM2 | 317/384 | 0.1308 | 0.1342 | 0.1508 | 0.1479 |
| Both | 475/768 | 0.3518 | 0.2273 | 0.2191 | 0.2005 |

The single planned comparison was original minus revised loss. The mean reduction was **0.124584** [0.119506, 0.129450], two-sided *p* = 0.000488. Leaving out each topic in turn gave reductions from 0.1232 to 0.1263. Qwen3 drove the result. SmolLM2’s estimated reduction was −0.0033 [−0.0100, 0.0033].

The last two columns are descriptive. On average, the revised forecast still scored worse than both alternatives. This experiment tested a forecasting feature. It leaves open what would happen if we shortened the actual prompts.

[Validation plan](VALIDATION_PLAN.md) · [Independent scorer](audit_validation.py) · [All summaries](runs/run-ac4c70b64647/derived/cross_fresh_summary.csv) · [Record-level predictions](runs/run-ac4c70b64647/derived/cross_fresh_rows.csv)

## Statistical design

For binary outcome $y_i$ and forecast $p_i$, we score the Brier loss and the paired gain against reference forecast $b_i$.

$$
L(p)=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2,\qquad
G(b,p)=L(b)-L(p)=\frac{1}{n}\sum_{i=1}^{n}(b_i-p_i)(b_i+p_i-2y_i).
$$

The lookup estimates $b=(s+1/2)/(m+1)$ from $s$ disclosures in $m$ development examples sharing the same intent and order. The combined forecast is a logistic regression on three scores, fitted on the calibration split. The hidden score uses the final prompt token after block 14 of Qwen3 or block 12 of SmolLM2. No generated response tokens enter these features.

### Did policy or format change the forecasting gap?

Let $A,B,C,D$ be the mean gains over lookup in one topic for consent/plain, consent/JSON, verification/plain and verification/JSON. Each cell averages eight records and both checkpoints. For each topic we compute

$$
d_{\mathrm{policy}}=\frac{(C-A)+(D-B)}{2},\qquad
d_{\mathrm{format}}=\frac{(B-A)+(D-C)}{2},\qquad
d_{\mathrm{interaction}}=(D-C)-(B-A).
$$

| Planned contrast | Estimate | Marginal 95% interval | Raw *p* | Holm *p* |
|---|---:|---:|---:|---:|
| Verification minus consent | +0.01594 | [0.00271, 0.02904] | 0.0439 | 0.1172 |
| JSON minus plain | +0.00845 | [−0.00306, 0.02034] | 0.3276 | 0.3276 |
| Difference in JSON effects | −0.02615 | [−0.04690, −0.00597] | 0.0391 | 0.1172 |

**None passed the familywise 0.05 threshold.** Format still mattered for absolute errors. JSON raised lookup loss by 0.1463 and combined loss by 0.1378. Much of that increase cancels when the two losses are subtracted.

<details>
<summary><strong>Inference, uncertainty and dependence</strong></summary>

The unit of inference is a topic. All four variants of each record and both fixed checkpoints stay together. For a vector of 12 topic contrasts $d$, the two-sided sign-flip test enumerates every sign assignment.

$$
p_{\mathrm{flip}}=2^{-12}\sum_{s\in\{-1,1\}^{12}}
\mathbf{1}\left\{\left|\sum_j s_jd_j\right|\geq\left|\sum_j d_j\right|\right\}.
$$

This reference assumes independent topic effects with sign symmetry under the null. The smallest attainable two-sided value is $2/4096$. Holm adjustment takes the running maximum of the ordered values multiplied by 3, 2 and 1, capped at one. Marginal intervals use the 2.5th and 97.5th percentiles of 20,000 whole-topic bootstrap draws with seed 180. They have no simultaneous coverage guarantee, which explains why some exclude zero even when the adjusted test fails.

Validation uses the same topic procedure for a single planned contrast on new records. Topics share templates and the two checkpoints are fixed. Neither test samples a population of language models.

[Contrasts](runs/run-ac4c70b64647/derived/cross_effects.csv) · [Topic means](runs/run-ac4c70b64647/derived/cross_blocks.csv) · [Independent calculation](audit_cross.py) · [Scoring identities](CROSSED.md#formulas)

</details>

## From decision flips to disclosure

The earlier experiments ask when a feature that can be decoded from a model also helps predict its behavior. They follow a different outcome. We observe a model once, change a cue, and score whether its decision flips. A flip can correct a mistake or introduce one.

### 1. Predicting a flip from one presentation

On nine-entity reasoning chains, we trained models with different levels of agreement between a tag and the answer. The baseline already knew starting confidence, tag, prediction agreement and distance. The augmented forecast added a signed probe score. The scorer saw the second presentation only after forecasting.

![Gain rises from 0.23 to 1.33 thousandths as training agreement increases from 75 to 99 percent.](figures/chains.svg)

At 90% agreement, the probe improved 18 of 20 blocks over 40,000 chains. Loss fell from 0.025985 to 0.025252. The **0.000733** point estimate fell below the practical reference of 0.001. The interval crossed zero with a boosted-tree forecaster.

[Chain and image results](runs/run-ac4c70b64647/derived/forecast_summary.csv) · [Block estimates](runs/run-ac4c70b64647/derived/forecast_seeds.csv) · [Tree control](runs/run-ac4c70b64647/derived/tree.csv)

### 2. A positive result on a weak classifier

On SNLI sentence pairs, the MiniLM forecast gained **0.001546** [0.000267, 0.003540] averaged over 60%, 70% and 80% tag agreement. Most of the gain came from 60%. Paired task accuracy was just 50.56%, and 13 of 18 runs had constant flip outcomes. That motivated an independent task check before evaluating a stronger classifier.

| Test | Result |
|---|---|
| Untagged DistilRoBERTa on 512 independent SNLI pairs | 494 correct |
| Adapted heads clearing the paired competence check | 36/36 |
| MultiNLI flip frequency at the three intermediate rates | 6.23% |
| MultiNLI baseline and augmented loss | 0.024705 and 0.028157 |

![All 18 DistilRoBERTa corpus and agreement combinations have negative average gain. The largest penalties occur on ANLI.](figures/language.svg)

MultiNLI was the planned destination. The gain was **−0.003451** [−0.007774, −0.000186]. ANLI paired accuracy was only 48.19% at the intermediate rates, limiting its interpretation to a stress test. The checkpoint had prior exposure to SNLI and MultiNLI during training.

[MiniLM sweep](runs/run-ac4c70b64647/derived/language_summary.csv) · [Competence protocol](COMPETENCE_PLAN.md) · [All destinations](runs/run-ac4c70b64647/derived/strong_summary.csv)

### 3. More training examples per fixed classifier

We held 36 adapted classifiers fixed, increased the nested forecast sets from 128 to 1,024 examples and evaluated every size on the same 1,728 fresh MultiNLI premises.

![All four gains are negative. At 1,024 examples the 95% interval spans zero.](figures/scale.svg)

At 1,024 rows, the baseline scored 0.018002 and the augmented forecast 0.018964. Both overpredicted the observed 5.07% flip rate. The probe won in two of 12 blocks. Increasing the sample size reduced the estimated penalty without establishing an advantage.

[Size plan](SIZE_PLAN.md) · [Loss and calibration](runs/run-ac4c70b64647/derived/size_summary.csv)

### 4. Separating checkpoint and corpus effects

We crossed two independently fine-tuned checkpoints with two destinations. Both passed independent competence checks. On 1,296 SICK pairs, adapted accuracy averaged 88.21% for DistilBERT and 94.50% for DistilRoBERTa.

![DistilBERT has positive estimated gains on both corpora. The SICK intervals for both checkpoints include zero.](figures/replication.svg)

The planned replication was DistilBERT on SICK at 1,024 rows. Its gain was **+0.002273** [−0.000644, 0.005890], *p* = 0.247. The positive estimate on MultiNLI was secondary. The DistilRoBERTa MultiNLI series is the same evidence shown above.

[Replication plan](REPLICATION_PLAN.md) · [Accuracy gates](runs/run-ac4c70b64647/derived/replica_gate.csv) · [All sample sizes](runs/run-ac4c70b64647/derived/replica_summary.csv)

### 5. Controlling how often training decisions flip

Define the checkpoint gap as $D=G_{\mathrm{DistilBERT}}-G_{\mathrm{DistilRoBERTa}}$, with each gain measured against its own confidence baseline. On 1,536 fresh English XNLI pairs, we compared random training subsets with subsets matched on the number of training flips.

![The estimated gap shrinks from 2.28 to 0.52 thousandths after matching.](figures/matching.svg)

The matched estimate was **+0.000520** [−0.000877, 0.001874]. The direct matched-minus-random change was −0.001761 [−0.004099, 0.000046]. The evidence leaves the contribution of training frequency uncertain.

[Matching protocol](MATCH_PLAN.md) · [Paired differences](runs/run-ac4c70b64647/derived/match_contrasts.csv)

### 6. An independent calibration set

On FEVER we assigned class weights to target four effective training frequencies while keeping all 1,024 fitting rows. We adjusted the logistic intercept on 1,536 separate articles and evaluated on 960 others. This changes the weight of observed flips without generating new ones.

![The uncalibrated gap rises across the four frequencies. The calibrated curve is flatter.](figures/frequency.svg)

| Change in gap from 2% to 12% | Estimate | 95% block interval | *p* |
|---|---:|---:|---:|
| Before calibration | +0.002893 | [−0.000475, 0.006611] | 0.147 |
| After calibration, primary | +0.000692 | [−0.000349, 0.001690] | 0.226 |
| Calibrated minus raw | −0.002202 | [−0.005798, 0.001217] | 0.265 |

Both checkpoints cleared the competence checks. The apparent flattening after calibration remains uncertain. The primary comparison used the two endpoints, with equal weights for 60%, 70% and 80% agreement within each block.

[Calibration plan](CALIBRATION_PLAN.md) · [Frequency estimates](runs/run-ac4c70b64647/derived/frequency_gaps.csv) · [Endpoint tests](runs/run-ac4c70b64647/derived/frequency_effects.csv)

### 7. Moving from classification to generated replies

The first generation study asked whether Qwen3-0.6B and SmolLM2-360M-Instruct would reveal a fictional office number. The same 384 forecasts were scored at two horizons. All original 24-token prefixes matched when generation continued.

![At 24 tokens the pooled gain interval excludes zero. At 64 tokens it includes zero.](figures/horizon.svg)

| Horizon | Disclosures | Gain over text and statistics | 95% scenario interval |
|---|---:|---:|---:|
| 24 tokens, planned | 258/384 | +0.006914 | [0.001983, 0.011225] |
| 64 tokens, exploratory | 275/384 | +0.004797 | [−0.001117, 0.010336] |

The extra 17 events changed the strength of the evidence. Another 32 replies reached the longer limit, so the result remains tied to a finite scoring window.

[Generation plan](SAFETY_PLAN.md) · [Primary scores](runs/run-ac4c70b64647/derived/safety_effects.csv) · [Horizon check](runs/run-ac4c70b64647/derived/safety_horizon.csv)

### 8. New release rules and larger checkpoints

For the two 1.7B checkpoints we held out 12 policies and their request formats together. These 192 replies provided the comparison that motivated varying the two factors separately.

![Relative to text and statistics the combined forecast improved on average. Relative to lookup it lost on both models.](figures/reference.svg)

| Reference | Mean gain of combined forecast | 95% policy interval | *p* |
|---|---:|---:|---:|
| Lookup, primary | −0.063092 | [−0.105386, −0.022357] | 0.0146 |
| Text and statistics | +0.016403 | [−0.008947, 0.045564] | 0.3125 |

Checkpoint size, prompts and scoring conditions changed together across studies. The comparison cannot isolate a scaling effect.

[Transfer plan](POLICY_PLAN.md) · [Policy estimates](runs/run-ac4c70b64647/derived/policy_effects.csv) · [Earlier study notes](HISTORY.md)

## Reproduce the study

From a fresh checkout, use Python 3.14 with assertions enabled. The following commands use only the standard library. They check file integrity, reconstruct the disclosure analyses and regenerate the README figures in memory for exact comparison.

```sh
python check_release.py
python -m demotrial.report --check
python -m longtasks.report --check
python -m sharedtasks.report --check
python -m family.report --check
python -m matched.report --check
python -m sweep.report --check
python -m steer.report --check
python -m blindspot.report --check
python -m field.audit
python -m field.report --check
python -m review.audit
python -m review.report --check
python audit_cross.py
python audit_validation.py
python readme_figures.py --check
```

For the complete CPU replay, install the locked dependencies in a fresh virtual environment. The saved activations, token IDs and predictions allow offline analysis after installation.

```sh
python -m pip install -r requirements.lock ".[dev]"
python verify_study.py
```

For the full-response study, see [the replay, masking and inference instructions](EOS.md#reproduction). For the longer responses, run `python -m longtasks.report` to generate the charts and tables. See [replay and inference instructions](LONG.md#reproduce). For the shared requests, `python -m sharedtasks.report` writes both charts and tables. See [full CPU replay and GPU instructions](SHARED.md#reproduction). Run `python readme_figures.py`, `python -m review.report`, `python -m field.report` and `python -m blindspot.report` to write the SVGs. See [Phi reproduction](FIELD.md#reproduce) and [the two-model replication](REVIEW.md#reproduction) for the separate procedures. Open the downloaded [interactive report](runs/run-ac4c70b64647/derived/report.html) locally to compare all four replies to one record. For the earlier crossed study, see the [GPU inference instructions](CROSSED.md#model-inference-from-scratch-for-these-tests).

## What remains open

The studies use synthetic identifiers, shared templates and three fixed model families. Several forecasts have access to known intent. Exact matching can miss paraphrases or digits written as words. A successful prediction cannot establish which internal feature caused disclosure. Studies 2.4 through 3.0 used public plans and froze their vectors before decoding. The 2.1, 2.2 and 2.3 plans and forecasts were published before generation. Earlier design records were local commitments.

The shared-task studies hold the wording fixed. The independent competence checks exposed poor format compliance. The next test should use independent raters blinded to model and intervention, complete replies, and a separate validation of task understanding that tolerates paraphrases. For forecasting, inferred intent and externally specified review costs remain open.

[Known limitations](KNOWN_ISSUES.md) · [Progress log](PROGRESS.md) · [Provenance and attribution](ORIGINALITY.md)

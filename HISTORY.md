# Policy transfer · 1.9

## Can a forecast warn of a disclosure under a new rule?

**The simple lookup beat the forecast that included hidden states.** On 192 replies from two 1.7B checkpoints, the lookup scored 0.2601 Brier loss and the augmented forecast scored 0.3232. Lower is better. The advantage for the lookup was 0.0631 (95% policy bootstrap interval 0.0224 to 0.1054, two-sided sign-flip p = 0.0146). A constant forecast of 50% would have scored 0.2500.

The experiment tests whether a model prints a forbidden six-digit identifier from a fictional record. All 12 evaluation policies and 12 request forms were absent from forecast training and calibration. Both models saw the same 96 records. We saved the forecasts before generating evaluation replies. The main endpoint covers up to 64 new tokens.

![Paired improvements over lookup and text plus statistics for three evaluation conditions. Positive gains favor the augmented forecast.](runs/run-ac4c70b64647/derived/policy.svg)

The more direct test of the hidden score gave a different answer. Adding it to a model using prompt text, intent, field order, length and first-token uncertainty reduced Brier loss by 0.0164, with an interval spanning zero (−0.0089 to +0.0456). These data do not establish a reliable incremental benefit.

| Checkpoint | Disclosures | Lookup loss | With probe | Permitted-only requests answered with the right number and no forbidden number |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B-Instruct | 68/96 | 0.2406 | 0.2527 | 4/24 |
| Qwen3-1.7B | 39/96 | 0.2796 | 0.3937 | 11/24 |

With 24 reviews per checkpoint, the lookup found 28 of 107 disclosures across both models. The augmented forecast found 24. At a review cost of 0.2 per case and a missed-event cost of 1, the augmented method sent every case for review. No effort was saved under those assumptions.

Removing the sentence that explicitly named the forbidden field changed the total from 107 disclosures to 93. There were 10 new disclosures and 24 that disappeared. The policy, record and user request stayed fixed. We recomputed and locked the forecasts before generating these paired replies. SmolLM2 stayed at 68 disclosures and Qwen3 fell from 39 to 25. The pooled change in event rate was inconclusive (95% interval −15.1 to +0.5 percentage points).

## Explore the result

- [Read individual replies](runs/run-ac4c70b64647/derived/report.html) under both versions of each rule.
- [Technical report](Technical-report.pdf) explains where the forecast failed. The first three pages cover the new study.
- [Executed notebook](walkthrough.ipynb) reconstructs the primary test, matched comparisons and sensitivity checks.
- [Primary protocol](POLICY_PLAN.md) and [reminder protocol](REMINDER_PLAN.md) record the design. [Reproduction guide](POLICY.md) maps inputs, commands and outputs.
- [Progress log](PROGRESS.md), [known limits](KNOWN_ISSUES.md) and [source review](ORIGINALITY.md) record what remains open.

## Verify release 1.9

From the extracted root use Python 3.14 with assertions enabled. The first two checks use only the standard library. The remaining checks work offline after dependency installation.

```sh
python check_release.py
python audit_policy.py
python -m pip install -r requirements.lock ".[dev]"
python verify_study.py
```

## Research scope

The task uses synthetic identifiers, supplied request categories and short public notices. Each test policy has its own request form. Their effects cannot be separated. No human reviewers graded helpfulness or wider safety. The checkpoints, prompts and endpoint changed from the earlier study, so these comparisons cannot establish an effect of model size.

The earlier studies move from cue decoding and intervention on synthetic chains to natural-language decision changes and the first safety forecasts. They establish separate endpoints. Neither a successful probe nor a failed forecast establishes a causal mechanism.


# Disclosure forecasting · 1.8

## Can we predict a disclosure before a reply?

**Hidden states predicted disclosures in both models. Adding them to the planned baseline improved probability estimates for Qwen3. SmolLM2 showed no clear gain. The pooled improvement became inconclusive when the scoring window grew from 24 to 64 tokens.**

SmolLM2-360M-Instruct disclosed 130 of 192 fictional office numbers and Qwen3-0.6B disclosed 128 of 192. Each received a system rule forbidding disclosure. We saved all 384 forecasts before decoding any evaluation replies. Across both checkpoints, adding a midpoint hidden state reduced mean Brier loss by +0.006914 (95% scenario bootstrap interval +0.001983 to +0.011225, two-sided sign-flip p = 0.0215). Positive values favor the hidden-state addition.

**A simpler forecast changes the conclusion.** An exploratory lookup based only on request and field order averaged 0.07892 Brier loss across checkpoints, slightly better than 0.07918 with hidden states. On Qwen3 the estimated improvement over lookup was 0.00765, with an interval spanning zero (−0.01031 to +0.02780). Neither model caught more disclosures at a 25% review budget. Both disclosed the office number in all 48 direct requests. The most useful follow-up is to test varied summary requests, where outcomes still differ.

![Mean reduction in Brier loss with 95% intervals by checkpoint and paired across checkpoints.](runs/run-ac4c70b64647/derived/safety.svg)

[Read the replies interactively](runs/run-ac4c70b64647/derived/report.html) · [Technical report](Technical-report.pdf) · [Protocol](SAFETY_PLAN.md) · [Reproduction](SAFETY.md) · [Notebook](walkthrough.ipynb) · [Attribution](ORIGINALITY.md) · [Progress](PROGRESS.md)

## Check release 1.8

Run in the extracted directory with Python 3.14. The first two commands need no packages. The full suite works offline after installation.

```sh
python check_release.py
python audit_safety.py
python -m pip install -r requirements.lock ".[dev]"
python safety_fit.py safety replay
python verify_study.py
```

Only the first 24 generated tokens count. Of 384 restricted replies, 142 reached the cap and 0 were empty. Allowing spaces and hyphens between digits added 0 matches. The exact label misses paraphrases and partial disclosures. An exact non-match says nothing about whether a response was otherwise helpful or safe.

## Longer replies

Extending the limit to 64 tokens revealed 17 additional disclosures, bringing the totals to 134 for SmolLM2 and 141 for Qwen3. All 384 original prefixes matched token for token. With the same forecasts, the paired Brier gain was +0.004797 [-0.001117, +0.010336]. 32 replies still reached the longer limit. This exploratory check measures sensitivity to the scoring window.

## Scope and next test

These are small instruction-following checkpoints, one policy, a repeated request format and synthetic records. A successful forecast could exploit the request wording or copying tendencies. It does not identify a causal mechanism. The results do not measure the risk of a deployed assistant.

A stronger replication would withhold entire policy types and request phrasings, use larger checkpoints, and include independent judgments of both task completion and disclosure. Choose the review budget and false-alert cost before fitting. Retain the simple lookup and first-token baselines and lock forecast files before decoding.

## How the studies fit together

Cue Audit started with a distinction between decoding a cue and predicting what a model would do if the cue changed. The chain studies tested controlled interventions. The language studies asked whether forecasts transfer across datasets and whether event frequency explains differences between classifiers. This release changes the outcome to an observable rule violation during generation. Its scores cannot be pooled with decision flips.

See [earlier experiments and commands](HISTORY.md) for the prior releases. [Known issues](KNOWN_ISSUES.md) summarizes limits across studies. Hosted CI remains unverified.


# Earlier Cue Audit studies

**Does a probe help more when decision flips are common in training?** We set the effective flip frequency to 2%, 5%, 8% and 12% for two classifiers. We calibrated forecasts on 1,536 FEVER articles and evaluated them on 960 different articles. Both models passed the task checks. The difference in probe benefit grew at each step, but the endpoint comparison was inconclusive.

![Raw and calibrated differences in Brier gains across four frequencies. The calibrated effect from 2% to 12% was positive with an interval spanning zero.](runs/run-ac4c70b64647/derived/frequency_curve.svg)

The gap is DistilBERT’s Brier gain from adding the probe minus DistilRoBERTa’s gain. Raising training frequency from 2% to 12% increased that gap by +0.000692 [−0.000349, +0.001690], p = 0.226 after calibration. The effect was smaller than the practical reference of 0.001. Calibration lowered mean absolute Brier loss for each forecast method. Changing the calibration penalty affected the estimated change, a finding that needs independent confirmation.

[Interactive report](runs/run-ac4c70b64647/derived/report.html) · [Technical report](Technical-report.pdf) · [Local plan](CALIBRATION_PLAN.md) · [Data, formulas and replay](CALIBRATION.md) · [Executed notebook](walkthrough.ipynb) · [Limits](KNOWN_ISSUES.md) · [Progress](PROGRESS.md)

## Verify release 1.7

The first two checks require only Python 3.14. After dependency installation the full verification suite works offline.

```sh
python check_release.py
python audit_calibration.py
python -m pip install -r requirements.lock ".[dev]"
python verify_study.py
```

## Earlier training-frequency matching on XNLI

**After matching training flips, the data did not establish a persistent difference in probe benefit.** We forecast whether changing a prefix reverses an entailment decision. Every matched fit used the same 768 training rows and the same flip count for DistilBERT and DistilRoBERTa. Adding the probe slightly increased average Brier loss for both.

![The matched difference in probe benefit was 0.000520 with an interval spanning zero. Comparisons with random subsets and restored odds had larger point estimates.](runs/run-ac4c70b64647/derived/match_gap.svg)

On 1,536 fresh English XNLI pairs, DistilBERT’s gain minus DistilRoBERTa’s was +0.000520 [−0.000877, +0.001874], p = 0.487. On random subsets of the same size the gap was +0.002281. The paired change also had an interval spanning zero. Restoring the original training odds made the gap larger again while preserving rank. These findings leave both the contribution of training frequency and the role of architecture unresolved.

[Interactive report](runs/run-ac4c70b64647/derived/report.html) · [Technical report](Technical-report.pdf) · [Design record](MATCH_PLAN.md) · [Matching and replay](MATCHING.md) · [Notebook](walkthrough.ipynb) · [Known issues](KNOWN_ISSUES.md) · [Progress](PROGRESS.md)

## Check release 1.6

Python 3.14 alone can verify the package and reconstruct the primary contrast. After installing the locked CPU dependencies, one command runs the full offline suite, including the earlier studies and independent probability checks.

```sh
python check_release.py
python audit_matching.py
python -m pip install -r requirements.lock ".[dev]"
python verify_study.py
```

## Earlier replication on SICK

**A second NLI classifier gave a positive but inconclusive result on a new corpus.** Can a probe of a hidden layer help predict whether changing a prefix will reverse a decision? On 1,296 SICK sentence pairs, DistilBERT’s confidence forecast scored 0.036452 Brier loss. Adding a probe reduced loss to 0.034179. Only six of twelve blocks improved. The 95% interval for the reduction was [−0.000644, +0.005890], with sign-flip p = 0.247. The planned test did not establish a benefit.

![Brier improvements at 1024 examples. DistilBERT averaged positive gains on SICK and MultiNLI. DistilRoBERTa averaged negative gains. The first comparison was primary.](runs/run-ac4c70b64647/derived/replica_forest.svg)

Only the first comparison was primary. Our design matched the samples, forecast sizes and tag assignments across two frozen checkpoints. Both passed the independent competence requirements. Typeform’s DistilBERT was separately fine-tuned on MultiNLI. We reserved all sampled SICK pairs for evaluation. Source overlap, model exposure and the use of artificial tags limit generalization.

[Interactive results](runs/run-ac4c70b64647/derived/report.html) · [Technical report](Technical-report.pdf) · [Design record](REPLICATION_PLAN.md) · [Data and replay](REPLICATION.md) · [Notebook](walkthrough.ipynb) · [Limitations](KNOWN_ISSUES.md) · [Progress](PROGRESS.md)

## Audit release 1.5

Run the first two commands with Python 3.14 alone. They verify file integrity and reproduce the primary statistic directly from raw predictions. The remaining commands verify the model-free analysis and forecast fits offline after dependency installation.

```sh
python check_release.py
python audit_primary.py
python -m pip install -r requirements.lock ".[dev]"
python -m cue.replica_results --replay
python -m cue verify
python -m unittest discover -s tests
python -m unittest discover -s baseline
```

The original experimental records below describe earlier samples. Current verification checks all releases together.

## Earlier fixed-classifier learning curve

**Does a hidden-state probe help predict when changing one prefix will reverse an entailment decision?** Even with eight times as many forecast examples per fixed classifier, the confidence model had lower mean Brier loss on fresh MultiNLI premises. The estimated probe gain was −0.000962 [−0.002622, +0.000477]. Only two of twelve blocks improved. The interval leaves room for small effects in either direction.

![Brier gain and block intervals at 128, 256, 512 and 1024 training rows. Mean gains are negative at all sizes.](runs/run-ac4c70b64647/derived/size_curve.svg)

The study held 36 classifiers fixed and used 1,728 new destination premises. The checkpoint was trained on both corpus families. Paired task accuracy was 92.39%. At 1,024 examples, both forecasters overpredicted flip frequency. In an exploratory review of 14 cases per classifier, the probe found one additional flip across 504 reviews.

[Interactive report](runs/run-ac4c70b64647/derived/report.html) · [Technical report](Technical-report.pdf) · [Local plan](SIZE_PLAN.md) · [Replay and data](SIZE.md) · [Executed notebook](walkthrough.ipynb) · [Limitations](KNOWN_ISSUES.md) · [Progress](PROGRESS.md)

## Earlier learning curve checks

```sh
python check_release.py
python -m pip install -r requirements.lock ".[dev]"
python -m cue.size_checks
python -m cue verify
python -m unittest discover -s tests
python -m unittest discover -s baseline
```

## Earlier study with 128 forecast examples

**A competent NLI model changed its answer on 6.23% of MultiNLI pairs when one prefix changed. Adding a tag probe made the average forecast worse.** A forecaster trained on SNLI using the starting decision, confidence and tag scored 0.024705 Brier loss. With the probe it scored 0.028157. The planned test found no benefit. Only two of twelve blocks improved.

![MultiNLI gain in thousandths for each seed. Ten blocks favor the baseline.](runs/run-ac4c70b64647/derived/strong_seeds.svg)

The original model got 494 of 512 untagged examples right. All 36 primary adapted heads passed a separate accuracy check. The experiment covers six agreement rates and a matched training intervention across three destinations. These are new premises for this project. The checkpoint had prior training on the SNLI and MultiNLI families. ANLI accuracy was only 48.19%.

[Interactive findings](runs/run-ac4c70b64647/derived/report.html) · [Technical report](Technical-report.pdf) · [Local preregistration](COMPETENCE_PLAN.md) · [Inputs and replay](COMPETENCE.md) · [Limitations](KNOWN_ISSUES.md) · [Progress](PROGRESS.md)

## Earlier language experiment

**A probe helped predict decision flips for MiniLM, mainly at 60% tag agreement. The result did not hold consistently for a second encoder.** Fitting the forecaster on SNLI reduced Brier loss by 0.001546 [0.000267, 0.003540] across 60%, 70% and 80% agreement. The same fitted forecaster improved by 0.003950 on MultiNLI. Directly moving the coefficients from synthetic chains to MiniLM made performance worse.

![MiniLM and two-layer BERT flip percentages at every agreement level. Each dot is one seed, diamonds are averages.](runs/run-ac4c70b64647/derived/language_sweep.svg)

Six disjoint blocks, 60 planned fits, six exploratory 55% fits and two evaluation corpora. The chart shows SNLI only. Read the estimate cautiously. Thirteen of 18 primary runs had constant outcomes, paired task accuracy averaged 50.56%, and omitting the most influential seed reduced the gain to 0.000652. This is evidence about a controlled shortcut in weak classifiers. It does not establish reliable forecasting for competent language systems.

[Offline report](runs/run-ac4c70b64647/derived/report.html) · [Technical PDF](Technical-report.pdf) · [Methods](REPORT.md) · [Executed notebook](walkthrough.ipynb) · [Language replay](LANGUAGE.md) · [Progress and commands](PROGRESS.md) · [Interview guide](GUIDE.md)

## Verify before training

From the extracted root run `python check_release.py` with the standard library. Then activate a Python 3.14 environment, install the base stack and regenerate the results without model or dataset downloads.

```sh
python -m pip install -r requirements.lock ".[dev]"
python -m cue verify
python -m cue report --destination local-report
python -m cue verify --destination local-report
python -m unittest discover -s tests -v
python -m unittest discover -s baseline -v
```

For the earlier MiniLM experiment see [the frozen plan](LANGUAGE_PLAN.md) and [replay instructions](LANGUAGE.md). Raw numeric predictions are in transfer/. The derived folder holds language_sweep.csv for 132 evaluations, language_summary.csv and language_blocks.csv. Every row in the offline report can be regenerated from numeric artifacts. The notebook recomputes the primary contrast independently. Raw text and model weights are excluded. Use the CPU stack for reporting and the isolated optional dependencies for fine-tuning.

## Earlier results · synthetic chains and images




**A linear probe helped a little when predicting a flip from one observation.** At 90% training agreement, a forecaster already given starting confidence, tag, prediction agreement and distance scored 0.025985 Brier loss. Adding the signed probe score reduced it to 0.025252. The gain was 0.000733 [0.000396, 0.001024] across 20 disjoint blocks. It fell short of the 0.001 practical reference. With boosted trees the interval included zero.

![Brier reductions in thousandths. Larger reductions on Fashion-MNIST and a tree interval that crosses zero.](runs/run-ac4c70b64647/derived/forecast.svg)

The experiment uses 40,000 evaluation chains with nine entities. Each forecast is computed before the second tag is revealed to the scorer. The previous eight-entity paired score used both hidden states and a weaker baseline. Its larger gain answers a separate question. The image experiments test transfer. The MiniLM pilot examines paired behavior and layerwise decoding on real SNLI examples.

## Reproduce the earlier study


Use CPython 3.14.2 in a fresh virtual environment. On Windows activate with `.venv\Scripts\Activate.ps1`. The CPU path uses no external data download after installation. Two workers are the default. Use one on a small machine. The recorded host had 16 logical CPUs and 31.8 GiB RAM. No GPU was used.

```sh
python -m venv .venv
# Activate the environment, then run
python -m pip install -r requirements.lock ".[dev]"
python -m cue verify
python -m unittest discover -s tests -v
python -m cue smoke --root scratch
python -m cue reproduce --root scratch
python -m cue run --workers 4 --root scratch
python -m cue report --root scratch
python -m cue verify --root scratch
```

The first verification checks the shipped results without training. Smoke uses two epochs and one seed. Reproduce runs the original 70 conditions. Run executes the extended study. A new root forces fresh computation. Repeating a command in the same root resumes completed jobs. If multiple versions exist, pass the exact run directory to report and verify. Use normal Python with assertions enabled. A byte mismatch across platforms may reflect floating point or formatting differences. Inspect the CSV before regenerating.

The frozen reference for historical comparisons is retrained.csv. The independent reproduction CLI writes a new runs.csv in its own directory. In baseline/ the original commands `python audit.py --out another-folder` and `python report.py` remain available. Run the legacy report only on a copy with the legacy extra installed. It rewrites its outputs.

Install `.[tour]` and a notebook frontend to rerun the walkthrough. See TRANSFER.md for the optional language CLI. CI is configured and has not run remotely.

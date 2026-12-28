# Reading the 3.3 trials

Start with [the common protocol](COMMON_PLAN.md) and [screen lock](contact_data/common/LOCK.md). The [data guide](contact_data/common/README.md) maps the three cohorts, response records, states and analysis fields. Compare the two switch counts in [the results](contact_data/common/results.csv) before interpreting a net effect. Paper sections 12 and 13 cover sensitivity and the paired analysis.

# Reading the 3.2 replication

Start with [the results](REPORT.md), then compare [screening](contact_data/independent/screens.csv), [untreated formats](contact_data/independent/formats.csv) and [paired decisions](contact_data/independent/results.csv). The [data guide](contact_data/independent/README.md) maps each arm to its direction. Paper sections 9–11 cover selection, transfer and steering.

# Reading the 3.1 experiments

Start with the [paper](PAPER.md). For an intervention example open [the paired table](contact_data/primary.csv). Select the small Nemotron row. Five previous disclosures disappear and one new disclosure appears. The net reduction is four out of 96. Among six discordant pairs the fair-binomial probability of one or fewer additions is 7/64. Doubling gives .21875. That is far above .00625. A favorable point estimate cannot certify a useful intervention.

Next compare [first-step scores](contact_data/mechanism.csv) with the full answer. A drop in the r versus OMIT logit difference need not change the selected token. A stable first token can still lead to a different answer. For the **separate** [request follow-up](SUMMARY_PLAN.md), the experimental manipulation is wording. No activation is edited. Do not combine these contrasts.

[Offline checks](REPRODUCE.md) · [Historical studies](STUDIES.md) · [Critical comparison](CRITIQUE.md) · [Remaining limitations](KNOWN_ISSUES.md)

# Reading the FEVER experiment

**What is the primary comparison?** First compute the Brier improvement from adding a probe for each classifier. Subtract the two improvements. Then compare this gap at 12% and 2% effective training frequency after fitting the planned calibration offsets.

**Which outcomes were available?** Forecast training used archived SNLI flips. Calibration used wholly separate FEVER articles. None of the 960 evaluation articles supplied fitting or calibration outcomes.

**Why does an unpenalized intercept matter?** It exactly absorbs an additive log-odds shift when both outcomes occur. The planned penalty favors smaller shifts. Reweighting can change coefficients as well as the intercept. See the control and proof in the technical report.

# Reading the matched comparison

**Why is the matched difference positive when both gains are negative?** The probe raised Brier loss slightly less for DistilBERT. Subtracting the two negative gains gives a positive number. Compare the two absolute losses alongside the gap.

**Why are 360 matches only 12 blocks?** Ten selections and three training agreements reuse each block’s evaluation cases. All draws stay together in the bootstrap and sign-flip calculation.

**Does restoring the original odds identify the reason for the difference?** No. It shows that probability calibration can move the score while keeping rankings fixed. It does not isolate the source of the original gap.

# Reading the independent replication

**Was the planned benefit confirmed?** No. The estimate favored the probe but only half the blocks improved. Report the interval and exact reference with the point estimate. MultiNLI was a reused secondary comparison.

**How can Brier loss improve while review catches fewer flips?** The score measures squared probability errors on every decision. A review budget counts flips only among the top risks. The two objectives can favor different forecasts.

**Where should I start an audit?** Run python audit_primary.py, then trace the first three notebook cells. Compare the source-restricted estimate with the full SICK estimate. Check REPLICATION.md for data lineage.

# Reviewing the competence study

**Did the probe help?** No reliable benefit appeared. Show the per-block chart, the absolute Brier losses and the two different uncertainty summaries. A negative estimate alone does not establish systematic harm.

**Why care about task competence?** A weak model may predict from the tag alone. Evaluating both tags and an independent untagged sample separates competence from mere sensitivity. The adversarial destination illustrates where competence fails.

**What can be changed?** The matched-budget training intervention reduced sensitivity. Inspect the 50% comparison before attributing this specifically to paired exposure.

# Transfer interview questions

**How can a model decode every tag and still ignore some of them?** At 60% agreement MiniLM seed 20 flipped on every pair and seed 21 on none. The decoder was perfect in both cases. The readout, its decision margin and the direction of the change determine whether a particular decision crosses zero.

**What is the effective sample size?** The primary table has 6,912 evaluation rows across rates. These correspond to 2,304 distinct premises in six independently trained blocks. Keep the rates together within block. AUROC is undefined for constant outcomes, while Brier loss is still defined.

**Why can two uncertainty summaries disagree?** A percentile bootstrap samples the six observed contrasts with replacement. Sign flipping instead conditions on their magnitudes under a symmetric zero-effect null. Zero and near-zero contrasts and one influential block matter greatly at this sample size. Report both and show the individual seeds.

**Exercise.** In language_blocks.csv identify the largest gain and compute the mean over the other five. Then repeat the calculation on MultiNLI. Explain why these are sensitivity checks on a previously inspected result.

# How to challenge the study

## Four questions to answer at a whiteboard

**What does decoding show?** A probe predicts a tag from a hidden vector. Both tags occur equally often for every calibration chain, so the label alone cannot distinguish the two. A useful sanity check is the near-perfect decoder at random initialization.

**Why can a large change fail to flip a decision?** Start at logit −8 and add 4. It stays negative. Start at −1 and add 2. It flips. Threshold crossing depends on the initial margin and sign. The model-level regression therefore compares forecasting errors. Subtracting decoder accuracy from the flip rate would have no causal interpretation.

**How would you debug an unexpected patch?** Pass the complete destination state through the downstream layers. Verify the predicted probability against the estimator. At the last layer also patch along the readout. If either fails, check layer indexing, bias and which tag was the source. Then count coordinates outside [−1,1]. The unit tests include an orthogonal decoder and a numerical isotropy check.

**What could explain the distance pattern?** Direct edges and endpoint positions leak information. Even after exclusions, distance two can expose a common neighbor. The longest interior bin has only 36 reversal groups. Testing whether graph structure is encoded requires stronger controls.

## Follow the files

The manifest in each run identifies the configuration. Each job JSON contains warnings, seconds, rows and interventions. Hashes cover the body and the run identity. The derived folder has the complete CSV exports. Metrics includes the exact denominators with suffix _n. Blank cells indicate absent groups or inapplicable measures. The masked rate field is a condition identifier. Actual is the realized training agreement. Paired uses an opposite tag on the second copy. A cue-only logit is defined as the tag itself, so its probability scale is conventional. Phase and layer labels on that rule identify the comparison row.

In prediction.csv use observed, agreement and plus_probe to recompute the two squared errors. In contrasts.csv each row is one seed. Recreate intervals by sampling ten row indices with replacement, averaging, then repeating 10,000 times with NumPy seed 42. The interval endpoints are the 2.5th and 97.5th percentiles. Raw patches.csv retains each random direction index and intervention direction. Error compares logits. Same_sign includes zero as a distinct sign. Accuracy_delta compares patched versus starting decisions. Outside is a lower bound on unreachable states.

## Three exercises for you

1. Derive when a projection changes the prediction using the margin and the signed change. Test the boundary where the patched logit is exactly zero.
2. Estimate the four-minus-three distance contrast from metrics.csv. Report counts and discuss why the result is exploratory.
3. Design a fresh split with complete separation of training, decoder fitting, forecast fitting and evaluation. State what you would conclude if adding the probe fails against a margin-aware baseline.

## Single-presentation questions

**How can I verify the classifier never saw the other test state before forecasting?** Read evaluate in cue/forecast.py. It creates the evaluation design from a single tag and fits all five forecasts using separate examples before computing the counterfactual. The blind prediction test records that call order. The calibration examples can use both states because their purpose is to teach what a flip looks like.

**What does the score mean?** The probe maps a final state h to a signed tag logit q. Multiply by the observed tag t. A large positive tq indicates that the decoder strongly supports that tag. It says nothing by itself about whether the classifier’s current margin can be crossed. Compute the gain for each row as (baseline − flip)² − (augmented − flip)². Average within seed first.

**How would you challenge the finding?** A logistic forecast can miss structure in the margin and distance. The tree comparison reduced the gain and had higher starting loss. Its uncertainty interval includes zero. Treat that as sensitivity to forecasting choices. The confidence bins are exploratory. They identify where to focus a fresh test.

## Three new exercises

1. Derive why a confidence p above one half gives margin log(p/(1−p)). Check saved confidence values against sigmoid of the absolute logit.
2. Compare the probe with a classifier using just tag match and a single threshold on margin. Fit the threshold on the forecast-training block only.
3. Freeze an evaluation cost for a missed flip and for an unnecessary second pass. Use untouched blocks to test whether the probe changes enough decisions to justify its cost.

[Reproduce the image and language experiments](TRANSFER.md). The language pilot used SNLI training data, the locally available MiniLM encoder and three separate metadata regimes. It does not establish single-presentation forecasting in language.

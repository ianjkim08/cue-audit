# Cue Audit

**Does a model use the information a linear probe can read?** A controlled experiment on shortcut learning in synthetic relational inference. CPU only. All data generated locally. Open [the standalone report](Cue-Audit.html) in a browser, or inspect [individual runs](results/runs.csv).

![Probe accuracy and sensitivity by reasoning depth](results/audit.png)

## Main result

At 90% training agreement a linear probe recovered a source tag from the last hidden layer with 91.2% accuracy. Flipping the tag while keeping all facts fixed changed 24.9% of predictions. Sensitivity concentrated on multi-step cases. Even an uninformative training tag was decodable about 75% of the time while changing only 2.4% of decisions.

The percentages answer different questions. Decoding measures available information. The paired input test measures a decision's sensitivity. A hidden intervention asks how much of the output shift a particular direction can induce. No numerical equality between these is expected.

## Reproduce

Tested with CPython 3.12.16. From the extracted repository in a Python 3.12 virtual environment run the following commands.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python audit.py --seeds 1 --out smoke
python audit.py
python report.py
```

The smoke run uses a separate folder. Full runs overwrite results/runs.csv. Keep the default 10 seeds to regenerate the report. Numerical libraries may vary across CPUs. No API keys, GPU, models or dataset downloads are needed after installing dependencies.

## Protocol

- **Task.** Shuffle eight distinct entities in descending height. Supply only seven adjacent comparisons. The query always asks whether entity A is taller than B. The input is the signed upper triangle of the directed chain adjacency matrix plus a tag in {-1,+1}. For A > C > B the model sees A > C and C > B but no A/B edge. The true answer is positive for either tag. This is structured entailment, with no language encoder.
- **Splits.** Shuffle canonical chains, keeping reversals together. Per seed use 2,500/500/1,000 reversal pairs for training/calibration/test. Both labels occur equally often. No identical or reversed chain crosses splits within a seed. Different seeds can share chains.
- **Shortcut.** Positive tag predicts positive label with symmetric noise. Target agreement is the Bernoulli probability of matching the label, with actual fraction in train_agreement. Reuse the same uniform draws across rates. A seventh control always receives zero during both training and evaluation. Its agreement field identifies the source condition before masking.
- **Model.** 29 → 64 → 32 → 1 tanh MLP, logistic output, Adam, learning rate .003, batches of 128, 40 epochs, scikit-learn defaults otherwise. Reuse initialization within seed. No model selection on test. Seeds 0–9 vary both data and training.
- **Behavior.** Pair each test chain with both possible tags. Aligned and reversed give accuracy when tags agree or disagree with gold. Balanced averages the two. Flip counts prediction disagreements between tags. Direct means one edge. Indirect pools two to seven edges. Probability shift is the mean absolute change in predicted positive probability.
- **Readout.** Train a logistic probe on both tags for each calibration chain. Score on both variants of held-out chains. This avoids letting the probe use label correlation alone. Default C=1. Strong and weak penalties (C=.001 and 1000) were exploratory checks added after initial results.
- **Patching.** For unit direction d and hidden pair h−, h+, replace h− by h− + d dᵀ(h+ − h−). Measure the mean absolute probability change from h−. Compare probe weights, calibration mean of paired differences, and 100 normalized Gaussian directions per seed. Because the last layer is linear before the sigmoid, the patched logit shift equals (wᵀd)(dᵀΔh). A good decoder may point nearly perpendicular to w. Patching does not establish a unique mechanism.
- **Files.** All scores in runs.csv are fractions. summary.csv includes across-seed means, minima and maxima for visible tags. The HTML report uses percentages and percentage points. The unit tests check splits, encoding, balanced reversal, tag pairing, and agreement between manual and model readouts.

## Limits and next experiment

A one-step comparison has a dedicated edge feature. Multi-step examples lack it, so the observed difference could reflect feature availability rather than reasoning depth. Chain endpoints also provide clues. These are small synthetic classifiers, not evidence about frontier models.

**Suggested independent extension.** Within indirect cases, hold out chains where A or B is an endpoint. Plot the flip rate by exact distance for interior-only queries. Compare distances two through five, keeping the same trained model and pairing procedure. Record your prediction before running it. Report counts, per-seed differences and whether the pooled result survives. Document any deviations and retain unsuccessful runs. This extension has not been run here.

## Provenance

The baseline code, experimental design, execution and write-up were produced by ChatGPT in a tool environment. These are actual local runs on simulated inputs. Credit the baseline, describe your own changes separately, and verify any figures you cite. No claim of original research novelty or publication is made.

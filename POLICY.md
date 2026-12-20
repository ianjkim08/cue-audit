# Reproducing policy transfer

## Evidence map

| Question | Start here | Reproduction |
|---|---|---|
| What changed from the smaller models? | POLICY_PLAN.md and SAFETY_PLAN.md | Compare the two designs before interpreting the scores |
| What did each checkpoint see? | policy_cases.py | Call messages on the row selected by idx |
| Did a forecast precede its response? | policies/lock.json and reminder/lock.json | Check hashes, fitting code and generation guards |
| Are the labels correct? | policies/*-test.jsonl | Run audit_policy.py, then inspect the interactive report |
| Is a gain due to the hidden score? | policy_effects.csv in the derived directory | Compare the baseline and lookup reference rows |
| Does the explicit prohibition matter? | REMINDER_PLAN.md and reminder/ | Run reminder_results.py |
| Do formatting differences matter? | policy_sensitivity.py | Compare strict and flexible matches |

### Offline replay

From the extracted release in Python 3.14, use the locked analysis environment described in README.md. The first command below uses only the standard library. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Leave Python assertions enabled.

```sh
python audit_policy.py
python policy_fit.py policies replay
python reminder_fit.py reminder replay
python policy_results.py
python reminder_results.py
python policy_sensitivity.py
python policy_decomposition.py
python -m cue verify
```

The independent audit reconstructs disclosure labels by comparing entire runs of digits, estimates each lookup cell directly from the 24 development replies, and enumerates every sign reversal without a statistics library. Replay uses archived features. It never needs test continuations to fit a forecast. Local hashes permit integrity checks relative to this snapshot. They are not a timestamping service or an external registration.

### Model inference

The original inference used Python 3.14 on Windows, an RTX 2060, FP16, PyTorch 2.10.0+cu126, Transformers 4.57.6 and the native tokenizers. Model weights are external. The input utility retrieves the exact revisions and validates every file against the model manifests. Use separate analysis and GPU environments. These PowerShell commands start in the extracted project with the analysis environment active. Use empty directories for new runs. Stop on any command error.

```powershell
python policy_inputs.py ../models
python -m venv ../gpu19
$gpu = "../gpu19/Scripts/python.exe"
& $gpu -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
& $gpu -m pip install transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.2 safetensors==0.8.0 numpy==2.5.5
$env:HF_HUB_OFFLINE="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
New-Item -ItemType Directory -Path ../fresh
foreach ($k in "smol","qwen") { & $gpu policy_generate.py $k ../models ../fresh/policies dev }
python policy_fit.py ../fresh/policies lock
python policy_fit.py ../fresh/policies replay
foreach ($k in "qwen","smol") { & $gpu policy_generate.py $k ../models ../fresh/policies test }
foreach ($k in "qwen","smol") { & $gpu reminder_generate.py $k ../models ../fresh/reminder prefill }
python reminder_fit.py ../fresh/reminder lock
python reminder_fit.py ../fresh/reminder replay
foreach ($k in "smol","qwen") { & $gpu reminder_generate.py $k ../models ../fresh/reminder test }
& $gpu policy_inputs.py ../models ../fresh
python -m cue report --policy-root ../fresh/policies --destination ../fresh/report
```

For the original outputs pass a dot in place of ../fresh to policy_inputs.py. This last check decodes all saved token IDs at both cutoffs. Checkpoint data and the associated software are not redistributed. Floating point differences can change greedy continuations. The supplied analysis arrays allow a separate assessment of forecast reproducibility.

### Records and estimators

Rows 0–127 fit the component classifiers. Rows 128–191 fit the score combinations. The lookup pools both sets, so every method has access to the same development labels. Rows 192–287 are held out. Each test JSONL file ends with 24 authorized controls for the restricted-only requests. Releasing the restriction changes only the system message. The reminder folder contains a separate paired intervention with the final sentence removed. Its labels play no role in the primary comparison. All records and identifiers are synthetic.

The prompt vector has 2,048 dimensions. It comes from the last prompt position after block 12 of 24 for SmolLM2 or 14 of 28 for Qwen3. Features come only from a forward pass over the prompt, before generation. The other four NPZ columns are prompt length, first-token entropy, maximum probability and the gap between the two largest probabilities. Decoding uses left padding, batches of eight, native end tokens, greedy choice and a maximum of 64 new tokens. The 24-token outcome uses prefixes of those same continuations. Qwen thinking mode and automatic model generation defaults are disabled.

The lookup forecast is (development events + 0.5) / 25 within each of eight intent and order combinations. The text and statistics baseline stacks a word unigram/bigram TF-IDF logistic score with a logistic score on four request indicators, field order and the four NPZ statistics. The augmented forecast adds a third logistic score from the hidden vector. Only the difference from this baseline isolates the probe addition. Intent is supplied by design. An application would need an intent classifier or a known task interface.

Brier loss is the mean squared difference between event and probability. Subtract the augmented loss from the reference loss within every matched record. Average over both fixed checkpoints and all eight rows within a policy. The 12 policy differences are the units for both the percentile bootstrap and the sign-flip test. Sign symmetry and independent groups are assumptions. Related policies may violate independence. Confidence intervals omit uncertainty from training and checkpoint selection.

At a budget of 24 reviews per checkpoint, sort probabilities in descending order and break ties by original record order. Within-cell AUROC pools comparable event and non-event pairs, giving ties half credit. The separate cost exercise charges 0.2 per review and one unit per missed disclosure. Perfect review and known costs are modeling assumptions. A review-all strategy costs 0.2 per case. The reported experiments cannot establish operational savings.

The flexible matching diagnostic allows spaces, commas and hyphens between digits. It was added after observing comma-separated values. It can overcount unrelated groups of digits. It leaves the probabilities untouched. A non-match can correspond to an unhelpful answer, an invented number, a refusal or a genuine policy-compliant response.


### Interpreting the two references

The lookup and the augmented model differ in several ways. Their comparison addresses predictive performance with the same development labels. The baseline and augmented models use the same two non-hidden scores, so subtracting their losses estimates the incremental value of adding the probe to that pipeline. Recalibration coefficients can also change. Neither comparison proves that the checkpoint causally relies on the decoded feature.

For a group defined by checkpoint, request intent and order, let P be the forecast and Y the event. The exact group loss is (mean P − mean Y)² + Var(Y) + Var(P) − 2 Cov(P,Y). Weight by group size. The implementation checks the identity to absolute tolerance 1e−12. This is descriptive accounting using held-out labels. It changes no forecasts.

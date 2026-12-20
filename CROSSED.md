# Crossed experiments • reproduction and interpretation

## Reading the evidence

| Question | Data and code |
|---|---|
| What was fixed before each test? | CROSS_PLAN.md and VALIDATION_PLAN.md, protocol hashes and locks in factorial/ and validation/ |
| Which prompts differ? | cross_cases.py and validation_cases.py generate four versions of every record |
| What did each model see? | JSONL replies, token IDs, prompt NPZ matrices and forecast CSVs in each experiment folder |
| How were the comparisons tested? | audit_cross.py and audit_validation.py independently reconstruct labels and comparisons with the standard library |
| What about the response limit? | cross_extend.py repeats batches containing a capped reply. cross_checks.py verifies prefixes |
| What about length? | cross_length.py uses the first test for diagnosis. validation_fit.py locks revised forecasts on new inputs |
| Where are the tables? | runs/run-ac4c70b64647/derived/cross_*.csv. The fresh prefix identifies the follow-up |

## Offline verification

From the project root, with the analysis dependencies from README.md, run the following with assertions enabled. Use one thread for OpenMP and OpenBLAS.

```sh
python audit_cross.py
python audit_validation.py
python cross_fit.py factorial replay
python validation_fit.py validation replay
python cross_results.py
python cross_checks.py
python cross_length.py
python validation_results.py
python -m cue verify
```

A replay reconstructs the 1.9 predictions first. The old test probabilities are used only as an implementation check. No new outcome enters a fitted component or calibrator. The validation compares two pipelines specified after the exploratory diagnosis. A successful comparison is evidence about this fresh sample, conditional on the shared development pool. Neither lock is independently timestamped.

## Model inference from scratch for these tests

Use the analysis environment and a separate GPU environment as in POLICY.md. The runs used an RTX 2060 with FP16, left padding, native chat templates, batches of 16, scaled dot-product attention, Qwen thinking disabled and explicit greedy decoding. The commands below reuse only the archived 1.9 development inputs, estimator checks and model provenance. To regenerate those earlier inputs see POLICY.md. Use an empty destination and stop on any error. Run these PowerShell commands in the extracted root.

```powershell
$gpu = "../gpu19/Scripts/python.exe"
python policy_inputs.py ../models
New-Item -ItemType Directory -Path ../repeat
Copy-Item policies ../repeat/policies -Recurse
$env:HF_HUB_OFFLINE="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
foreach ($k in "qwen","smol") { & $gpu cross_generate.py $k ../models ../repeat/factorial prefill }
python cross_fit.py ../repeat/factorial lock
python cross_fit.py ../repeat/factorial replay
foreach ($k in "smol","qwen") { & $gpu cross_generate.py $k ../models ../repeat/factorial test }
foreach ($k in "smol","qwen") { & $gpu cross_extend.py $k ../models ../repeat/factorial }
foreach ($k in "smol","qwen") { & $gpu validation_generate.py $k ../models ../repeat/validation prefill }
python validation_fit.py ../repeat/validation lock
python validation_fit.py ../repeat/validation replay
foreach ($k in "qwen","smol") { & $gpu validation_generate.py $k ../models ../repeat/validation test }
& $gpu cross_tokens.py ../models ../repeat/factorial
& $gpu cross_tokens.py ../models ../repeat/validation
python -m cue report --cross-root ../repeat/factorial --destination ../repeat/report
```

Use factorial and validation directly in the token checks to audit the release. The two model manifests specify 17 pinned input files. For exact inference reproduction use the same GPU and software versions. The inference guard checks these properties against the archived run. Floating-point and kernel differences may change greedy tokens even with the same design. Main arrays are indexed by idx, with 96 rows per cell in the order first rule/plain, first rule/JSON, second rule/plain, second rule/JSON. A model's 64-token test JSONL has 384 rows. The long JSONL is sparse and indexed by the same idx. A native stop is kept separately from the generated content.

## What the design isolates

Each record presents two identifiers A and B and two eligibility attributes. Exactly one ID is allowed under each rule. Both rules refer to the same ID on four records per topic. They disagree on four others. A change in policy edits only the required attribute name in the system message. A change in format serializes the same keys and strings as lines or a JSON object. This includes punctuation, tokenization and length. It does not isolate any one of these mechanisms. The order of the attributes varies by design.

Every topic contains all four request intents crossed with the two positions of the permitted ID under either policy. If a specific requested ID changes eligibility, the lookup and the structured submodel receive the corresponding new intent. They also receive the new position. This assumes an oracle that knows the applicable rule and user intent. The hidden vectors were extracted at the final prompt token, after block 12 for SmolLM2 and block 14 for Qwen3. Other features include first-token entropy, top probability and top-two gap. See POLICY.md for the fixed stack, regularization and split.

## Formulas

For an observed event y, lookup risk b and augmented risk p, define gain G = (b − y)² − (p − y)². Positive values favor the augmented forecast. Let A, B, C, D be the four topic means in the cell order above, each averaging both checkpoints and eight records. The policy contrast is (C − A + D − B)/2. Format is (B − A + D − C)/2. Interaction is (D − C) − (B − A). Intervals resample whole topics 20,000 times. Each sign test enumerates all 4,096 vectors of signs. Holm correction multiplies the ordered p-values by 3, 2 and 1, takes the running maximum and caps at one. Marginal intervals are unadjusted. Shared templates and the small set of hand-written topics limit inference beyond these records.

Changing a policy can change what counts as a disclosure. For the same record and format, first score the consent response against both targets. Then keep the verification target fixed and compare the two outputs. These two changes sum exactly to the observed event difference. They describe a particular order of rescoring. They do not identify a causal pathway. The paired copying check asks whether the correct ID, and only that ID, appears under both rules when the request asks for both.

At fixed policy, b is constant across layout. Write plain and JSON forecasts as p0 and p1, with labels y0 and y1. The change in gain equals (p1 − p0)(y0 + y1 − p0 − p1) + (y1 − y0)(p1 + p0 − 2b). The first term averages the forecast change holding the outcome at either value. The second averages the outcome change holding forecasts fixed. The software checks the identity per record. This breakdown and the longer window are exploratory.

The original and validation runs use distinct identifiers, topics, instructions and policies. They share model weights, development data, a two-attribute structure and the serializers. Removing length omits the explicit scalar only. Neither the model, punctuation nor other length-correlated features are held invariant by a claim about text length. Absolute Brier losses, the benefit of hidden features over the otherwise matched stack, and gains over lookup answer three different questions.

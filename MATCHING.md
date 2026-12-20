# Training-frequency comparison

[Local pre-analysis plan](MATCH_PLAN.md) · [Previous classifiers](REPLICATION.md) · [Open problems](KNOWN_ISSUES.md)

## Audit an extracted release

With Python 3.14, run `python check_release.py` and `python audit_matching.py` without third-party libraries. The second command reads the saved row indices, reconstructs the archived fitting events and destination flips from signed margins, checks equal event totals and identical rows, and enumerates the 4,096 sign assignments. After installing the base requirements, `python verify_study.py` runs the complete offline verification suite. It uses a temporary directory beneath the extracted root. No language weights or raw corpus files are required for verification.

## Inputs for retraining

[Conneau et al. (2018), XNLI](https://aclanthology.org/D18-1269/) extends the MultiNLI evaluation family. Use the [English test parquet](https://huggingface.co/datasets/facebook/xnli/resolve/b8dd5d7af51114dbda02c0e3f6133f332186418e/en/test-00000-of-00001.parquet) at data/xnli-en.parquet. SHA-256 8f0fd1e105091e0f11cd37f9b2bc382f16de9949aa9471e1366b2605ba037167. See the [dataset card](https://huggingface.co/datasets/facebook/xnli) and [prior input guide](REPLICATION.md) for provenance. No raw text or pretrained models are distributed. These binary predictions use an English subset. No multilingual or official benchmark result is implied.

For raw replay, use `python prepare_inputs.py data --matched --download` to retrieve all 22 inputs, or omit --download for local digest checks. Follow the reconstruction steps through REPLICATION.md. Keep the paths defined there, including the CPU base environment, optional nli overlay, replay, private, private/cross and crossed. The following PowerShell commands keep the new replay separate from the archived outputs.

```powershell
$env:PYTHONPATH=(Resolve-Path nli).Path
$env:OMP_NUM_THREADS='6'
$env:OPENBLAS_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='6'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
python -m cue.match_data --source crossed --data data --cache private/matched --root new-match
python -m cue.match_fit --source replay --replication crossed --states private --previous private/cross --cache private/matched --root new-match
$env:PYTHONPATH=$null
$env:OMP_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='4'
python -m cue.match_weight --root new-match --source crossed --out new-match/weighted
python -m cue.match_results --root new-match --source crossed --replay
python -m cue report --matched-root new-match --replication-root crossed --strong-root replay --curve-root curve-replay --destination matched-report
python -m cue verify --matched-root new-match --replication-root crossed --strong-root replay --curve-root curve-replay --destination matched-report
```

To resume a subset of fits append --seeds and the remaining seed numbers to match_fit. For a separate repeat also pass --output and a different jobs directory. A completed seed contains three JSON records and nine numeric files. Numerical identity on other machines is unverified.

## Row-level provenance

The manifest stores zero-based XNLI source indices, hash pairs of the two normalized sentences, gold labels and input digests. Eligibility rejects either sentence if it appears on either side of any earlier NLI parquet file, in either SICK sentence or its source captions, or in another selected pair. No sequence reached the 128-token limit. This checks exact normalized strings only.

The archived SNLI pool for each model, seed and rate is the first 1,024 rows of replication/jobs/*-rows.csv.gz. Index arrays in matched/jobs are zero-based. The key includes model, condition and repetition. The odds-adjusted condition reuses the matched indices. In each probability file, filter by model, arm and rep, then align the 128 rows by position with that model's test table. The full condition runs once. Each other condition has ten draws. We committed forecasts before evaluating the opposite adapted state.

## Why matching is feasible

Let c00, c10, c01 and c11 be the joint event cell sizes. For k events in each model and 768 common rows, the feasible lower bound for the joint count t is max(0, 2k − 768, k − c10, k − c01). The upper bound is min(k, c11, c00 − 768 + 2k). These bounds enforce each cell capacity and nonnegativity. Draws use a shared priority permutation of all 1,024 indices. Separate matching uses the same priorities in each model's own strata.

For a predicted probability q, the restored probability is rq/(1 − q + rq), where r is the ratio of original to sampled training odds. Its derivative is r/(1 − q + rq)², strictly positive for r > 0. This preserves ranking within a fit. Selection by joint outcomes can change features within a class, so this is a sensitivity analysis.

## Output map

- match_runs.csv holds 2,952 model, condition and draw scores. match_tasks.csv contains 72 task evaluations. The forecast column is the mean augmented probability.
- match_summary.csv holds per-model gains. match_blocks.csv holds paired differences and leave-one-block-out values. match_contrasts.csv reports between-model gaps and paired changes. A positive gap favors DistilBERT on incremental gain. The scaled column divides each model's block gain by the mean of its three within-rate binary outcome variances before subtraction.
- match_gates.csv reports both class recalls across the two presentations. match_weighted.csv gives a post hoc analysis using all training rows. In matched/weighted, row i of scores.csv corresponds to slice i of probabilities.npz. Effective sample size is the squared sum of weights divided by their sum of squares.

The ten draws measure sensitivity to case selection. They share the same held-out outcomes and do not increase the number of independent blocks. Sign flipping assumes symmetry. All comparisons except the shared-row matched gap are secondary.

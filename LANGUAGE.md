# Reproducing the language forecast

## What is being transferred?

1. **Method transfer** fits the confidence model and its probe-augmented counterpart from scratch on SNLI. The held-out SNLI comparison is primary for MiniLM. This tests the forecasting recipe.
2. **Corpus transfer** applies exactly those fitted SNLI classifiers, decoders, scalers and forecasts to matched MultiNLI. No MultiNLI labels are used for fitting.
3. **Coefficient transfer** trains the logistic forecast on the synthetic chain forecast block at .90, dropping distance to give a common input space. Both the scaler and coefficients stay fixed for language evaluation. The binary classifier and tag decoder remain specific to the language model. This is a test of transfer of the forecaster alone.

The same example receives the same starting tag for a given seed and role across conditions. Each score is computed from one initial presentation. Observing both tags is necessary for decoder training, for forecast training targets and to score held-out predictions. The transfer function computes the forecasts before evaluating the opposite tag. Held-out gold labels are used only for task metrics. Training uses separate blocks. The tests replay the forecasts using only allowed columns.

## Inputs and rights

Use the SNLI files prepared in [TRANSFER.md](TRANSFER.md) and the exact locally stored [MiniLM snapshot](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). For the two-layer comparison obtain [Google BERT L2 H128](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f), using only config.json, vocab.txt and model.safetensors. Both model cards specify Apache 2.0. Each snapshot directory must be named by revision. See the two transfer manifests for exact local file digests.

Use the [MultiNLI matched validation parquet](https://huggingface.co/datasets/nyu-mll/multi_nli/resolve/da70db2af9d09693783c3320c4249840212ee221/data/validation_matched-00000-of-00001.parquet) as data/mnli.parquet. SHA-256 350c26950b55f460b50d36c76aef87d64b49c78812d7abf7bf97e5fede10f186. See [Williams, Nangia and Bowman](https://aclanthology.org/N18-1101/) and the [dataset card](https://huggingface.co/datasets/nyu-mll/multi_nli) for corpus composition and mixed source terms. We excluded neutral and undefined labels. The matched validation file serves only as a second test corpus. It is not the source of either model's task training. This is a controlled binary experiment rather than an official benchmark submission. The release contains numeric results, no source texts or checkpoints.

## Replay in an isolated environment

Work at the extracted repository root with the CPU requirements installed. The two-language-model fit uses the separate overlay in language/optional.lock. Commands below use PowerShell. Keep dataset and model files outside version control. Adjust the two local model paths to match your snapshots. Locally, the MiniLM snapshot came from the existing model cache. All model loading is local with remote code disabled.

```powershell
python -m pip install --target nli -r language/optional.lock --only-binary=:all:
$env:PYTHONPATH=(Resolve-Path nli).Path
$env:OMP_NUM_THREADS=3
$env:OPENBLAS_NUM_THREADS=1
$env:TOKENIZERS_PARALLELISM='false'
$env:HF_HUB_OFFLINE=1
$mini='data/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
$tiny='data/30b0a37ccaaa32f332884b96992754e246e48c5f'
python -m cue.snli data/snli.parquet data/snli.jsonl
python -m cue.transfer mini "$mini" --root replay
python -m cue.transfer tiny "$tiny" --root replay
python -m cue.transition "$mini" --root replay
```

The main CLI accepts --seeds and --rates for a subset or a resume. Example smoke command using one real block is `python -m cue.transfer tiny "$tiny" --root replay --seeds 23 --rates 70`. Every completed job is saved atomically with a payload hash. Resume the same command after an interruption. A changed host, training module, plan or input produces another version. Use a separate root for a new environment. Retain only one completed version per encoder in each analysis root.

Return to the base CPU environment in a new terminal to fit the secondary tree forecasts, then rebuild and check derived tables without touching the supplied report.

```powershell
$env:OPENBLAS_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
python -m cue.language_results --root replay
python -m cue report --transfer-root replay --destination replay-report
python -m cue verify --transfer-root replay --destination replay-report
```

For the shipped measurements, `python -m cue verify` alone checks the hashes, roles, tag RNG streams, flip calculations and regenerated report without any training. Run `python check_release.py` first to verify all original files. The optional overlay and CPU environment differ in NumPy version. Do not use the overlay when verifying byte-identical report output. Results across other hardware may vary.

## Audit trail

The primary plan is [LANGUAGE_PLAN.md](LANGUAGE_PLAN.md). Its SHA-256 is 31cd45da78b7272041ae2be97019046fd3ad958ffe93e8255b0a99290d50f7d3. We shuffled unique normalized premise keys with generator seed 22812 after reconstructing all earlier seed 0–3 premise choices. One hypothesis was drawn uniformly from each retained premise's distinct hypotheses. Repeated exact hypotheses use the last annotation. We checked for duplicate encoded sentence pairs across the five roles within each seed. Premise strings were lowercased and whitespace-normalized. This exclusion cannot detect paraphrases or pretraining overlap.

The original registered grid is 50, 60, 70, 80 and 90 percent. MiniLM 55 percent is a post-inspection follow-up using the same six blocks. All rates share task initialization, shuffling and cue uniforms within encoder and seed. Because initialization consumes different numbers of random draws, realized training agreements can differ between architectures. The data blocks and evaluation tag streams are matched across architectures. Each model sees 48 updates. The smaller one-epoch budget and one-pair sampling distinguish this design from the earlier pilot.

The fit, snli and mnli roles in each compressed CSV have 384, 384 and 256 rows respectively. Column logit is the starting entailment logit minus the contradiction logit. Opposite is measured after forecast generation. Tag is −1 or +1. Score is tag times logistic probe logit. Flip uses a zero threshold with ties positive. Gold is one for entailment. The forecast columns are probabilities and are absent on fit rows. Tree forecasts appear in a separate checked file in evaluation order. Each model has three control features available for inspection, the decoder score, a shuffled-label score and a random projection.

The report directory includes language_sweep.csv for every run and corpus, language_summary.csv for rate-level averages and language_blocks.csv for the six matched contrasts per encoder and corpus. The 60–80 rows always use only the three registered intermediate rates. Metrics are averages over seeds. Pairs sums repeated evaluations across settings. For each corpus the same six test sets are reused across models and rates. AUROC means omit constant targets, with the count reported separately. Do not use those selected means to make population claims.

AUC is undefined when a model flips on every example or none. Constant forecast-training targets give a constant forecast even when test outcomes vary. Tree controls use histogram boosting, 80 steps, at most seven leaves, L2 penalty one, no early stopping, and only absolute margin, tag, prediction match and optionally signed decoder support. They are fit on the saved forecast-training block. No outcome-conditioned filtering is used in the primary analysis.

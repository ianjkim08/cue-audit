# Fixed-classifier replay

[Local plan](SIZE_PLAN.md) · [Competence experiment and input credits](COMPETENCE.md) · [Limits](KNOWN_ISSUES.md)

## Fast offline check

After installing the base dependencies at the extracted root, run the following commands. The first rebuilds logistic predictions from numeric features using a separate implementation. It accepts a maximum absolute difference of 1e−7. The second reads the full archive and compares all regenerated report files byte for byte.

```sh
python -m cue.size_checks --output refit.csv
python -m cue verify
```

The original check results are in curve/checks.csv. The replay error applies only to replay rows. The fresh_only rows fit on a nested prefix of the 896 new training examples. The constant_penalty rows set C to 128/1024 so the penalty relative to average loss matches the original fit. These are exploratory.

## Rebuild from external inputs

Follow COMPETENCE.md through the competence, strong and pooling commands in a clean session. Keep the same data, private, nli and replay directories. Use the exact locked versions. The following extension assumes those paths. It verifies the original 128 outcomes and features for every classifier against the reconstructed archive. Use a new output directory for each independent rerun.

```powershell
$env:PYTHONPATH=(Resolve-Path nli).Path
$env:OMP_NUM_THREADS='6'
$env:OPENBLAS_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='6'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
python -m cue.size_data --source replay --data data --cache private/curve
python -m cue.size_fit --source replay --states private --cache private/curve --output curve-replay
$env:PYTHONPATH=$null
$env:OMP_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='4'
python -m cue.size_checks --source replay --root curve-replay --output refit.csv
python -m cue report --strong-root replay --curve-root curve-replay --destination curve-report
python -m cue verify --strong-root replay --curve-root curve-replay --destination curve-report
```

The extraction command checks cached bytes and row digests before skipping a block. To retry an interrupted fit, append --seeds followed by the remaining seed numbers to size_fit. A complete block has six gzip tables and one JSON record. The fit command recreates requested blocks. Weight files, raw text and representations stay outside the release. Numerical identity across machines is untested.

## Split audit

The original 8,960 premises come from the competence partitioner. The historical pilot and transfer samplers identify 11,196 additional previously sampled premises. We remove these groups, excluding matched MultiNLI from both new pools and excluding any SNLI train premise from the new destination. SNLI train also excludes the entire eligible mismatched set. Lowercasing and whitespace normalization apply only to group keys. The tokenizer receives original text. For each group we choose a single eligible hypothesis. Twelve blocks each add 896 SNLI and 144 MultiNLI premises. JSON manifests contain hashes of normalized premises in that order.

## Numeric schema

For each seed and agreement, rows.csv.gz holds 1,168 records in order. The first 128 are the original SNLI fit rows, the next 896 are the new fit rows and the last 144 are evaluation rows. Each forecasts.csv.gz contains four consecutive groups of 144 probabilities, one per training size. Join by within-group position. The forecast file is written before opposite task outputs are computed for the new evaluation set.

The confidence model uses the tag, agreement of the tag with the starting decision, absolute margin, positive-part hinges at 1, 2, 4, 8 and 16, and interactions of the six margin terms with agreement. The augmentation adds tag times the decoder logit. Standardize on fit rows only and fit L2 logistic regression with C = 1. Use training prevalence for a single-class fit. Both tagged frozen encodings are cached, but neither gold nor opposite features enter prediction. Refit uses only logit, tag and score at evaluation.

The derived size_runs, size_blocks and size_summary CSVs give all 144 fits, 48 block averages and four learning-curve points. The without column omits one block at a time. Only the last size is eligible for the success flag. The size_review and size_calibration tables are post hoc. Calibration bins include their upper boundary and include zero in the first bin. The displayed bands pool decisions descriptively. No standard error treats those decisions as independent.

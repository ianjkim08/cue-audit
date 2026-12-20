# Independent FEVER calibration and frequency sweep

[Prospective local plan](CALIBRATION_PLAN.md) · [Original classifiers](REPLICATION.md) · [Previous frequency study](MATCHING.md) · [Limitations](KNOWN_ISSUES.md)

## Fast audit

From the extracted root run `python check_release.py` and `python audit_calibration.py` with Python 3.14. The second script uses standard Python to verify article separation, recover flips from margins, check the penalized score equation and reconstruct the endpoint from raw forecast logits and the saved offsets. It enumerates all 4,096 block sign assignments. With the locked CPU stack, `python -m cue.calibration_results --replay` refits the forecasts and independently solves offsets by bisection. `python verify_study.py` includes the earlier studies.

## Source and scope

[Thorne et al. (2018), FEVER](https://aclanthology.org/N18-1074/) describes the fact-verification task. We used [Copenlu’s supplied evidence](https://huggingface.co/datasets/copenlu/fever_gold_evidence/tree/a6b8d891d393e97a4efac791afffb2d7de5e57c6). The [dataset card](https://huggingface.co/datasets/copenlu/fever_gold_evidence) lists CC BY-SA 3.0 and GPL 3.0. Consult the source terms before reuse. Model revisions and earlier inputs appear in the linked guides. The archive contains numeric predictions and hashes, with no raw text, weights or frozen vectors.

Only supported and refuted claims with one provided evidence sentence up to 36 whitespace tokens are eligible. We add the cleaned Wikipedia article title to the evidence and use the claim as hypothesis. An A or B tag precedes the premise. The paired token sequences differ at one ID, and no selected input reached 128 tokens. All three source splits are project holdouts. We fit only an intercept on the training-file calibration rows. The use of supplied evidence, filtering and binary labels make this unsuitable for comparison to official end-to-end FEVER scores.

## Full input replay

Obtain and check all 25 input files with `python prepare_inputs.py data --calibration --download`. Omit --download to check locally staged inputs. Build the earlier classifiers and archives following REPLICATION.md, keeping the paths replay, crossed, private, private/cross, data and nli. To regenerate the combined report from wholly new outputs, also run MATCHING.md. The following PowerShell commands cover this experiment. They avoid modifying shipped results.

```powershell
$env:PYTHONPATH=(Resolve-Path nli).Path
$env:OMP_NUM_THREADS='6'
$env:OPENBLAS_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='6'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
python -m cue.calibration_data --source crossed --data data --cache private/calibration --root new-calibration
python -m cue.calibration_fit --source replay --replication crossed --states private --previous private/cross --cache private/calibration --root new-calibration
$env:PYTHONPATH=$null
$env:OMP_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='4'
python -m cue.calibration_results --root new-calibration --source crossed --replay
python -m cue report --calibration-root new-calibration --matched-root new-match --replication-root crossed --strong-root replay --curve-root curve-replay --destination calibration-report
python -m cue verify --calibration-root new-calibration --matched-root new-match --replication-root crossed --strong-root replay --curve-root curve-replay --destination calibration-report
```

Each fit produces one JSON record, compressed row table and compressed NumPy file. Resume missing groups with --models and --seeds on calibration_fit. Supply --output to keep independent repeats separate. Numerical identity on other hardware is unverified.

## Predictions and exposure

In each of 12 blocks the manifest lists 128 calibration rows, then 40 test and 40 valid rows. Split and zero-based source index identify each item. Article, claim ID and normalized text checks run across all groups. Both models and all rates reuse the same starting tags and articles. The inclusion order prioritizes test, then valid, then train. The input sampling RNGs are 7100, 7101 and 7102 respectively. The test outcomes are computed only after saving forecasts. Cached embeddings contain both presentations, but the forecast design uses the first only.

The record order is natural exposure, four weighted fits and five repetitions of four exact-count fits. Within each record, logits has 208 rows with baseline and probe logits. Prob has 80 rows in raw baseline, raw probe, calibrated baseline and calibrated probe order. The binary exposure at target t weights each original flip by t/p and each non-flip by (1−t)/(1−p) where p is the original SNLI flip rate. These weights enter standardization and regression. The exact-count sensitivity samples with replacement using a common draw order at the four levels. The unique counts are provided. Only twelve blocks contribute to inference.

## Reading the tables

The frequency_runs table contains each raw and adjusted result. In the natural condition pct=0 is a code for unweighted fitting. The frequency field gives actual exposure. Frequency_tasks and frequency_gates report competence and constant outcomes. Frequency_blocks and frequency_summary aggregate per classifier. Frequency_gaps subtracts DistilRoBERTa gain from DistilBERT gain. In frequency_effects the gain column instead measures the change in this gap from 2% to 12%. The primary row is weighted, calibrated. Frequency_influence includes each block and the result without it. Frequency_checks is post hoc and reports each evaluation split plus the combined result.

The intercept score has derivative at least 1/4. Bisection and the main root solver therefore target a unique solution even for a constant calibration outcome. The exploratory unpenalized control needs both classes. No calibration row was excluded and all observed blocks contained both. The pure-shift control adds the target minus natural log odds to the unweighted forecasts. Its unpenalized effect is identically zero in exact arithmetic, so inferential fields for it are intentionally blank.

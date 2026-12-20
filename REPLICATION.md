# Independent classifier and fresh destination

[Local design](REPLICATION_PLAN.md) · [Original task](COMPETENCE.md) · [Learning curve](SIZE.md) · [Known issues](KNOWN_ISSUES.md)

## Check the results without model weights

Run these commands at the extracted root. The first two require only Python 3.14. The standalone audit reads raw compressed tables, reconstructs flips from both signed task margins and enumerates every block sign assignment.

```sh
python check_release.py
python audit_primary.py
python -m pip install -r requirements.lock ".[dev]"
python -m cue.replica_results --replay
python -m cue verify
```

The replay builds the two logistic forecasts from a separate implementation restricted to tag, starting logit and probe score. It compares every probability at every size to the saved value, allowing 1e−7 absolute numerical error. For the original model the fit also compares all prior MultiNLI predictions to the 1.4 archive.

## Data and rights

- [Typeform DistilBERT](https://huggingface.co/typeform/distilbert-base-uncased-mnli/tree/cfa538a0fddbbd978fefe8966c1aeff7ad409c90) was independently fine-tuned on MultiNLI. The [model card](https://huggingface.co/typeform/distilbert-base-uncased-mnli) lists the license as unknown. Obtain the files separately and check permitted use. The original DistilRoBERTa checkpoint also used MultiNLI. Independence refers to different trained parameters and training pipelines. The datasets and subsequent experimental protocol overlap.
- [Marelli, Menini, Baroni, Bentivogli, Bernardi and Zamparelli (2014), A SICK cure for the evaluation of compositional distributional semantic models](https://aclanthology.org/L14-1314/). [SICK source archive](https://zenodo.org/records/2787612/files/SICK.zip?download=1). The archive readme specifies CC BY-NC-SA 3.0. SICK used Flickr and video description sources. The corpus includes related descriptions and transformations of original sentences. No source text or model weights are bundled.
- For the earlier input revisions, splits and rights see [COMPETENCE.md](COMPETENCE.md). All eight earlier NLI parquet files participate in contamination checks, including examples with neutral labels.

## Exact replay from inputs

Start with the base environment. Obtain the inputs with `python prepare_inputs.py data --replication --download`. Omit --download to check files already present. Rebuild the original states and learning curve following COMPETENCE.md and SIZE.md. Keep replay, curve-replay, private, private/curve, nli and data. The commands below assume PowerShell. Use a new output folder for an independent replication.

```powershell
$env:PYTHONPATH=(Resolve-Path nli).Path
$env:OMP_NUM_THREADS='6'
$env:OPENBLAS_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='6'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
python -m cue.replica_data --data data --source replay --cache private/cross --root crossed
python -m cue.replica_fit --root crossed --cache private/cross --source replay --states private --extra private/curve --curve curve-replay --output crossed/jobs
$env:PYTHONPATH=$null
$env:OMP_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='4'
python -m cue.replica_results --root crossed --curve curve-replay --replay
python -m cue report --replication-root crossed --strong-root replay --curve-root curve-replay --destination cross-report
python -m cue verify --replication-root crossed --strong-root replay --curve-root curve-replay --destination cross-report
```

Extraction rechecks cached blocks. To repeat only one head group, append --models bert --seeds 40 to the fit command and provide a separate output directory. A completed job has two numeric gzip tables and one JSON record. There are 72 jobs. A full independent rebuild on different hardware may vary numerically.

## What each file measures

The two model JSON files contain the selected SICK pair IDs, split, hashes of both presented and both original sentences, subset flags and untagged gate predictions. The archived class order is contradiction, entailment, neutral. SICK is used only for evaluation across all three official splits. The reported binary results are not official benchmark scores.

In each rows table the first 1,024 entries are SNLI fit rows, followed by 144 MultiNLI and 108 SICK entries. The prediction table repeats the same 252 destination entries in order for each training size. Pair by ordinal position within size. The forecast file is written before computing the opposite adapted margin on either evaluation set. Both frozen encodings are cached privately. The original task and the probe training roles stay separate.

The derived report directory contains replica_runs (individual sizes), replica_blocks (rate averages), replica_summary (block means), replica_gate (competence), replica_contrasts (matched gain differences), replica_strict (source overlap check) and replica_calibration (right-closed bands). Each destination has a fixed review budget per head. Interpret the strict subset using equal seed weights after averaging rate means, even when subset sizes vary.

## Interpretation

Changing the model also changes tokenization, supervision and pretraining. Comparing the same destination across models controls the examples. It cannot identify the causal effect of architecture alone. The new corpus reuses no normalized presented sentence from the earlier files. A stricter analysis also removes original-source matches. Neither check detects all paraphrases or pretraining exposure. One shared checkpoint per model limits the scope of block uncertainty.

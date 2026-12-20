# Reproducing the competent NLI experiment

Start with [the local plan](COMPETENCE_PLAN.md). The [pooling analysis](POOLING.md) followed inspection of the primary results. To check the numeric evidence offline use the README commands. The following steps are for rebuilding representations and forecasts.

## Inputs and attribution

The package contains numeric results. Obtain the external inputs under their respective terms. The setup script specifies exact URLs and checks each file against the archived SHA-256 manifest. Leave existing files in place only if their digests match.

- [DistilRoBERTa NLI cross-encoder](https://huggingface.co/cross-encoder/nli-distilroberta-base/tree/b14d131f9d32668a5e6a982729b57ff6ed5dfcbd), Apache 2.0. Its training included SNLI and MultiNLI.
- [Bowman et al., SNLI](https://aclanthology.org/D15-1075/) · [files](https://huggingface.co/datasets/stanfordnlp/snli/tree/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text), CC BY-SA 4.0. Train serves only as a premise exclusion list. Validation provides competence, adaptation and probe sets. We divide test into forecast fitting and evaluation blocks.
- [Williams et al., MultiNLI](https://aclanthology.org/N18-1101/) · [files](https://huggingface.co/datasets/nyu-mll/multi_nli/tree/da70db2af9d09693783c3320c4249840212ee221/data), mixed source terms. Matched validation supplies exclusions. Mismatched validation is the primary destination.
- [Nie et al., ANLI](https://aclanthology.org/2020.acl-main.441/) · [files](https://huggingface.co/datasets/facebook/anli/tree/8e4813d81f46d313dac7892e1c28076917cfcdf9/plain_text), CC BY-NC 4.0. Each test round contributes 32 premises per block. These repurposed binary splits cannot be compared with official benchmark scores.

## Replay from the project root

Use a fresh PowerShell session with the Python 3.14 base stack installed. Omit --download for local checks only. The overlay has its own NumPy pin. Remove the overlay from the import path before pooling and reporting.

```powershell
python prepare_inputs.py data --download
python -m pip install --target nli -r language/optional.lock --only-binary=:all:
$env:PYTHONPATH=(Resolve-Path nli).Path
$env:OMP_NUM_THREADS='6'
$env:OPENBLAS_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='6'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
python -m cue.competence data/b14d131f9d32668a5e6a982729b57ff6ed5dfcbd --data data --cache private --root replay
python -m cue.strong --cache private --root replay
$env:PYTHONPATH=$null
$env:OMP_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='4'
python -m cue.pooling --root replay
python -m cue report --strong-root replay --destination rerun-report
python -m cue verify --strong-root replay --destination rerun-report
```

Run the same commands after an interruption to reuse completed blocks. For an independent head replay append `--seeds 40 --output repeat` to the strong command. Compare the seven compressed prediction files with the corresponding originals. Different library builds and hardware can affect floating point arithmetic. Keep private caches outside any release.

## Audit trail

Read competent/states-*/competence.json for untagged logits, labels and the independent path. The state manifest binds the design, partition hashes, input bytes and versions. The maximum sequence length was 128 tokens. Across all blocks 94 examples reached that length, which includes exact fits. The two variants differed only at token index one.

In competent/heads-* each compressed table groups forecast fitting rows and three destinations by role. The starting fields are tag, logit, original and score. The opposite margin, opposite original margin, flip and gold are evaluation fields. Baseline and augmented are probabilities of a flip. Compute (baseline − flip)² − (augmented − flip)² per row. Average by rate within each block, using 60, 70 and 80 only, then average blocks equally. Inspect strong_blocks.csv for omission estimates and strong_runs.csv for constant outcomes. Pooling files are separate. Only forecast fitting rows supply pooling labels.

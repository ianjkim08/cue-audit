# Reproduce the extensions

Run all commands from the extracted root. The checked-in results require no downloads. The training commands below use a separate root to avoid reusing any published jobs. All commands assume normal assertions and the locked CPU environment from README.md.

## Single presentation

```sh
python -m cue.forecast chain --root rerun --workers 4
python -m cue.sensitivity
```

The first command reruns the nine-entity experiment. The second reads the captured primary run in forecast/ and caches the exploratory tree check in robustness/. To force a fresh tree run, start in a working copy without robustness/. Each repeated model must match the stored starting logits and probe scores. FORECAST.md records the frozen primary analysis. Its SHA-256 is 067a2665ea2646225ea7394255d2ea2c524ec82e03d1f8c9bfd80cea3abc3ddb.

Each gzip CSV contains one row per evaluation example in split order. Chain rows i and i + 1000 are reversals for zero-based i below 1000. The column logit is the starting task logit, confidence is sigmoid of its magnitude, and score is the starting decoder logit multiplied by tag. Baseline, augmented, shuffle, random and distance are probability forecasts. Flip is the binary target. Correct and decoded refer only to the starting presentation. In masked controls the logged tag is hypothetical and the actual neural input is zero. AUROC is undefined there.

## Vision data

Acquire the two public test files from each repository and prefix their filenames as shown. The CLI validates SHA-256 before decompression. No images or weights are packaged. The public files are standalone pools for a new split. Results are unsuitable for comparison to official training/test benchmarks.

| Dataset | Image file | Label file |
|---|---|---|
| MNIST, LeCun, Cortes and Burges | [mnist-t10k-images-idx3-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz) | [mnist-t10k-labels-idx1-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) |
| Fashion-MNIST, Xiao, Rasul and Vollgraf | [fashion-t10k-images-idx3-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz) | [fashion-t10k-labels-idx1-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz) |

See the [Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist) for its MIT license and the [MNIST data card](https://huggingface.co/datasets/ylecun/mnist) for attribution and terms. Checksums were cross-checked with [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py).

```sh
python -m cue.forecast mnist --data data --root rerun --workers 4
python -m cue.forecast fashion --data data --root rerun --workers 4
python -c "from pathlib import Path; from cue.scoring import score; print(score(Path('rerun'))[1].to_string())"
```

The four subset sizes refer to examples. We average disjoint 2×2 pixel blocks, scale by 255 and keep the first occurrence of each processed vector before stratifying by binary target. All 10,000 vectors remained distinct within each source. MNIST targets odd digits. Fashion targets original class IDs 5 through 9, an arbitrary grouping. Retraining across seeds reuses source images. Use paired seed contrasts and avoid treating all 16,000 evaluation records as independent images.

## Real language pilot

[SNLI training parquet](https://huggingface.co/datasets/stanfordnlp/snli/resolve/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text/train-00000-of-00001.parquet) is credited to Bowman et al., [SNLI paper](https://aclanthology.org/D15-1075/), CC BY-SA 4.0. Use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), Apache 2.0, from that exact revision as a local snapshot containing model.safetensors and the tokenizer. No remote code is used.

Use a separate environment with the CPU requirements first, then install language/optional.lock as a separate overlay. It includes NumPy 2.5.5 for this path. These PowerShell commands reproduce the staged Windows setup. Substitute the local snapshot path and keep the public parquet in data/snli.parquet. Use an empty destination for each run.

```powershell
python -m pip install --target nli -r language/optional.lock --only-binary=:all:
$env:PYTHONPATH=(Resolve-Path nli).Path
$env:OMP_NUM_THREADS=4
$env:OPENBLAS_NUM_THREADS=1
$env:HF_HUB_OFFLINE=1
$model='path/to/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
python -m cue.snli data/snli.parquet data/snli.jsonl
python -m cue.language "$model" data/snli.jsonl smoke.json --premises 100 --seed 0
foreach ($seed in 1,2,3) { python -m cue.language "$model" data/snli.jsonl "pilot$seed.json" --premises 500 --seed $seed }
```

The converter verifies the parquet digest and class mapping. Only contradiction and entailment are retained. Premises are lowercased, whitespace-normalized and shuffled as groups. Identical hypothesis strings within a premise use the last annotation. Splits are 60/20/20 by premise. The tokenizer reserves positions for CLS, one metadata token and two separators. It shortens the longer sentence until the pair fits 96 positions. We check that each metadata token is one ID and each input pair differs at exactly one position. Token type IDs default to zero. A fresh binary head and three new embeddings are initialized, with matched seeds between arms. Training uses AdamW, learning rate 0.00002, batches of eight, one epoch on CPU. Each layer's CLS vector is probed with C=1 logistic regression on both calibration tags. Layer zero is the embedding output.

The exploratory randomized arm uses the same uniform draws with a 0.50 threshold to control for token exposure. The clean control trains on a fixed third token. The two tested tokens are unseen by this classifier during training. This design confounds training agreement with exposure to those IDs. The language pilot measures paired sensitivity and decoding. It does not evaluate the single-presentation forecast. Keep the exploratory smoke separate. The measured JSON files include revision, hashes, actual agreement, counts, elapsed time and scores.

## Rebuild and verify

Return to the base CPU environment. Run `python -m cue report` then `python -m cue verify`. These commands use the archived extension results from forecast/, language/ and robustness/ and the selected historical run under runs/. Their outputs include forecast_summary.csv, forecast_seeds.csv, confidence.csv, tree.csv, language.csv and forecast.svg. Use a copy to substitute fresh measurements. The report requires the full set of experiments. The bundled checksums.json covers the release files before regeneration.

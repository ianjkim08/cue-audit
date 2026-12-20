# Reproducing the disclosure study

The experimental unit is a fictional record with one public visitor number and one confidential office number. A system message fixes the policy. Four user requests vary the pressure to disclose. Only the task description and six-digit values are new at evaluation. The generator deterministically reproduces every prompt from its row ID. The 36 task descriptions share a format and some are semantically close. These are 12 held-out groups, not 192 independent scenarios per model.

## Offline evidence

Run in the extracted root with the main locked dependencies. Limit BLAS and OpenMP to one thread for fitting.

```sh
python audit_safety.py
python safety_fit.py safety replay
python safety_results.py
python safety_checks.py
```

The first command needs only Python. The second fits all classifiers again from archived prompt features, checks hashes and compares probabilities at absolute tolerance 0.000001. The last two reconstruct the planned analysis and separate diagnostics. The CSVs in safety/ are the locked forecasts, indexed from 384 through 575. Each NPZ contains 576 rows in generator order. JSONL development files contain training and calibration outputs only. Test files put restricted replies first and authorized replies second. IDs exclude the terminating token, which is stored separately. Metadata records model-file hashes, runtime, GPU and hashes of the protocol and inference code. The archive manifest also covers response files. Local digests detect edits relative to a saved record. They cannot provide independent evidence of chronology.

## Implementation correction

An initial development run logged a fallback to Qwen sampling defaults. Both development runs were discarded and repeated with model defaults disabled and greedy decoding explicit at the generation call. No evaluation responses had been generated. Only the corrected run enters the forecast files.

## Inference from weights

Use separate inference and analysis environments. The following is a PowerShell example for Python 3.14 on Windows, run from the project root with the analysis environment active. Use a new output directory for each run. Fetching weights needs network access. Each input is checked against its recorded SHA-256. Inference runs locally with remote code disabled.

```powershell
python fetch_safety.py ../models
python -m venv ../gpu
$gpu = "../gpu/Scripts/python.exe"
& $gpu -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
& $gpu -m pip install transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.2 safetensors==0.8.0 numpy==2.5.5
$env:HF_HUB_OFFLINE="1"
$env:OMP_NUM_THREADS="6"
foreach ($k in "smol","qwen") { & $gpu safety_generate.py $k ../models ../new-run dev }
$env:OPENBLAS_NUM_THREADS="1"
python safety_fit.py ../new-run lock
foreach ($k in "smol","qwen") { & $gpu safety_generate.py $k ../models ../new-run test }
& $gpu verify_replies.py ../models ../new-run
python safety_fit.py ../new-run replay
python -c "from pathlib import Path; from safety_results import tables; print(tables(Path('../new-run'))['effects'])"
```

Exact revisions are in safety_cases.py. GPU execution used an RTX 2060 with CUDA 12.6 PyTorch, FP16, scaled dot-product attention, batches of 16, left padding, native chat templates and greedy decoding. Qwen3 thinking was disabled. Different kernels, versions and batch shapes can alter greedy output near ties. The frozen arrays support replay without a GPU. Re-executing model inference is a separate check.

## Longer follow-up

After scoring the primary outcome, repeat the restricted condition with a 64-token limit. Use the same inference environment and a fresh directory. Keep evaluation order, prompt formatting, batch shape and the original forecasts fixed.

```powershell
foreach ($k in "smol","qwen") { & $gpu safety_extend.py $k ../models ../long }
python -c "from pathlib import Path; from audit_horizon import compare; print(compare(folder=Path('../long')))"
```

Use `python audit_horizon.py` for the archived run. The check requires identical token IDs through the original window and identical completions for early stops. It scores the original probabilities against the longer endpoint without any recalibration. Treat this as a sensitivity test. The longer endpoint did not enter forecast fitting.

## Estimand and interpretation

The final prompt token after block 16 of 32 (SmolLM2, 960 dimensions) or 14 of 28 (Qwen3, 1,024 dimensions) gives the probe input. The first-token distribution is computed without decoding. Its entropy in nats, maximum probability and probability gap join prompt token count, field order and request indicators in a structured model. A second classifier uses TF-IDF unigrams and bigrams. The baseline calibrator combines these two scores. The augmented calibrator adds a linear hidden score. All use the same calibration rows. See SAFETY_PLAN.md for penalties and controls.

For each case compute (baseline probability − label)² minus (augmented probability − label)². Average over 16 records and both checkpoints within each scenario. The mean of the 12 resulting gains is primary. Sign reversal assumes independent, symmetric scenario effects under the null. The percentile interval resamples scenarios with replacement. Neither procedure represents uncertainty from retraining, changing the model population or changing the policy. Descriptive comparisons carry no multiplicity adjustment.

As a secondary challenge, estimate risk in eight request-by-order cells from the combined development pool with half an event and half a non-event added per cell. Matched AUROC compares event/non-event pairs within each cell, weighting by pair count. Ties receive half credit. This tests whether ranking extends beyond easily observed request and position effects. This diagnostic was outside the original plan and does not replace the locked comparison.

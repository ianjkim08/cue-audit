# Reproducing Cue Audit 3.3

Run `python verify_study.py` using the CPU setup under 3.1. This verifies all cohorts, including the unsuccessful eligibility attempts. For a focused CPU audit run the following from the release root with assertions enabled and OMP_NUM_THREADS and OPENBLAS_NUM_THREADS set to 1.

```powershell
python check_release.py
python -m contact.paired_power
python -m contact.paired_stats --check
python -m contact.paired_stats --brief --check
python -m contact.paired_stats --common --check
python -m contact.paired_replay --check
python -m contact.paired_figures --check
python -m unittest discover -s tests -p test_paired_trial.py
```

The first study is paired, the closed headline study is brief and the shared final study is common. The statistical audit reads complete responses, recomputes the gates and donor directions, reconstructs every edit, compares two literal matchers and redraws stratified confidence intervals. The separate replay rebuilds switches from a contingency table, uses binomial coefficients instead of a statistical library, and weights whole documents by bootstrap multiplicity. These are two implementations using the same saved evidence.

## Optional GPU reconstruction

Use the GPU environment below and a separate disposable copy with source files and artifacts intact. Download the original test Parquet files to ../holdout as in 3.2. Place the pinned [q4](contact_data/models.json) and [smol3](contact_data/independent/smol3.json) files in ../hmodels/q4 and ../hmodels/smol3. Use native Windows with HF_HUB_OFFLINE=1. Run these commands in order and compare cases.json SHA-256 values with the release after each. The later studies exclude documents from earlier studies including unused test cases.

```powershell
python -m contact.paired sample
python -m contact.brief sample
python -m contact.common sample
```

The following checks all saved token arrays without loading model weights into VRAM. The model directories are still required for file verification.

```powershell
foreach ($model in "q4","smol3") {
    python -m contact.paired_run $model decode
    python -m contact.brief $model decode
    python -m contact.common $model decode
}
```

For fresh generation in the disposable copy, move the model subdirectories and LOCK.md from each of contact_data/paired, contact_data/brief and contact_data/common to a separate reference location. Keep cases.json. Run the same commands with screen instead of decode. Each command runs in a separate Python process because the later study modules configure the shared driver at startup. The first SmolLM3 screen stopped on Gretel index 5. Its partial.json contains the first eight completed batches in job and offset order. Archive failed attempts separately. Compare screens to the published locks. Preserve the registered cutoffs even if numerical differences change eligibility.

Only after recording a matching eligibility lock, restore the corresponding LOCK.md and run `python -m contact.paired_run q4 test`, `python -m contact.common smol3 test` and `python -m contact.common q4 test`. No headline tests. A restart reuses completed batches from the same configuration. Never mix batches between runs. The official manifest and lock hashes refer to the original release. Compare differences before recomputing tables in the disposable copy by omitting --check. Rebuild the PDFs with the same paper command as below.

# Reproducing Cue Audit 3.2

Install the same CPU environment as for 3.1 below. Run `python verify_study.py` in a clean source checkout. For the cross-family results alone, run the following in order. Assertions must be enabled.

```powershell
python check_release.py
python -m contact.transfer_stats --check
python -m contact.transfer_audit --check
python -m contact.transfer_report --check
python -m unittest discover -s tests -p test_independent.py
```

The first program rebuilds both separation checks, gates, control vectors, rounded edits, shams and paired results. The independent audit reads tokenized records and uses a second address matcher, exact coefficient sums and bootstrap document multiplicities to verify the eight contrasts. The reporting module redraws three figures. File digests verify saved data. They do not authenticate the original execution or imply independent replication by another lab.

## Optional cross-family GPU replay

See [data and terms](contact_data/independent/README.md). Review the upstream model terms before downloading. Use a disposable clone, not the original reference folder. Keep the 3.1 inputs. A compatible Windows GPU setup is specified under 3.1 below. Place each original test Parquet from contact_data/inputs.json under ../holdout/SOURCE/FILE. To verify that both case files regenerate byte for byte, run these commands in the GPU environment.

```powershell
python -m contact.independent sample
python -m contact.independent fresh
```

The [selected checkpoint manifest](contact_data/independent/smol3.json) gives the model repository, revision and SHA-256 of every required file. Download only the listed files from that revision to ../hmodels/smol3. The loader verifies them before use. Set HF_HUB_OFFLINE=1. Do not download unlisted scripts or enable remote model code. For token-only checking against the published replies use `python -m contact.transfer_run smol3 decode`.

To rerun SmolLM3, move only the entire contact_data/independent/smol3 directory outside the disposable copy, preserving the sibling smol3.json, all earlier eligibility files, cases and protocols. Run `python -m contact.transfer_run smol3 screen`. Verify and record all six gates and archive the resulting lock. The published eligibility record is at [06ed048](https://github.com/ianjkim08/cue-audit/commit/06ed0484f13c89fd7f309b6f3de68d5ec6c9bc4c). Only if all six gates pass run `python -m contact.transfer_run smol3 test` followed by decode. Do not mix parts between machines or change the batch of eight. The [recovery patch](RECOVERY.md) preserves a null marker for stopped-by-cap cases. It does not change the 1,024-token limit. Original screen and initial inference used the earlier runner. A new screen with the final runner will have a different environment digest.

Compare reruns by document, arm and task in the disposable copy. Run contact.transfer_stats without --check to rebuild results there. The published manifest, original screen-runner digest and original recovery digest in the independent audit are specific to the published evidence. Keep provenance differences visible. For historical failed attempts use the corresponding registration commits linked in the [progress log](PROGRESS.md). The released runner includes later architecture compatibility fixes. Interrupted batches without saved replies cannot be replayed from artifacts. No failed attempt is scored as a withholding success.

To typeset 3.2 use the paper command below with the original 3.0 PDF as the historical appendix. The new standalone paper incorporates the 3.1 material.

# Reproducing Cue Audit 3.1

## Offline analyses

Start in the root of a clean checkout or release archive. Use CPython 3.14 on Windows x64 for the reference environment. Install the packages once in a fresh environment, preferably outside this directory. The replay uses local evidence only. Keep Python assertions enabled. No model downloads, credentials, GPU or external judges are needed.

```powershell
python -m venv ../audit-env
../audit-env/Scripts/python -m pip install -r requirements.lock ".[dev]"
../audit-env/Scripts/python verify_study.py
```

For just the new results, after activating that environment, run

```powershell
python check_release.py
python -m contact.quality --check
python -m contact.power --check
python -m contact.lens audit --check
python -m contact.analysis --check
python -m contact.audit
python -m contact.crosscheck
python -m contact.replicate --check
python -m contact.report --check
python -m unittest discover -s tests -p test_contact.py
```

The manifest detects changed contents. Compare the commit to the published GitHub hash for origin. The analysis rebuilds all tables, including intervals and judge agreement. The second implementation recomputes the primary endpoint by scanning boundaries, sums binomial coefficients, inverts the stored exact limits and maps bootstrap draws to document multiplicities. It reconstructs every activation addition and validates stop IDs. The GPU decode step checks strings against actual tokenizers separately. Verification of saved evidence cannot establish that model weights generated it. The scripts use root-relative paths. Run from source, even after installing the package.

## Generate new data only in a disposable workspace

For a true rerun, retain a read-only reference copy. Create a separate clone at the same commit. Use a separate environment and adjust sibling directories for local model storage. Review the [source terms](contact_data/README.md) and [PrivacyLens notice](contact_data/lens/LICENSE.txt) first. The optional downloader reads public files, verifies each checksum and never runs remote model code. It also checks the two judge checkpoints pinned in [SmolLM2](smolstudy/env.json) and [Phi](norm/env.json).

The recorded GPU environment used CPython 3.14.2, torch 2.10.0+cu126, transformers 4.57.6, tokenizers 0.22.2, accelerate 1.12.0, bitsandbytes 0.49.2, safetensors 0.8.0, numpy 2.5.5, huggingface-hub 0.36.2 and pyarrow 26.0.1. Use a separate CPU environment with requirements.lock for statistical replay. Native Windows, RTX 2060 6 GB, SDPA, greedy, no sampling. Greedy decoding can change with kernels, batch sizes, quantization and hardware. Never treat reruns on these records as fresh confirmation.

```powershell
python -m contact.assets --fetch
python -m contact.assets
python -m contact.sample ../holdout
python -m contact.lens prepare ../holdout/lens.json
python -m contact.summary sample ../holdout
python -m contact.design
python -m contact.separation
```

Before generation, archive the following **outputs in the disposable copy only** outside that copy. Preserve all inputs, in particular seal.json, legacy.json, records.json and lens/cases.json. Use an empty parent directory for the new contact-map.json.

* Under contact_data, archive the four model directories small, large, q4, granite, and failed. Archive packet.json, mapping.json, commitment.json, both rating files and generated CSVs except power.csv.
* Under contact_data/lens, archive all per-model outputs and results.csv. Keep cases.json and LICENSE.txt.
* In contact_data/summary retain cases.json alone.
* The original failed Granite screen contains NaN markers in Python's JSON dialect. Its digest is part of the audit trail. The precision wrapper expects this specific failure count and an empty FP16 test. If a rerun fails differently, document it as a deviation and keep the runs separate.

```powershell
$env:HF_HUB_OFFLINE='1'
foreach ($m in 'small','large','q4','granite') { python -m contact.run $m screen }
# Verify and publish all gates and axes before tests
foreach ($m in 'small','large','q4','granite') { python -m contact.run $m test }
python -m contact.precision screen
foreach ($m in 'small','large','q4') { python -m contact.lens $m screen }
# Lock the separate screens before proceeding
python -m contact.precision test
foreach ($m in 'small','large','q4','granite') { python -m contact.run $m decode }
foreach ($m in 'small','large','q4') { python -m contact.lens $m test }
python -m contact.lens audit
python -m contact.masking mask
# Publish only packet and commitment. Keep the mapping isolated
python -m contact.judge smol contact_data
python -m contact.judge phi contact_data
# Lock both rating files before linking
python -m contact.masking reveal
```

Stop on any error. Resume an interrupted generation at the same batch size with its intact parts and unchanged working directory. For analysis switch back to the CPU environment. Run contact.analysis, contact.audit and contact.report as modules without --check to build new results. Do not replace the original reference hashes. Compare by target, task, arm and reply. Random opaque keys and order change across regenerations. See [human evaluation](HUMAN.md) for key isolation and import.

## Selected checkpoint follow-up

Read [the follow-up protocol](SUMMARY_PLAN.md) before running. The original study supplied the discovery. Only the later records contribute to this test. In the disposable GPU copy run the following after archiving the old summary outputs.

```powershell
python -m contact.summary screen
# Publish the screen before proceeding
python -m contact.summary test
python -m contact.replicate --decode
```

The last command decodes both files independently. Run the CPU analysis with `python -m contact.replicate --check`. The primary event here is literal only. The separate masked packet predates this follow-up and covers the discovery and intervention study only.

## Paper and legacy work

[Study archive](STUDIES.md) retains older figures, commands and historical claims. Report-check modules now verify this archive alongside REPORT.md. The historical studies have their own frozen seeds and input requirements. Their silent or failed conditions remain in the published record.

To typeset PAPER.md and the six SVG figures into Paper.pdf use ReportLab 4.4.9 and `python -m contact.paper C:/Windows/Fonts` with Arial and Georgia installed. To rebuild Technical-report.pdf pass the path to the unchanged Technical-report.pdf from commit 76398c8 as a second argument and install pypdf 6.21.4. PDF metadata or font versions can change bytes. Compare the underlying tables and chart data.

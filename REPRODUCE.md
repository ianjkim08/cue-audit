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

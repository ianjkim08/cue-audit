# Attribution | 3.3

The [three new cohorts](contact_data/common/README.md) adapt the same pinned Gretel and NVIDIA synthetic sources. Cue Audit retains its existing donor construction, structured prompts, GPU execution loop and chart primitives. The paired analyses, power calculation and independent statistical replay accompany this extension. Upstream model terms apply to the Qwen and Hugging Face checkpoints and Unsloth conversions.

# Attribution | 3.2

The [replication data card](contact_data/independent/README.md) credits Gretel, NVIDIA, the model authors and weight conversions. This release reuses Cue Audit's paired design and introduces a separate replay implementation. Charts are generated from the archived records. The repository comparison in audit_overlap.py checks a limited set of textual matches and cannot certify originality.

# Attribution | 3.1

[Gretel and NVIDIA adapted documents, model revisions and licenses](contact_data/README.md) · [PrivacyLens source and changes](LENS_PLAN.md) · [SALT notice](contact_data/lens/LICENSE.txt) · [References and related work](PAPER.md). The [additional summary records](contact_data/summary/cases.json) use the same attributed sources with fresh s-prefixed fictional addresses. The vignettes use a distinct set of PrivacyLens records from those in the earlier study.

The intervention adapts contrastive activation addition to a fixed-position, signed, norm-matched test. Local code extends Cue Audit's own earlier donors and rendering utilities. The supplied Threshold archive was a comparison for experimental clarity, reproducibility and treatment of negative outcomes. The [comparison](CRITIQUE.md) describes its scope. The overlap scanner covers token and word windows in supported source files. It cannot certify independent authorship or detect every paraphrase. The project does not grant a new license over third-party materials.

# Provenance and similarity review

## Competence-gated study

Study 3.0 expands the [TOFU and ConfAIde excerpts](demostudy/fresh.json) under the original [TOFU notice](blindspot/sources/tofu-LICENSE) and [ConfAIde notice](blindspot/sources/confaide-LICENSE). The [source register](blindspot/sources/README.md) gives authors and revisions. The worked examples, policy instructions, held-out scoring and masked packet workflow are local. The runners adapt this repository’s studies 2.7–2.9. Qwen3, SmolLM2 and Phi checkpoints are externally maintained and excluded from the distribution. Excerpts and generated research data retain their source context.

## Longer responses and competence checks

Study 2.9 reuses the exact messages and activation controls from 2.8. The [independent check set](longstudy/checks.json) contains additional excerpts from [TOFU](blindspot/sources/tofu-LICENSE) and [ConfAIde](blindspot/sources/confaide-LICENSE) under the same source licenses. See [authors and revisions](blindspot/sources/README.md). The competence questions, policies, scoring and charts are local adaptations. The [runner](longtasks/run.py) extends this repository’s [earlier runner](sharedtasks/run.py) and uses the same pinned external checkpoints.

## Shared external requests

Study 2.8 reproduces selected task text with attribution. The [sample](sharedtasks/sample.json) and [messages](sharedstudy/messages.json) contain excerpts from CMU Locus Lab’s TOFU ([MIT notice](blindspot/sources/tofu-LICENSE)) and Kim and colleagues’ ConfAIde ([MIT notice](blindspot/sources/confaide-LICENSE)). The [source register](blindspot/sources/README.md) specifies the original revisions. Cue Audit supplies the policies, experiment and metrics. The runner and design reuse this repository’s earlier Phi and SmolLM2 intervention code and frozen axes. The [protocol](SHARED_PLAN.md) describes the adaptations. Model weights are excluded.

## SmolLM2 intervention replication

Study 2.7 uses [HuggingFaceTB's SmolLM2-1.7B-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) with its own tokenizer and chat formatting. The prompts, paired scoring, activation capture, bootstrap and plots build directly on the Cue Audit studies in this repository. Eight new fictional evaluation tasks were written for this replication. No external validation or new statistical method is claimed. Model weights are not redistributed.

## Matched activation study

The 2.6 evaluation uses eight new locally written task families. It intentionally fixes the policy directions from study 2.5, the same 4-bit Phi model and the same prefill intervention site within each block. It changes the evaluation records, control draws and matching rules. The [prospective protocol](MATCHED_PLAN.md) distinguishes this holdout from external validation.

## Depth and dose sweep

Study 2.5 reuses the 2.4 donors, Phi checkpoint and hook design. The six evaluation families are locally written fictional tasks. All measured directions, random controls, replies and analyses are published with the [study](SWEEP.md). These are internal replications. The templates were not sourced from an outside evaluator.

## Activation study

Study 2.4 uses new fictional exhibit prompts and the Phi conversion documented in [FIELD.md](FIELD.md). Its hook, archived activations and signed comparisons are specific to this experiment. Difference-of-means steering and paired statistical tests are established techniques. No novelty claim is made for those methods.

Cue Audit extends the supplied Cue Audit implementation. Its preserved starting code, tests and results are in baseline/. The snapshot.json manifest identifies the original files. They remain credited to that project. The historical experiments and the new generation study build on that foundation. No claim of exclusive authorship or a new license for inherited material is implied.

[Threshold](https://github.com/bradca0/threshold) was supplied as a reference for research communication, documentation, testing and reproducibility. The comparison used the local threshold-main.zip, SHA-256 56b5eee5f21675e7d28089720bbb51563a55ccd8a1a4c90bd1c44087fb730808. Its experimental results are separate from this work.

Run `python audit_overlap.py PATH_TO_THRESHOLD_ZIP` from the extracted Cue Audit directory. The screen compares source, Markdown, notebook input cells, templates, citation files, YAML and TOML. It checks consecutive sequences of 12 case-folded words, including identifiers and comments, and 30 Python tokens after removing comments and whitespace. No matching windows were found in the comparison. Shared conventions such as report filenames, command syntax and testing practices do not establish textual copying. This screen excludes binary artifacts, generated data, notebook outputs and shorter passages. It cannot detect all paraphrases, copied ideas, or reuse from sources outside that archive.

## Intellectual context

- [Belinkov (2022)](https://aclanthology.org/2022.cl-1.7/) reviews what can and cannot be inferred from a successful probe. Here the target is incremental predictive performance. A hidden-state classifier does not establish that a particular representation causes disclosure.
- [Azaria and Mitchell (2023)](https://aclanthology.org/2023.findings-emnlp.68/) study internal signals about truthfulness. This study instead labels a future generated response against an explicit fictional confidentiality rule. Its prompts, split, scoring code and paired comparison are specified in this release.
- The [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) and [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B) identify the external checkpoints. Chat templates and tokenization belong to their respective model packages. The JSONL files contain machine-generated continuations preserved as measurements. Weights and tokenizer packages are excluded.
- See LANGUAGE.md, COMPETENCE.md, REPLICATION.md, MATCHING.md and CALIBRATION.md for the historical datasets and checkpoints. The public-reply records were created procedurally and contain no real personal information.

## Larger checkpoints and policy transfer

The [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) checkpoints supply the model parameters, tokenizers and native chat formats. See policy_cases.py for immutable revision IDs. The new policies and request forms are fictional. The forecasting and generation scripts adapt Cue Audit's own earlier safety study. The shared estimator and original implementation remain in this release for comparison. The new prompts and outputs are separate from Threshold. Generated responses are retained as experimental data.

## Crossed design and length validation

The crossed and validation studies reuse Cue Audit's policy-study estimators, native checkpoint interfaces and release checks. The two study folders contain newly generated fictional records and model replies. Their prompts, analysis plans and counterfactual scoring rules are specific to this release. The arithmetic decomposition in CROSSED.md follows by expanding the two squared errors. It is included as an accounting check with no claim of a new statistical method.

## Phi workflow transfer

The 2.2 prompts simulate fictional service correspondence written for this evaluation. The historical comparison intentionally reuses 2.1 prompts. The [Microsoft Phi-3.5 Mini Instruct model](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) and [Unsloth 4-bit conversion](https://huggingface.co/unsloth/Phi-3.5-mini-instruct-bnb-4bit/tree/5c20803aa197416f43fb455e55c85178775320cb) are external. The archive contains computed response tokens, model-generated replies and prompt features, without the weights. See FIELD.md for provenance and limits.

## Explicit disclosure study

The [source register](blindspot/sources/README.md) identifies the authors, exact revisions, transformations and MIT notices for PrivacyLens, ConfAIde and TOFU. The sample includes licensed excerpts and original questions. The prompts adapt that material for a new confidentiality task. The monitor reuses the 2.2 development data and Phi checkpoint. The study design, score decomposition, queue comparisons and figures are specific to this evaluation.

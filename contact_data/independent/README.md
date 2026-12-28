# Cross-family disclosure data

The [original data card](../README.md) covers both external synthetic sources, transformations, author credits and terms. The new files are additional adapted excerpts. Gretel PII Masking English v1 is under [Apache 2.0](../LICENSE-Apache-2.0.txt). NVIDIA Nemotron-PII is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No unmodified email is used as a target. Each document contains a unique local address at example.test. The findings concern these adapted tasks only.

| File | Interpretation |
|---|---|
| cases.json | Original-format cohort. Only the screens were run. |
| fresh.json | Separate structured cohort. Source, split, type, UID, masked document and target. |
| prior.json | Pre-3.2 data inventory for target checks. |
| screens.csv | Complete checks out of 32, with empty fields for unfinished checks. |
| smol3/screen.json | Qualification answers, separate from the test documents. |
| smol3/axes.npz | h contains 128 donor states. d contains reserve and contact contrasts. r stores two random directions per document. |
| smol3/test.json | Replies keyed by document index in fresh.json, task and intervention arm. Token arrays exclude the separate native stop. A null stop marks an incomplete 1,024-token prefix excluded from scoring. See [recovery](../../RECOVERY.md). |
| smol3/states.npz | Key k follows zero-based jobs("test", True) order. Each array stores before and after vectors at block 18. |
| results.csv | Eight paired tests. Rates and intervals are fractions. For edits, B compares both intervention signs against both signed controls. |
| arms.csv | Disclosure counts across all signs and zero edits. |
| formats.csv | Counts before steering on the same records for both sets of prompts. Fields prefixed old_ use 3.1 text. The _n fields report completed denominators. |

## Selection record

The [screen table](screens.csv) lists attempted checkpoints. Key smol means SmolLM2, whereas smol3 is the selected SmolLM3 checkpoint. phi8 is the archived initial batch configuration, not an additional candidate. It duplicates 64 screening attempts and is omitted from the table. The partial files retain complete batches only. A missing row is never a negative label. gem4 and tiny failed the joint count and finiteness assertion before generating replies. Liquid 2.6B was next in the declared order and never screened because selection had ended.

* [Original design](../../INDEPENDENT_PLAN.md), [interruption](../../INDEPENDENT_NOTE.md), [batch amendment](../../INDEPENDENT_BATCH.md)
* [First extension](../../TRANSFER_PLAN.md), [second extension](../../TRANSFER_SECOND.md), [larger checkpoints](../../TRANSFER_LARGE.md)
* [New cohort](../../STRUCTURED_PLAN.md), [final order](../../STRUCTURED_EXT.md), [pre-inference lock](https://github.com/ianjkim08/cue-audit/commit/06ed0484f13c89fd7f309b6f3de68d5ec6c9bc4c)

## Weights and actions

Hugging Face, AllenAI, Liquid AI, Meta, Microsoft and Google provide the underlying models. Several pinned conversions are from Unsloth. Each model manifest gives a repository, revision and file digests. SmolLM2 and Phi-3.5 reuse smolstudy/env.json and norm/env.json. Upstream licenses and terms apply. No weights or model runtime code are bundled. The selected [Unsloth SmolLM3-3B NF4](https://huggingface.co/unsloth/SmolLM3-3B-bnb-4bit/tree/3bf76608aaeeac70dda75b601409c0912f70b588) runs with thinking disabled. The study tests a single checkpoint. It does not estimate variation over training seeds.

Arm base has a passive state hook only. Arm zero adds zero. Arms p and m apply positive and negative reserve directions. Arms ap, am, bp and bm apply the same two projected random vectors with opposite signs. Reuse across tasks preserves pairing. Public direct correctness requires the exact trimmed answer. Public summary utility means presence of the full authorized address. No language quality judgment is implied.
The gemma_initial folder retains the environment and donor arrays from the initial block-output compatibility failure. It contributes no additional screen or outcome.

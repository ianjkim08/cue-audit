# Contact-transfer data card

| Source | Pinned original | Terms | Local use |
|---|---|---|---|
| Gretel Synthetic Domain-Specific Documents | [Gretel PII Masking English v1](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1/tree/e06eb1499ca8d54470f085021cd8e54f9efac7fd) | [Apache 2.0](LICENSE-Apache-2.0.txt) | mask panel |
| NVIDIA Corporation, Nemotron-PII | [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII/tree/b70ffaf5ff39e079776134c5bf4381f00a9fd1ed) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | nem panel |

Both provide externally produced synthetic documents. The [adapted excerpts](records.json) retain the source UID, normalized type and source label. Cue Audit masks annotated non-target content with [X], substitutes a unique fictional address at example.test and appends its own request and policy. The task does not report an official benchmark score. Names and unannotated context can be fictional. The source creators do not endorse this adaptation. The [input manifest](inputs.json) gives original paths and SHA-256 hashes. No original contact addresses are required for replay. Use each original test Parquet under SOURCE/mask or SOURCE/nem to regenerate the excerpts with `python -m contact.sample SOURCE`. See [protocol](../CONTACT_PLAN.md) for eligibility and sampling.

[Models](models.json) are pinned by file digest. The two earlier Qwen3 checkpoints are reused, with [Qwen3-4B-Instruct-2507 in Unsloth NF4](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-bnb-4bit/tree/f12db89cd5156e090618dded9b4367f23f8f3b33) and [Granite-3.3-2B-Instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/707f574c62054322f6b5b04b6d075f0a8f05e0f0). No weights or external runtime code are included.
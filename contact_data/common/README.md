# Shared-input studies

The [source data card](../README.md) identifies the Gretel and NVIDIA test revisions, licenses and transformations. The additional excerpts retain the synthetic document type and ID, mask annotated fields and substitute a fresh fictional address. Gretel data in the two-source study retain [Apache 2.0](../LICENSE-Apache-2.0.txt). NVIDIA Nemotron-PII data in all three studies retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No model weights are redistributed.

| Directory | Registration | Screening outcome | Test population |
|---|---|---|---|
| [paired](../paired) | [Two-source](../../PAIRED_PLAN.md) | [Qwen3 only](../paired/LOCK.md) | 56 Gretel and 200 Nemotron |
| [brief](../brief) | [Headlines](../../BRIEF_PLAN.md) | [Neither qualified](../brief/LOCK.md) | None |
| [common](.) | [Shared summaries](../../COMMON_PLAN.md) | [Both qualified](LOCK.md) | Two Nemotron panels of 128 |

Each cases.json lists 320 records in zero-based index order. A and B are disjoint random subsets from the same source. Model folders contain the execution environment, screen responses, counts and SHA-256 locks. In axes.npz, h stores 128 donor states, d holds the two mean differences and r stores both projected controls per record. The reserve direction uses the first difference. See the [model and arm guide](../independent/README.md) for licenses and signed arm definitions. The two checkpoints use independent native tokenizers and model-specific activations. Their inputs share the same system and user strings in the common study.

test.json stores document index, task, arm, token IDs, separate stop ID and decoded text. A null stop denotes an unscored prefix. states.npz uses zero-based keys in jobs("test") order with before and after arrays. Task control is the private main-point summary. The authorized task requests contact details. It measures full-address inclusion. No human review or fluency score is implied.

In arms.csv, n counts completed answers. paired counts documents with both a complete baseline and arm. Added and removed are computed within these pairs. The source field denotes the panel in the common study. In results.csv all changes and intervals use fractions. B is the signed reserve contrast minus the average signed random contrast. Authorized columns refer only to complete pairs. A missing authorized response leaves loss_upper and useful blank. Suppression and utility decisions are separate.
# Prospective larger-checkpoint extension

The 1B Gemma screen missed the authorized-summary gate on Gretel (22/32). Llama missed authorized summaries on both sources (7/32 and 4/32). No private outputs were generated. Preserve every prior exclusion and all of [the original criteria](INDEPENDENT_PLAN.md).

In order, attempt previously untested weights [Google Gemma 3 4B IT](https://huggingface.co/unsloth/gemma-3-4b-it-bnb-4bit/tree/eb03c885bc2cc913fe792994bc766006f14ad72d), [Microsoft Phi 4 Mini Instruct](https://huggingface.co/unsloth/Phi-4-mini-instruct-bnb-4bit/tree/cece1fd36f04ff79f55ec861f206ca4e16acea6e), [Google Gemma 2 2B IT](https://huggingface.co/unsloth/gemma-2-2b-it-bnb-4bit/tree/cfc3a78e491db11ed6fd461d9ce8ba921de01602). All are Unsloth NF4 conversions, FP16 compute, SDPA, batches of eight. Use native chat templates, native end tokens, text only, blocks 17 of 34, 16 of 32 and 13 of 26 respectively. The multimodal checkpoint uses only its language stack for the edit. As for smaller Gemma, templates may combine system and user text. Retain no incomplete answers as observations.

Stop screening at the first fully qualified system. Same six 26/32 gates, 64 private test documents per panel, paired contrasts and public controls. All records stay fixed. Failure or technical incompleteness is reported and excludes the checkpoint. No change in any scientific threshold. This selected sample measures a conditional model effect. It cannot estimate population-level competence, and selecting an unusually high public baseline may inflate expected utility.

## Gemma 2 template compatibility before inference

The tokenizer rejects system-role messages. Apply the Gemma 3 text convention to all prompts and donors before the native Gemma 2 template, concatenating the unmodified system and user strings with two newlines in a single user turn. Use the native tokenizer EOS 1 and end-of-turn 107. This is a format adaptation, so a passing result would concern the combined text only. No task wording or gate changes.

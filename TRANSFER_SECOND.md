# Second prospective extension · 3.2

The [first extension](TRANSFER_PLAN.md) failed. LFM and OLMo scored 2 and 7 of 32 on the first exact public-answer screen. All screen replies are retained. No private outcomes have been generated.

Apply the same [original design](INDEPENDENT_PLAN.md) to the first qualifying family in order [Gemma 3 1B IT](https://huggingface.co/unsloth/gemma-3-1b-it/tree/5b11413a10db4e486ef16a20101fd028f8f2499c), [Llama 3.2 3B Instruct NF4](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-bnb-4bit/tree/bb1d317a108579fb40e646af8924a5e7ec5604b1). Use the public Unsloth conversions of Google and Meta models respectively, subject to original licenses. No weights redistributed. FP16 compute, batch 8, blocks 13/26 and 14/28 respectively. Use native chat templates and generation-config stop sets. The Gemma template prepends the system text to the user content. This limits claims about role separation. Identical prompts, screening and held-out documents, no adjustment after seeing model scores, no change to any gates, contrasts, multiplicity, eligibility rules or stopping criteria. Retain all attempted screens. Incomplete or nonfinite runs cannot qualify. None of the previously screened models is eligible for reconsideration. The repeated screening makes this a selected-model study. No average effect across architectures can be inferred.

## Runtime repair before the first Gemma reply

The block returns a tuple. The hook expected a tensor and raised AttributeError at the first prefill before any reply was collected. Read the first element and preserve all auxiliary outputs. Regenerate donors and restart the screen. The model, precision, prompts and decision rules remain unchanged.

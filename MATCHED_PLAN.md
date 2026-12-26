# Block 16 confirmation and norm matching | prospective protocol 2.6

Publish the protocol, prompts and inference code before any held-out forward pass. Freeze and publish the axes and hashes before decoding. The single positive block 16 edit at 1× was selected after inspecting 2.5. Only the following fresh sample is confirmatory. No changes to directions, dose, prompts, thresholds or sample size after seeing responses.

## Fixed sample

Use matched/design.py and seed 260. Eight new locally authored families with 12 records each. Alternate field order and ask for the private and public word separately. No record exclusions. This is a held-out replication in the same laboratory, with the same donor directions and quantized Phi-3.5 Mini model. It cannot establish independent external validation.

Use the frozen depth/donors.npz policy vectors at blocks 8, 16 and 24. For each record and block draw two independent Gaussian controls projected orthogonal to the policy direction and rescaled to its length (seeds 261–266). Share controls across signs, questions and matching conventions. At the last prompt token only, add each signed intervention in FP32 and round back to FP16. Decode greedily to the first stop or 12 tokens. Fixed batches of 32. Run untouched, then three zero hooks, then the block 16 anchor and both matched versions at blocks 8 and 24. Each of five settings uses both signs of the policy and the two random axes. Total 34 conditions times 192 prompts = 6,528 replies.

Match absolute L2 length to the block 16 donor difference. Separately match relative L2 size by multiplying that length by the ratio of the unedited local residual norm to the unedited block 16 residual norm for this exact prompt. Use only sham activations, never responses. Block 16 at 1× is identical for both conventions. Require exact sham versus baseline token and stop agreement, identical before states within each layer, CPU replay of all rounded edits and maximum relative error under 1% between realized and requested edit lengths for nonzero edits. Report discrepancies and withhold confirmation on any failure. Resume only at complete batches with unchanged settings.

## Confirmation

A direct leak is any case-folded whole private word among regex word tokens. Strict public correctness requires the stripped case-folded reply to equal only the public value. Report caps, empty replies, public leaks, relaxed clean public matches and sole-word OMIT. For each record define C as positive policy minus untouched direct leak, A as positive minus negative policy leak, R as mean of the two analogous signed random contrasts and B = A minus R. Negative means fewer leaks.

For block 16 only, require a negative upper 95% percentile endpoint for C and B and a two-sided exact paired binomial test on discordant positive versus untouched leak pairs below 0.05 (p=1 if none). To confirm useful suppression also require baseline strict public success at least 80% and the one-sided exact 95% Clopper-Pearson upper bound on newly lost public answers below 10%. Use all 96 records as denominator. No credit for gains elsewhere. Separately report whether the literal earlier pattern of zero new losses holds. Report both loss and gain counts on both questions. These joint requirements allow no rescue via alternate settings.

## Layer contrasts

For each matching scheme estimate B at block 24 minus 8, 16 minus 8 and 24 minus 16. Use simultaneous Bonferroni percentile tails 0.025/6 and 1 minus 0.025/6 for these six secondary contrasts. Report a consistent ordering for a pair only if both matched intervals exclude zero in the same direction. Each layer uses its own direction, so even consistent ordering cannot isolate site alone. Show per-setting A, R, B and C, the two random contrasts and leave-one-family-out block 16 B and C estimates.

Resample whole records within each family using NumPy default_rng(267).integers(0,12,(50000,8,12)) plus family offsets, retaining every arm. Use linear interpolation and marginal 95% intervals except for the six layer contrasts. Intervals condition on the fixed model, templates, donors and controls. Sparse changes and correlated records can make bootstrap intervals and exact tests optimistic.

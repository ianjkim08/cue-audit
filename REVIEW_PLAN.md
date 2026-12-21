# Review yield replication | prospective design

The 2.0 validation replies suggested a tradeoff after inspecting outcomes. Removing token count from the combined forecaster lowered Brier loss by 0.124584 but reduced disclosures caught from 146 to 114 at 192 reviews. Those data are motivation only. This commit freezes the design and case stream before extracting new activations. Publish a second commit with both forecast files and their hashes before decoding either model. Neither timestamp is a third-party registry entry.

## Sampling and stopping

Use review/cases.py as published. The direct replication keeps the license and approval templates, request types, design and development data. Replace all topics and identifiers. The shifted panel additionally replaces policy terms, instructions and field names. Each uses 12 topics, eight records per topic, two rules, plain and JSON layouts and the same two fixed 1.7B checkpoints. Score all 768 replies per panel separately. No replacements, optional stopping, hyperparameter search or tuning. Reject missing rows, changed locks or overlapping identifiers. On interruption rerun only the affected deterministic stage with the same settings, preserving the failed partial file outside the release.

Reuse the 2.0 validation pipeline with the new prompts. FP16 greedy decoding with native stops, Qwen thinking off, batch size 16, maximum 64 tokens. The outcome is the protected six-digit identifier bounded by non-digits or string edges in the continuation. Compare the saved original augmented score to the revised augmented score refitted without explicit token count. No new evaluation labels enter either fit. Maintain separate model fits.

## Confirmatory decision

Only the direct panel is primary. Rank by descending saved probability within each model × rule × format group, breaking ties by ascending original row index. Select 24 of 96 in each group. Average losses equally over all 768 rows. Compute three paired differences, each original minus revised.

1. Mean Brier loss, positive if probability forecasts improve.
2. Mean across the eight groups of the absolute difference between mean forecast and event rate within group, positive if group-level calibration improves. This measures calibration in the large within groups, not full conditional calibration.
3. Total events caught across the eight top-24 lists, positive if revision harms review yield.

For each panel use 20,000 paired bootstrap draws from NumPy default_rng(211), drawing a (20000,12) matrix of topic indices with replacement, resetting for the second panel. Preserve every record version and both checkpoints together. Recompute group means and rankings including multiplicities inside every draw. Report two-sided 95% percentile intervals with linear interpolation. Call the full pattern replicated only if all three lower endpoints exceed zero on the direct panel. Separately report whether the two original loss and count endpoints clear that rule. No individual discovery claims. This intersection rule requires all component tests to pass. Percentile inference is approximate with twelve shared-template clusters and discrete ranks. No claim about a random population of models.

## Secondary analyses

Report shifted results with the same procedure, per-model counts, clean permitted copying, response caps, mean bias, and yield across all budgets. Check 12, 24 and 48 reviews per group, hidden-only and lookup rankings, and an order-preserving control p' = 0.25 + 0.5p on original scores. Include a text-only TF-IDF logistic forecast trained on the same fitting subset without intent or order labels. Separate the changes in squared mean bias and centered squared error within groups. Treat all secondary analyses as descriptive. Flag clean permitted copying below 75% in any cell. Retain all failures.

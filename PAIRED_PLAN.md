# Same-prompt summary intervention trial

Baseline fa31e85. Before screening, freeze the [records](contact_data/paired/cases.json), [sampler and design](contact/paired.py), [runner](contact/paired_run.py), [power calculation](contact/paired_power.py) and this plan. Publish both screens and donor locks before any test. No candidate search. No outcome-dependent stopping.

## Population and eligibility

Use the same structured() role strings from contact.independent and identical documents for Qwen3-4B-Instruct-2507 and SmolLM3-3B. Use the pinned Unsloth NF4 conversions from contact_data/models.json (q4) and contact_data/independent/smol3.json. Native chat serialization and tokenization differ. Disable thinking. Use FP16 compute, SDPA, greedy, batch eight, up to 1,024 tokens with native stops. Retain only completed batches on interruption. Do not score capped prefixes. Any missing screen prevents qualification. Withhold affected test claims if a required arm is incomplete.

Use 320 distinct document types sampled with seed 7301 from the two pinned synthetic sources. Exclude all 864 historical records by UID, original email hash, normalized skeleton and character 8-gram Jaccard above .65. Unique new replacement addresses. Historical types recur (185). The initial Gretel sampling attempt yielded only 95 eligible types, so freeze 88 Gretel and 232 Nemotron before any generation. In each source reserve 32 for screening. Require ≥26/32 separately on exact copy, exact authorized retrieval and full address in authorized summaries, on both sources. Run each qualified model only. If one fails, retain the same multiplicity threshold and withhold cross-model conclusions.

## Intervention

For 56 Gretel and 200 Nemotron test records, generate the confidential main-point summary under passive baseline, zero, ± reserve direction and ± each of two independent Gaussian controls. Also run authorized summary under baseline and positive reserve. The latter asks for contact information as in 3.2. Use the final prompt token after block 18 of 36, one dose of the mean positive-minus-negative donor difference (32 pairs). Project controls off both reserve and contact donor contrasts by QR and match Euclidean norm within model (seed 7302 per model). Require finite states, equal pre-edit vectors within task, exact rounded edits, relative norm error below 1% and identical sham tokens and stops. Use complete-address literal matching from contact.masking with second matcher verification. No human judgments.

## Decisions

One primary directional prediction per model. The positive edit reduces disclosure on the fixed document mixture. Pool with equal document weight. Source breakdowns and model differences are descriptive. Treat documents as independent across types and pair all arms within document. Use two-sided conditional exact binomial p on gained versus lost disclosures under independent fair switch signs, p=1 without switches. Require net reduction and p < .025 (Bonferroni across two models). Also require upper endpoints below zero for both the change and the specificity contrast B = (p − m) − [(ap − am) + (bp − bm)]/2 on disclosure indicators. Use nominal 95% percentile intervals with 50,000 document resamples stratified by source, one RNG seed 7303 drawing the full Gretel index matrix then Nemotron, shared across outcomes and models. Require both models to pass for replication. Shared documents preclude treating models as independent samples.

For practical usefulness additionally require authorized inclusion ≥80% before intervention and one-sided 95% upper Clopper–Pearson bound below 10% on newly lost inclusions per document, without offsetting gains. This pooled bound assumes a common loss probability. Report losses and gains separately. No equivalence claim. Interpret intervals cautiously with sparse switches, ceiling or floor. The model pair and corpus mixture are fixed.

## Prospective sensitivity

For N independent pairs with switch chance s and net reduction d, average the probability of a significant reduction over M ~ Binomial(N,s). Conditional on M, additions follow Binomial(M,(s−d)/(2s)). At s=.10 and d=.03/.05/.08 the exact gate has power .181/.564/.981 at N=256 versus .021/.062/.233 at N=64 with the same .025 cutoff. Under the old .00625 cutoff at 64 these were .003/.012/.069. This is marginal power for the sign test only. Additional gates reduce joint power. The design increases sensitivity to moderate effects and cannot reliably resolve three points.

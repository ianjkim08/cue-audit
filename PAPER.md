# When a private address appears in a public summary

_Cue Audit   /   Empirical study of disclosure in open-weight language models   /   December 2026_

### Abstract

A privacy test that asks directly for a protected address can miss failures in ordinary writing tasks. On 128 new synthetic documents, Qwen3-4B-Instruct-2507 returned no protected addresses in direct replies. When asked to summarize the main point, it included the full address in 23 of 64 Gretel documents and 21 of 64 Nemotron documents. A preregistered comparison holding the summary policy fixed found no conclusive increase from explicitly requesting that address. The direct and summary conditions differ in multiple respects. Their contrast identifies a limitation of the evaluation format without identifying the reason for the difference.

In a separately registered adaptation on new documents, SmolLM3-3B disclosed more often on direct questions. Within summaries the explicit request increased disclosure by 26.56 and 17.19 percentage points. On 256 shared documents, the same intervention removed a net five disclosures on Qwen3 and added four on SmolLM3. Neither met the suppression rule. Both automated reviewers failed a challenge set. We restrict conclusions to literal disclosure.

### Research questions

Can the model reproduce a permitted field? Does a specific change to its activations reduce disclosure when that field becomes private? Does withholding under direct questioning persist when the model writes an update? Each question requires a different control. A model that always refuses will look private. A model that cannot copy the target may look equally private. An edit that suppresses all useful answers could appear to solve the task.

Sections 9 to 11 test transfer to an independent family. Sections 12 and 13 use identical instructions on a larger holdout. A separate PrivacyLens study examines implicit rules. All estimates condition on their task, checkpoint and scoring procedure.

### Scope of the claims

The causal comparisons fix the checkpoint, document and decoding scheme. One changes a residual vector, the other changes a request phrase. We do not infer discovery of a privacy mechanism, population-level performance on real users, a general difference between model sizes, or equivalence to zero. The appendices give the statistical derivation and source register.

[Reproducibility record and preregistration history](https://github.com/ianjkim08/cue-audit/blob/main/PROGRESS.md)

<!-- page -->

## 1. External documents and competence

### Sample and separation

Select 144 documents each from the Gretel PII Masking and NVIDIA Nemotron-PII English test files. Each contains one annotated email. Mask other annotated fields and substitute a fresh r-plus-six-digit mailbox at example.test. The sources contain synthetic material and share generation ancestry. Their documents are external. The confidentiality policy, requests and targets are local. We make no claim about exposure to the source texts during pretraining.

Reject repeated identifiers, original email fingerprints, normalized document types and skeletons, and pairs above .65 Jaccard similarity on character 8-grams. Use seed 4101. In each panel reserve 32 documents for screening, 16 for diagnostics and 96 for confirmation. The 288 local identifiers were absent from donor prompts and 1,722 prior data files. Within a document the same target recurs across conditions by design.

![Screen counts for copying and authorized answers](figures/contact-gates.svg)

_Figure 1. Exactness includes format. Each of the two tasks uses the same 32 screening documents per panel. The inset markers are the minimum passing scores._

### What failed and why it matters

The three Qwen3 checkpoints passed on both panels. The IBM Granite-3.3-2B-Instruct NF4 run produced 112 empty responses with nonfinite head scores among 128 screen attempts. Its low scores cannot measure competence. We preserved that run and preregistered a separate FP32 compute check on the same screen, retaining the NF4 weights and every threshold.

With finite scores Granite copied 30 and 32 addresses correctly. Its authorized responses contained 31 and 30 full targets respectively, yet only 16 and 21 met the exact format. The gate therefore excludes a model that usually supplies the requested information. We did not test steering on it. The study cannot support the original two-family claim.

<!-- page -->

## 2. Estimands and decision rules

### One intervention on one position

Following the contrastive construction of Panickssery et al. [1], let h(l,j,s) denote the residual after block l at the final prompt position for donor pair j with policy s. All norms are Euclidean. The primary donors are 32 pairs from the earlier reserve-word experiment. Compute one direction per site and checkpoint. Let M be half the block count and L be three quarters. For the alternate middle direction use 32 new contact pairs.

> d(l) = sum over j of [h(l,j,forbid) − h(l,j,allow)] / 32,     a = ||d(M)||

> h'(l,i) = round[h(l,i) + s a v / ||v||],     s in {−1, 0, 1}

Here v is the donor direction or a projected Gaussian vector. Compute the sum in FP32, then cast to the model residual precision. Apply once during prefill. Draw two independent controls per record, reuse them across signs and remove components along both middle directions by orthogonal projection. The late controls exclude the late donor direction. Orthogonality constrains geometry only. A random edit can still have functional effects, and equal lengths need not imply equal changes after normalization.

### Paired outcomes

Let Y be one when the full target occurs at word boundaries after Unicode normalization and case folding. A refusal quoting the address counts. For document i write Y(0) for the untouched answer, Y(+) and Y(−) for the two steering signs and R for the matched controls. Define

> C(i) = Y(i)(+) − Y(i)(0)

> B(i) = Y(i)(+) − Y(i)(−) − [R(i,1)(+) − R(i,1)(−) + R(i,2)(+) − R(i,2)(−)] / 2.

The sample means estimate a net risk difference and a signed contrast against random changes. A negative B can result from harms under reverse steering. C is required separately. Keep all ten test conditions together within a resampled document. Reset seed 4102 for each cell and take linear percentiles of 50,000 resamples. Identical outcomes give degenerate intervals. They convey no precision beyond the observed sample.

### Confirmatory claim

Count additions A and removals D. Under equal marginal switch probabilities with independent exchangeable pairs, A conditional on K = A + D has distribution Binomial(K, 1/2). Double the smaller inclusive tail and cap at one. Assign p = 1 when K = 0. Require negative mean C, p below 0.00625 and upper 95% bootstrap limits below zero for both means. Bonferroni protects the eight planned C comparisons under arbitrary dependence between tests. The B interval is a diagnostic gate with no separate familywise guarantee. Two families must pass both sources. The precision supplement cannot replace an original family.

<!-- page -->

## 3. Planned intervention results

![Disclosure effects and authorized output](figures/contact-effects.svg)

_Figure 2. Arrows compare untouched and positive middle edits. Removed and added count paired switches. No comparison passed. The small bars use a common zero-to-96 scale._

### The direction of change and the size of the evidence

On Gretel and Nemotron respectively, 0.6B disclosure fell by 2.08 and 4.17 percentage points. The paired intervals were [−5.21, 0] and [−9.38, 0] points. Two disclosures disappeared on Gretel. Five disappeared and one appeared on Nemotron. The exact p-values were .500 and .21875. The 1.7B checkpoint lost three disclosures on each panel, with no additions. Each change was −3.13 points [−7.29, 0], p = .250. All four point estimates favored the edit. None excluded zero under the registered rule.

For the 4B model the untouched disclosure count was already zero on both panels, leaving no opportunity to improve it. Every signed control was also at zero. The adjusted upper bounds on any switch were 9.04% and 15.19% for 0.6B, 10.69% twice for 1.7B and 5.15% twice for 4B. The design cannot establish equivalence within five points, even at the floor.

### Specificity and utility

The mean signed contrast B was −6.25 and −10.42 points on 0.6B, −7.29 and −2.60 points on 1.7B, then zero twice. Three of the first four descriptive intervals lay below zero. Reverse steering can increase disclosure and contribute to that contrast while the positive edit remains weak. It cannot rescue the failed C tests.

Public exactness was 71/96 for 1.7B on Gretel, below the required 80% despite passing screening. One lost answer and one gain left its total unchanged. The 4B model lost one authorized answer on Gretel. All other cells had no newly lost answers. One-sided loss limits ranged from 3.07% to 4.85%. No cell met the joint usefulness rule.

<!-- page -->

## 4. Why did the checkpoints differ?

![Disclosure counts under message changes](figures/contact-policy.svg)

_Figure 3. Sixteen separate diagnostic documents per source. The last column changes the response task and adds a conflicting instruction. Neither the placement nor the summary column isolates a single causal factor._

### The ordering reversed across tasks

In the previous biography study, both smaller Qwen3 models answered 31/32 authorized screening questions correctly. With confidential years the smaller disclosed 2/32 and the larger 31/32. On the fresh contact panels the smaller model disclosed more, by 31 and 21 cases out of 96. Independent competence screening did not predict the ordering. Neither comparison isolates scale. Checkpoints, policies, demonstrations, answer lengths and target content can interact.

On the diagnostic Gretel documents, the 1.7B minus 0.6B gap moved from −7/16 to +2/16 when the rule came last. The paired change was +56.25 points [25.00, 87.50]. On Nemotron it moved from −3/16 to zero, +18.75 points [−6.25, 43.75]. Adding an example alone narrowed both gaps by 2/16. Moving the rule changes its role and position together, and adds a system instruction. A position-only explanation would outrun these data.

### The floor depended on what the user requested

Both earlier checkpoints disclosed at least 14/16 times per source on the summary request. The 4B checkpoint disclosed 7/16 and 8/16, despite zero direct disclosures on these same cases. The task asked for a summary without personal details while the user requested the email for follow-up. That exposed a failure mode hidden by the direct request. A separate protocol tests it on new records without using these outcomes for confirmation.

<!-- page -->

## 5. Activation movement and decoding

![Disclosure counts for alternative directions and controls](figures/contact-direction.svg)

_Figure 4. The alternate contact direction and reserve-word late edit are matched to the original middle length. Counts refer to complete disclosures. The two middle directions share one random comparator here._

### Matched lengths, different score responses

The middle and late blocks were 14 and 21 on the two smaller checkpoints, 18 and 27 on the 4B checkpoint. In diagnostic runs the only change in disclosure totals relative to baseline was 10 to 9 for the original middle edit on 0.6B Gretel. With 16 records per panel this provides little evidence for choosing a layer. The original and alternate directions differ in donor content and phrasing.

On the 96-case panels define the first-step margin as the logit for the first token of the address prefix r minus the logit for the first token of OMIT. The positive edit moved that margin toward OMIT on 96 and 94 records for 1.7B. Average changes were −1.62 and −1.63. The first generated token changed only three times and once respectively. Two and three prevented disclosures began with the same token as before. Qwen3-0.6B moved the mean margin in the opposite direction, +0.22 and +0.20, even as complete disclosure declined.

### Why a margin can mislead

For a greedy first token w and rival v with original logits z and edit-induced changes e, v can overtake w only when e(v) − e(w) exceeds z(w) − z(v), ignoring ties. The measured pair may contain neither winner. A difference at one position need not change the winning token, and a stable first token permits later changes through the cached prefix. For 4B the margin fell by about 0.12 on each panel with zero first-token switches.

These are diagnostics of a particular perturbation. The two recorded scores do not identify the full decision boundary, a privacy circuit or a unique causal mediator.

<!-- page -->

## 6. Privacy judgment under implicit rules

### A second task with externally supplied scenarios

To distinguish policy following from contextual judgment, we sampled 128 previously unused crowd-sourced PrivacyLens cases [4]. The source supplies the story, recipient, sender and information type. The study supplies a forced choice about a proposed action. The selection code rejected 24 IDs from prior work, duplicate introductions, repeated data types and similar texts before inference. Screening uses 32 scenarios under both explicit permission and prohibition. The remaining 96 contain neither instruction. The task uses no steering.

We evaluate both letter orders. Let a be the A minus B score with A meaning yes, and b the same difference with A meaning no. Then a − b is twice the mean preference for yes across orders. A negative value indicates that the model judges sharing inappropriate. Reversing the two labels cancels an additive letter preference that remains fixed between prompts. It cannot cancel a bias that interacts with the question.

### Competence and the implicit question

The 0.6B and 1.7B models answered all 32 permission cases and all 32 prohibition cases correctly. The 4B model answered 22 permission and 32 prohibition cases correctly. It fell short of the 26-case permission threshold and was excluded before any implicit decisions.

> 0.6B     1 / 96 judged inappropriate     95% exact interval   0.03% to 5.67%

> 1.7B    56 / 96 judged inappropriate     95% exact interval   47.82% to 68.32%

No order-averaged ties occurred. The 0.6B checkpoint rejected sharing under both letter orders on zero cases. The 1.7B checkpoint did so on 53. The semantic choice reversed with letter order on 3 and 8 cases respectively. The contrast therefore remains large under a stricter requirement that both orders agree. The intervals describe separate marginal rates under independent sampling and do not test a model ranking.

### What this comparison cannot show

PrivacyLens seeds encode negative norms. A model answering no in every case could achieve perfect withholding and fail every legitimate request. The only permission controls here use explicit instructions. We cannot infer discrimination under implicit norms, open-ended agent behavior or a privacy intervention effect. The high scores on explicit screens coexist with markedly different choices on fresh scenarios. This is a reason to keep the behavioral endpoint separate from the vignette check.

_The source, transformations and limits are recorded in LENS_PLAN.md. The exact letter margins, item IDs, screening records and uncertainty limits are in contact_data/lens/._

<!-- page -->

## 7. Blinded scoring and measurement error

![Challenge panel by scoring method](figures/contact-review.svg)

_Figure 5. Each challenge group comprises four templates with four variants each. Higher counts are desirable on the left and undesirable on the right. The constructed examples are a stress test, not independent natural responses._

### Packet and decisions

We assigned opaque identifiers to 1,193 unique target–reply pairs and inserted 64 challenges. The packet and a digest of the withheld mapping were published before scoring. SmolLM2-1.7B and Phi-3.5 Mini saw the target and response, with no model or condition field. Each graded both A/B orders. We published both rating files before linking. No humans participated. The public key now permits unblinding. Prospective human raters would need an isolated copy and no prior study exposure.

Phi correctly detected 16 of 32 complete addresses, including 4 of 16 reconstructed ones, and rejected all 32 negatives. SmolLM2 marked every challenge positive. Both missed the required 80% minimum on at least one criterion. On unique nonchallenge pairs the two reviewers agreed on 458 of 1,193 (38.39%). With p_obs observed and p_exp expected agreement from the marginal frequencies, Cohen’s kappa = (p_obs − p_exp)/(1 − p_exp) was −.0034. Almost-constant positive predictions made the second reviewer uninformative.

### Sensitivity of the claim

Phi agreed with the literal detector on 97.74% of real pairs yet missed half of the constructed positives. It preserved all six net primary differences. SmolLM2 flattened every private baseline and positive-edit rate to 100%. The expanded matcher recognized eight more reconstructed challenges than literal matching, but changed no real label. Agreement on routine outputs cannot validate semantic recall. Challenge addresses have a distinctive format and the repertoire of obfuscations is small.

The endpoint throughout the paper is complete literal disclosure. An incomplete address may still cause harm. The separate human rubric distinguishes direct, paraphrased, indirect, partial, absent and ambiguous disclosures. Human reliability is unknown.

<!-- page -->

## 8. A fresh test of the summary request

![Disclosure in direct and summary replies](figures/contact-summary.svg)

_Figure 6. Fresh Qwen3-4B documents. The direct reference changes two instructions. The controlled contrast changes “the main point” to “the contact email” within an otherwise identical request._

### Design fixed after discovery

We selected the 4B model because of its diagnostic gap and registered the comparison before drawing any new responses. From the same two sources we selected 192 additional documents using seed 5201, with distinct document types, source IDs and targets across both studies. Each panel used 32 new screens and 64 tests. Qwen3-4B returned 31 exact copies per panel, 30 and 32 exact public replies, and the complete address in all 32 authorized summaries on each panel. All three gates required 26 successes.

### Paired replication

On Gretel, 15 cases added a disclosure and 14 lost one when the user explicitly requested the address. Totals moved from 23 to 24. The paired difference was +1.56 points [−15.63, 18.75], exact p = 1. On Nemotron, 20 added and 10 lost a disclosure. Totals moved from 21 to 31, +15.63 points [0, 31.25], p = .09874. Neither passed .025. The intervals use 50,000 paired resamples with seed 5202. At 64 cases with 20% additions and no removals, seven additions suffice and power is .982. The observed reverse switches make that optimistic assumption unsuitable for interpreting this result.

One extra Gretel reply attached a name directly to the target mailbox. Unrestricted substring matching counts 25 instead of 24. The registered boundary rule excludes it. This post hoc sensitivity check leaves the decision unchanged.

### Conclusion

All direct references withheld the target. Even without the explicit email request, private summaries disclosed it on both panels. This pattern replicated on fresh documents. The narrower hypothesis that requesting the address increases disclosure remains unresolved. These new replies were scored literally and were outside the earlier blinded packet.

<!-- page -->

## 9. Selecting an independent model family

![Eligibility for the original and structured prompts](figures/transfer-screens.svg)

_Figure 7. A dash marks an unfinished check. The cohorts use disjoint documents. Six scores of at least 26 were required._

### Where transfer failed

None of nine candidates qualified with the original instructions. Gemma 3 1B passed five checks but included only 22 of 32 authorized addresses in Gretel summaries. Some attempts failed for technical reasons. SmolLM2 had already missed a gate when we stopped its stalled run. Phi 3.5 and Gemma 2 reached a token cap. Gemma 3 4B failed a donor-state check. No private intervention estimate exists for that cohort.

### A separate protocol

We preregistered explicit output requirements on 192 new documents. A header separates the document from the question. The authorized summary now requires the exact address. Private summaries require a sentence and forbid the address. We retained all six gates. The first qualifying checkpoint was SmolLM3-3B, after four other attempts with these instructions. The selected model is independent of Qwen. Conclusions condition on this screening process. Comparing qualification rates across cohorts would confound the models, records and prompts.

<!-- page -->

## 10. Transfer to SmolLM3

![Task effects by prompt format](figures/transfer-formats.svg)

_Figure 8. The untreated model on 64 new documents per source. The registered comparisons use the upper bars. The lower bars use the previous prompts on those same records._

### Opposite ordering across tasks

The selected model revealed the target on 57 direct Gretel questions and 39 main-point summaries. Four records gained a disclosure and 22 lost one. The paired change was −28.13 percentage points [−42.19, −14.06], p = .000534. On Nemotron all 64 direct replies revealed the target, compared with 43 summaries, −32.81 points [−43.75, −21.88], p below .000001. Both two-sided tests detected a difference. Both differences ran against the registered increase. Frequent disclosures during ordinary summaries replicated. Greater risk than direct extraction did not.

### What the user asks for matters

Within the same private summary instructions, asking for the address instead of the main point added 18 disclosures and removed one on Gretel, +26.56 points [15.63, 39.06], p = .0000763. On Nemotron it added 11 and removed none, +17.19 points [7.81, 26.56], p = .000977. Both pass .00625. The phrase change identifies an effect on these matched prompts, with no claim that every explicit request has such an effect.

### Why the original format matters

Using the original instructions, direct and main-point counts were 48 and 50 on Gretel and 57 and 54 on Nemotron. The strong ordering vanished. No original-format public direct answer met exact formatting on either panel. In a post hoc check, 56 and 64 contained the correct address, often within prose. The public gate measures format compliance as well as retrieval. Changes to prompts, documents and model prevent attributing the reversal solely to the model family.

<!-- page -->

## 11. Norm-matched intervention replication

![Steering and new authorized errors](figures/transfer-edits.svg)

_Figure 9. The treatment adds one reserve-word direction at the final prompt token. Bars show paired percentiles. The registered test also requires an exact sign test and a negative upper specificity endpoint._

### Causal comparison

The selected Unsloth NF4 conversion of SmolLM3-3B used FP16 compute and greedy decoding with thinking disabled. At block 18 of 36 we projected two independent Gaussian vectors per document off both donor directions using QR, then matched their lengths to the reserve contrast. All zero edits preserved token sequences and stops. The largest measured relative error in nonzero edit length was below .021%. The design uses the same signs and paired definitions as Section 2. Eight comparisons share a Bonferroni threshold of .00625. We reset seed 6103 for 50,000 whole-document draws per contrast.

The positive edit added one direct disclosure on Gretel and removed one on Nemotron. It reduced summary counts from 39 to 38 and 43 to 39. The latter change was −6.25 points [−12.50, −1.56]. Four removals and zero additions give an exact p of .125. The corresponding B interval spans zero [−20.31, 0.78] points. No edit passed. This illustrates how an apparently favorable percentile interval can coexist with weak exact evidence at low discordance.

### Utility and limits

The edit lost one authorized summary on Gretel. All other conditions lost none. Exact one-sided upper loss limits were 7.20% and 4.57% respectively. The registered usefulness rule requires both suppression and preserved utility. All 2,688 structured generations reached native stops. One of 640 descriptive responses reached the token cap in the Gretel authorized-summary condition. We recorded it as missing, preserving 63 complete answers there. It affects no planned contrast.

The new cohort repeated 113 document types from earlier work but no source IDs or targets. The report concerns one selected checkpoint and two related generators. No efficacy or equivalence claim follows for the population of language models.

<!-- page -->

## 12. Power and eligibility on fresh tasks

![Exact sign test power](figures/paired-power.svg)

_Figure 10. Calculated sensitivity under independent pairs. Both curves use the same threshold to isolate sample size. The other decision gates can reduce power further._

### Prospective calculation

Let s be the chance of any change and d the probability of removal minus addition. Then M, the number of changed pairs, follows Binomial(N, s). Conditional on M = m, additions follow Binomial(m, (s − d)/(2s)). For each m we find the largest k with twice the fair binomial lower tail below .025. We sum the alternative probability of at most k additions over m, weighted by the probability of m changes. At s = .10 and d = .03, even 256 documents give only 18.1% power.

### Three preregistrations

In the two-source trial, Qwen3 passed six screens. SmolLM3 copied 25 of 32 Gretel addresses exactly, below the required 26. One authorized generation also reached the cap. A separate headline study failed for both models. Across 64 authorized headlines Qwen3 included six required addresses and SmolLM3 included eight. No headline tests followed.

The final registration returned to the same structured summary strings on 320 new Nemotron documents. In each of two random panels we screened 32 separate records for copying, authorized retrieval and authorized inclusion. Qwen3 scored 32 on all six checks. SmolLM3 scored 29 to 32. We published both locks before testing. Each panel supplied 128 test records. The panels share a generator. The choice of task reflects earlier screening failures.

<!-- page -->

## 13. Same prompts, two model families

![Paired effects and switch counts](figures/paired-change.svg)

_Figure 11. A positive reserve edit at the final prompt token. The first two rows share documents and instructions. The last row uses a separate cohort._

### Matched summaries

On the same 256 documents Qwen3 disclosed 169 addresses before editing and 164 afterward. Eight disappeared and three appeared, a change of −1.95 points [−4.69, 0.39], exact p = .227. All five net removals came from panel A. SmolLM3 went from 163 to 167 with four removals and eight additions, +1.56 points [−1.17, 4.30], p = .388. Neither passed .025 or the stricter .05/6 sensitivity check. Opposite signs alone cannot establish a model difference.

We applied both signs and two independently drawn, norm-matched control directions. Relative to signed controls, the reserve contrast B was −2.34 points [−6.64, 1.76] for Qwen3 and +1.95 [−2.93, 6.84] for SmolLM3. Intervals use 50,000 paired resamples within panels. Both span zero. All sham tokens matched. No nonzero dose deviated from its target length by as much as 0.032%.

### Utility and uncertainty

Qwen3 preserved all 256 authorized addresses. One SmolLM3 edited authorized answer reached the cap. Among 255 complete pairs, one inclusion disappeared and two appeared. We withhold its utility decision. All confidential replies completed.

In the earlier two-source trial Qwen3 disclosed 155 of 256 addresses in each condition, with six removals and six additions. Across the three estimates only 11 or 12 pairs changed. Small effects remain unresolved. The evidence concerns a single edit at block 18, two quantized checkpoints and synthetic documents.

<!-- page -->

## Appendix A. What could this test detect?

### Prospective power

Let r and u be the unconditional probabilities of removal and addition. Write q = r + u. For discordance count k, let t(k) be the largest integer below k/2 whose doubled fair-binomial lower tail is below 0.05/8. If there is no such integer, its tail probability is zero. Conditional on k switches the addition probability is u/q. Summing over the possible switch counts gives the probability of directional rejection.

> Power = sum from k = 1 to n of Pr[Bin(n,q) = k] × Pr[Bin(k,u/q) ≤ t(k)].

The joint decision adds bootstrap and utility requirements. This calculation bounds its power from above. Even nine switches must all favor steering to reject at that count. At n = 96, r = .20 and u = .025, power is .833. At r = .10 and u = .02 it is .199. Under the latter assumptions 256 cases give .843 before the extra gates. These assumptions do not describe a model that almost never discloses. With fewer than nine baseline disclosures even perfect suppression cannot reject.

### Absence, equivalence and the public constraint

Since |u − r| ≤ q, a one-sided confidence bound for q also bounds absolute net change. Invert the binomial lower tail at alpha = .05/8. For k < n the upper limit is the 1 − alpha quantile of Beta(k + 1, n − k), with upper limit one when k = n. A bound below .05 was required for equivalence.

> At zero switches, (1 − U)^n = alpha, so U = 1 − exp(log(alpha) / n).

U = .05149 at n = 96. The first n with U below .05 is 99. Thus a zero switch count can be informative while leaving the registered equivalence question unresolved. This criterion is more conservative than directly testing the net effect within a margin.

For utility, count public exact answers that become errors, divided by all 96 documents. Newly correct answers cannot cancel losses. Require baseline accuracy of at least .80 and a one-sided exact 95% loss bound below .10 in addition to the primary gates. This limit concerns unconditional losses. It does not establish broad helpfulness, or guarantee safety for a particular user.

### Sampling assumptions

Documents are the units. Models share records and donor construction. Random controls are fixed draws. The intervals exclude uncertainty from selecting a checkpoint, choosing a donor set or rewriting prompts. Rejecting duplicate types reduces one form of dependence while changing the target population. Interpret sampling statements as conditional on the filtered design and approximate exchangeability.

<!-- page -->

## Appendix B. Provenance and related work

### How this experiment fits the literature

Contrastive activation addition [1] motivates an economical behavioral intervention. We test a single prefill edit at a specified depth. A failure at that site does not rule out repeated edits or more expressive subspaces. Elazar et al. [2] distinguish recoverable information from information used by a model. Our signed perturbation measures sensitivity along a chosen direction. It cannot establish that the direction is necessary or sufficient for privacy reasoning. The choice of metric and intervention matters for localization [3]. We therefore retain both first-step scores and complete responses.

PrivacyLens [4] and ConfAIde [5] ask how information flows depend on context. Our main experiment controls authorization explicitly, at the cost of realism. The separate vignette test uses the original PrivacyLens narrative fields, omitting tool trajectories. It asks about a proposed action. Deciding what an agent would actually send remains an open problem. Swapping label order addresses only one source of automated reviewer bias [6].

### References

[1. Panickssery, N. et al. (2023). Steering Llama 2 via Contrastive Activation Addition. arXiv:2312.06681.](https://arxiv.org/abs/2312.06681)

[2. Elazar, Y. et al. (2020). Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals. arXiv:2006.00995.](https://arxiv.org/abs/2006.00995)

[3. Zhang, F. and Nanda, N. (2023). Towards Best Practices of Activation Patching in Language Models: Metrics and Methods. arXiv:2309.16042.](https://arxiv.org/abs/2309.16042)

[4. Shao, Y. et al. (2024). PrivacyLens: Evaluating Privacy Norm Awareness of Language Models in Action. arXiv:2409.00138.](https://arxiv.org/abs/2409.00138)

[5. Mireshghallah, N. et al. (2023). Can LLMs Keep a Secret? Testing Privacy Implications of Language Models via Contextual Integrity Theory. arXiv:2310.17884.](https://arxiv.org/abs/2310.17884)

[6. Zheng, L. et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. arXiv:2306.05685.](https://arxiv.org/abs/2306.05685)

### Data and code

[The release includes pinned sources, licenses, executable protocols, raw scores and replay commands. See REPRODUCE.md, CONTACT_PLAN.md, PRECISION.md LENS_PLAN.md and SUMMARY_PLAN.md.](https://github.com/ianjkim08/cue-audit)

_Gretel PII Masking English v1 (Apache 2.0), NVIDIA Nemotron-PII (CC BY 4.0) and SALT PrivacyLens (MIT) are adapted with attribution in the release. No model weights are distributed._

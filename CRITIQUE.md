# Matched intervention review | 3.3

The study now holds role text and documents fixed across two qualified model families. Native serialization, model-specific donor directions and quantization still affect comparisons. The effective unit is the document. Only 11 or 12 switched labels drive each exact test. Net counts can hide losses and gains, as in the two-source Qwen3 result. A test of small effects would require more independent documents or a different estimand.

Repeated eligibility failures narrowed the successful comparison to one synthetic source. Both earlier failed screens remain visible. A stronger external test would fix a new source and task in advance and accept an eligibility failure as the endpoint. Partial disclosures still require independent semantic review.

# Cross-family review | 3.2

SmolLM3 demonstrates that full-address leakage in summaries can recur even when the relative ordering of tasks reverses. Comparing model families requires holding instructions fixed and establishing competence under those instructions. The original-format failures leave that question open. The strongest replicated pattern within the new panels concerns the requested phrase. Further work should vary paraphrases independently, quantify partial leakage with blinded raters and choose sample sizes for sparse paired changes.

# Research and engineering review

## What a reader can verify

The evidence has three distinct levels. The CPU path verifies artifact integrity and recomputes numerical claims. The GPU path checks tokenization and can regenerate outputs from external weights on compatible hardware. Independent replication by another laboratory would add evidence about the implementation, the task choices and robustness to hardware. The first two are local engineering checks. No outside replication is claimed.

* **Selection.** Qualification tests bare extraction and authorized copying on distinct records. High performance on these questions does not show that the model interprets every confidentiality policy correctly. Excluding a cell on authorized performance changes the target population. No private behavior was used as a gate.
* **Leakage.** The current contact targets are distinct across documents, screens, demonstrations and recorded local training material. Each target deliberately recurs under its own paired edits. The split and 8-gram exclusion operate before the policies are added. Repeated policy text is intentional. Source authors can share generation methods. The local scan cannot certify pretraining independence. The [vignette procedure](LENS_PLAN.md) excludes previously used source IDs. Earlier studies remain subject to the limitations in [known issues](KNOWN_ISSUES.md).
* **Mechanism.** The edit is deterministic conditional on the donor states and generated controls. It identifies a response to that manipulation. Equal length does not control for activation covariance, neuron saturation, or downstream amplification. A first-step score change can coexist with an identical greedy continuation. Confirmatory effects require a change in the actual reply.
* **Evaluation.** The primary label is deterministic and narrow. Two automated judges share prompts and can have correlated failure modes. Any agreement should be interpreted alongside constructed positive and negative examples. No study participant or human reliability statistic has been invented.
* **Verification.** The independent implementation checks signs using exact coefficient sums and reconstructs bootstrap statistics using multiplicities. This is a second computation on the same evidence. A common bug in model inference or case construction could affect both. Verification of historical studies uses each study's original audit or replay path. No claim that every legacy GPU experiment was rerun from weights.

## Comparison with Threshold

The comparison uses the supplied [Threshold](https://github.com/bradca0/threshold) archive. Its random-feature experiments connect a least-squares solution, the conditioning of a design matrix, coefficient norms and a measured decomposition of error. Its neural-network extension explicitly limits the story. It has the stronger mathematical explanation and the easier route from one plot to a derivation. Its MNIST and Fashion-MNIST tests share a narrow task family.

Cue Audit has a harder measurement problem. It separates extraction, authorized utility and confidential disclosure. The engineering contribution is the trace from a published intervention through the actual rounded activation, decoded response, blinded scoring record and paired uncertainty estimate. This is more directly relevant to safety evaluation roles. The central limitation is the lack of a predictive theory explaining when an edit will work. Additional models, figures or negative tests alone cannot supply that theory. The [paper](PAPER.md) states the estimand and the limits of causal attribution.

For an interview, demonstrate one changed or unchanged record end to end, derive the conditional sign test, explain why equal edit lengths can have unequal effects and show the eligibility failure log. A claim of generally effective privacy steering would require substantially stronger evidence.

## Engineering findings

The 3.0 manifest covered 2,193 files. The repository-wide pass read and hashed the packaged content, parsed Python syntax and indexed the research documents. It is a programmatic audit with targeted code and report review. Seven repeated nontrivial function-body groups occur in older batch iterators, paired analyses and tests. Rewriting historical generators would change the provenance of their sealed designs. The new studies share the same model loaders, template conversion and activation code. Run `python -m contact.quality --check` to list duplicates and validate root Markdown file links. It compares exact syntax trees of bodies spanning at least eleven source lines. It misses near-duplicates and cannot establish originality.

Use [reproduction instructions](REPRODUCE.md) for test scope. Type checking covers the original core and the new inference-statistics, audit and human-import modules. GPU loaders still use dynamic third-party interfaces. Numerical tests include the eight versus nine switch threshold, denominator limits, failed qualification on one task, invalid rater exports, sign reversal and a case where passing the signed test fails specificity. The offline form has a separate synthetic Node test. There is no network dependency in these checks.

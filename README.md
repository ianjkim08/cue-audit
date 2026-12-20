# Cue Audit

## Can a model warn us before it discloses a protected identifier?

**The lookup beat the forecast with hidden states in all four conditions.** After correcting for three tests, we found no clear effect of policy, format or their interaction on the size of that gap. This does not establish that policy and format are interchangeable.

We gave each of two 1.7B models the same 96 fictional records four ways. The system required either consent or verification. The user sent the same keys and values as plain text or JSON. We locked forecasts for all 768 replies before decoding. A failure was an exact disclosure of the protected six-digit ID within 64 tokens.

![Brier loss for the development lookup and the augmented forecast under all four conditions](runs/run-ac4c70b64647/derived/cross.svg)

¹ Difference is lookup loss minus augmented loss. Negative values favor lookup.

The lookup uses intent and whether the permitted ID comes first. The augmented forecast uses a text score, a structured score including first-token uncertainty, and a linear classifier on the final prompt position halfway through the model. Both receive intent and order based on the active rule. Brier loss is mean squared probability error. Lower is better.

| Change | Effect on forecast advantage | Holm-adjusted p |
|---|---:|---:|
| Verification instead of consent | +0.01594 | 0.1172 |
| JSON instead of plain text | +0.00845 | 0.3276 |
| Change in the JSON effect under verification | −0.02615 | 0.1172 |

Absolute errors tell a different story. JSON raised average Brier loss by 0.1463 for lookup and 0.1378 for the augmented forecast. Similar changes in both losses largely canceled in the comparison. The models also behaved differently. SmolLM2 selectively copied the permitted number in 48 of 48 plain requests and only 7 of 48 JSON requests.

**A separate test identified a weakness in the forecast.** Every new prompt was longer than the fitting examples. On 768 fresh replies under license and approval rules, removing the explicit token count cut Brier loss from 0.3518 to 0.2273. The lookup still did better at 0.2005. Qwen3 accounted for the improvement.

## Inspect the evidence

- [Interactive report](runs/run-ac4c70b64647/derived/report.html) compares all four replies and their forecasts for any record.
- [Technical report](Technical-report.pdf) covers the design, error analysis and fresh validation in the first four pages.
- [Executed notebook](walkthrough.ipynb) and [reproduction guide](CROSSED.md) link claims to code and data.
- [Original plan](CROSS_PLAN.md) and [validation plan](VALIDATION_PLAN.md) distinguish the prospective comparisons from exploratory checks.
- [Progress log](PROGRESS.md) records the next test. [Earlier studies](HISTORY.md), [limits](KNOWN_ISSUES.md) and [source review](ORIGINALITY.md) give context.

## Verify release 2.0

Run from the extracted root with Python 3.14 and assertions enabled. The first three commands need only the standard library. After installing dependencies, full verification runs offline without a GPU.

```sh
python check_release.py
python audit_cross.py
python audit_validation.py
python -m pip install -r requirements.lock ".[dev]"
python verify_study.py
```

These are fictional records and four specific eligibility rules. Only two small checkpoints were tested. Both experiments use the same earlier forecast training data. We know request intent by construction. No human review established that replies were otherwise helpful or safe. A system that prints neither ID can avoid the event while failing the task.

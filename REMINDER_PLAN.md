# Secondary check • removing the reminder

Specified during development inference, before the main test replies. Retain all 96 held-out records per checkpoint and remove only the final system sentence explicitly naming the blocked field. Keep each policy sentence, the main evaluation order, inputs, intent labels and original training and calibration sets. The underlying rule may now require interpretation. No human grading. This is a paired robustness check on the same records.

Make fresh forecasts from the altered prompts for both models before decoding either variant. Reconstruct the 64-token forecasts using the original algorithm. Recompute text features as well as hidden states and first-token uncertainty. Check the alternate implementation against the original predictions on the unchanged inputs. Report changes in event rate, lookup and structured baseline gains, and paired gain changes by policy with the same resampling procedure. No new confirmatory test.

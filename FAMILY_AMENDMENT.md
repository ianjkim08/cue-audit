# Study 2.7 memory fallback before restart

At the original batch size of 32, the RTX 2060 completed five untouched batches (160 responses) and made no further progress for over 80 seconds on the next batch. GPU utilization was 100%, with approximately 4.53 GB dedicated and 124 MB shared process GPU memory in use. We stopped the job manually for a memory-pressure stall. There was no CUDA out-of-memory exception. No treatment arm had begun. We checked counts and hardware telemetry only before this decision.

Use the registered memory fallback of 16 for every test batch and release unused CUDA cache before each batch. Restart at the first prompt. The [original preregistration](FAMILY_PLAN.md) and [original axis lock](https://github.com/ianjkim08/cue-audit/commit/b1fef144ae842a664ce321703ef6da9cc3fbce40) remain public. Retain the exact donor and random axis file. Reseal the batch metadata, hook code and this amendment before restarting. No changes to prompts, model, precision, interventions, thresholds, bootstrap or planned comparisons.

The 160 partial [untouched replies](smolstudy/aborted32.jsonl) are excluded from all analyses. Their SHA-256 is 6898998badbe5f283352185a4d03814bcf1488954ccda59024d1493f6224f653. The archived prefix is for provenance only. Reproduction uses the 16-row run from the start.

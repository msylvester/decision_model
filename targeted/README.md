# Matched intent pairs

This is a controlled synthetic challenge based on six frequent errors from the first Bitext exam. It tests fine distinctions within familiar customer intents. It cannot establish transfer to unseen tasks.

Each pair shares background, question and option positions. Only the requested action changes. Both competing actions are always present. Menus contain 3, 9 or 27 options. The pair field is for auditing, never for model input.

- train.jsonl contains 1,000 pairs eligible for later training. Neither baseline was tuned on these records.
- test.jsonl contains 250 held-out pairs. Exclude them from model fitting, checkpoint selection and calibration.
- The two partitions use separate request phrases, context phrases and question wording. Source labels are specified by the template author. They have no independent human review. Repeated templates limit the number of independent observations.
- build.py checks normalized observation uniqueness against the existing mixed training corpus, Bitext validation, calibration and test and the additional frozen exam. check.py checks file hashes, pair structure and probability alignment.
- The new evaluation is deliberately enriched for known errors. Measure progress toward 90% on the original full Bitext test and confirm with independently sourced examples before claiming real-world accuracy.

From the repository root run python targeted/build.py and python targeted/check.py. For fresh CUDA inference use a clean copy with no v0.jsonl or v1.jsonl prediction files. Install training/cuda.txt and run python targeted/benchmark.py PATH_TO_V1_ADAPTER then python targeted/check.py. The first pass uses the pinned BF16 checkpoint. The second attaches V1. Results are keyed by split and zero-based row number. Each probability vector follows the original option order.

Accuracy counts individual answers. Both-correct accuracy requires both members of a pair to be correct. ECE uses ten equal-width top-confidence bins. Higher accuracy is better. Lower ECE is better.

## A100 results before V2

| Split and measure | Gemma V0 | Gemma + V1 |
|---|---:|---:|
| 2,000 candidate training rows | 86.00% | 90.45% |
| 500 held-out rows | 77.80% | 80.40% |
| Both correct across 250 held-out pairs | 56.40% | 62.00% |
| Held-out calibration error | 21.32% | 7.61% |

The candidate training result is descriptive. It does not meet the 90% full Bitext goal. See [summary](summary.json) for all six categories.

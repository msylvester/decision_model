# V3 improved classification and lost transfer accuracy

Keep V2 for general comparisons. Use V3 as a candidate for familiar classification tasks. It failed the rule and transfer targets.

## Original measures

| Exam | Questions | Vanilla | V2 | V3 |
|---|---:|---:|---:|---:|
| Bitext customer service | 2,391 | 83.23% | 87.33% | **98.58%** |
| Original transfer | 3,000 | **55.43%** | 54.90% | 52.70% |

This table uses the current A100 rerun. The earlier Bitext scores were 83.31% and 87.29%. The rerun used length-sorted batches of up to 16. V2 gained one net correct answer. Both historical transfer scores reproduced exactly. V3 got 2,357 Bitext and 1,581 transfer questions right. No exact case-insensitive Bitext observation appeared in training. The historical Bitext errors informed V2 data design, so keep this as a regression test.

| Original transfer task | Vanilla | V2 | V3 |
|---|---:|---:|---:|
| BoolQ | 74.8% | 75.8% | 83.6% |
| ARC Challenge | 57.2% | 60.4% | 54.6% |
| SNLI | 47.2% | 46.0% | 41.4% |
| SST-5 | 44.0% | 44.2% | 41.2% |
| CommonsenseQA | 54.4% | 53.8% | 50.6% |
| Original generated codes | 55.0% | 49.2% | 44.8% |

## Separate synthetic rule exam

| Task (500 rows each) | Vanilla | V2 | V3 |
|---|---:|---:|---:|
| Five readings | 52.2% | 53.4% | 50.0% |
| Change one reading | 65.8% | 99.2% | 50.0% |
| Change the cutoff | 96.8% | 100.0% | 50.0% |
| Change irrelevant cost | 74.2% | 76.4% | 54.8% |
| Missing evidence | 57.6% | 48.0% | 52.2% |
| Periodic beacon | 50.0% | 50.2% | 50.0% |
| All 3,000 questions | 66.10% | 71.20% | 51.17% |
| Both correct on 1,500 pairs | 32.80% | 46.40% | 10.73% |

V3 chose Release on all 2,000 questions in the five-reading, changed-reading, changed-cutoff and beacon tasks, even when Release appeared second. Each of those tasks balanced Hold and Release. That explains the four 50% results. V2's gain over vanilla came mainly from changing one reading. It gained 167 correct answers there and lost 14 across the remaining tasks combined.

V3 minus vanilla was −14.93 percentage points on this exam. The paired 95% bootstrap interval was −15.97 to −13.90 points, conditional on the six templates. The test reuses the same action names. To check for label sensitivity, rerun with fresh action names and counterbalanced mappings before drawing broad conclusions.

## Checkpoint selection and acceptance

All three epochs used 33,400 rows each on one A100 80 GB. Scores on the separate 600-row development split were 551, 561 and 567 correct. Epoch 3 won at 94.5%. The final tests played no role in selection.

The classification mean increased from 78.72% to 90.30%, passing retention. V3 missed the 60% transfer goal and all three new exam goals. V3 changed scoring, input formatting and training data together. This experiment cannot identify which change caused the regression.

[Full metrics](results.json) list models in order of vanilla, V2 and V3. [Procedure and test definitions](README.md).

> Historical V2 handoff. See [V3 results](v3/RESULTS.md) for the completed experiment.

# Decision model · end of V2

V2 is the selected specialist. Training has stopped. V3 has not started. Both trained adapters are saved locally outside Git. Use the same BF16 checkpoint for comparisons.

| Measure | Base | V1 | V2 |
|---|---:|---:|---:|
| Bitext accuracy | 83.31% | 85.91% | 87.29% |
| Bitext calibration error | 15.80% | 5.72% | 6.78% |
| Transfer accuracy | 55.43% | 55.60% | 54.90% |
| Fresh rule accuracy | 55.00% | 54.40% | 49.20% |

The 3,000-question transfer test found no clear overall gain (V2 minus base −0.53 percentage points, paired 95% interval −1.83 to +0.70). V2 got both questions right on 10.8% of new rule pairs versus 18.8% for base Gemma.

## Next experiment

First test whether more varied decision criteria improve transfer. Hold the base checkpoint, LoRA settings, training budget and scorer fixed. Compare equal-sized training sets. Change the rules while holding the observation and answer choices constant. Reserve new rule families and domains for the final exam. Treat the existing transfer suite as a regression check. Test dedicated Koa-style tokens separately.

[Training and original exams](targeted/V2.md) · [Transfer method](transfer/README.md) · [Transfer results](transfer/summary.json)

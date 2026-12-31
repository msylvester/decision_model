# V3 · Gemma with a pointer head

Can we improve decisions on unfamiliar rules while keeping V2 classification accuracy?

The [runner](run.py) starts from the same frozen Gemma 3 4B IT BF16 revision as V2. A fresh rank-8 Q/V LoRA adapter updates the last eight layers (524,288 parameters). The [pointer](../training/pointer_v3.py) projects the final prompt token and each option's last text token from 2,560 to 256 dimensions, then scores their dot products divided by 16. Padding is masked before softmax. Both projections include biases (1,311,232 parameters). Save and load both the adapter and pointer.

This is a causal Gemma implementation. Each later option sees earlier options. Kev's branch isolation is absent. Base and V2 use answer symbols. V3 uses option text with no letters. Changes to the prompt, scoring and training mix are combined, so the comparison cannot isolate their effects.

## Training

| Source | Records |
|---|---:|
| V2 train split | 23,399 |
| Policy pairs | 896 |
| Compositional rules | 1,680 |
| Dates | 900 |
| Missing evidence and controls | 525 |
| Programmed skills | 6,000 |
| Total | 33,400 |

[Rebuild](build.py) uses [Kev generators](https://github.com/jaredpalmer/kev/tree/87c385c7e2c4cf6e4464c9aab2ed3da198ab486b). This is a new sample. We use one seeded question per state, shuffle its options, retain soft targets and omit Kev's tokenizer admission filter. No extra Kev classification data. Three epochs, AdamW, adapter LR 5e-6, head LR 1e-4, maximum batch 8, token budget 3,200 with longer singletons. Select the earliest epoch with the best accuracy on the original 600 development rows.

## Frozen evaluation

[Split hashes](freeze.json) cover all inputs. The [new test](exam.py) has 250 matched pairs in each of six synthetic families. Five require an answer change. Irrelevant information must preserve the answer. Report accuracy and both-correct rate. Threshold tasks and the pulsar arithmetic example use narrow templates. The missing evidence task explicitly supplies an Unknown option. This tests specific transfer, not general intelligence. Public pretraining exposure is unknown.

Success criteria agreed before scoring

- At least 80% on the new 3,000 rows and at least five percentage points above vanilla Gemma. Require the lower endpoint of a paired 95% bootstrap interval above zero. Resample pairs within each family.
- At least 60% on the historical 3,000 transfer questions.
- At most one percentage point mean decline versus V2 across Bitext, banking, alternative questions, news, comprehension and targeted. Report option shuffle consistency separately.

Use the same cases and option order for all three models. No development decisions based on exam scores. [Preparation](prepare.py) checks exact normalized observation and question pairs. It cannot exclude semantic overlap.

## Reproduce from the repository root

Use Python 3.12. Keep the generator and CUDA environments separate. Supply the V2 adapter directory as v2/ on the GPU host. Avoid committing model weights or generated files.

```bash
git clone https://github.com/jaredpalmer/kev ../kev
git -C ../kev checkout 87c385c7e2c4cf6e4464c9aab2ed3da198ab486b
uv venv .venv-gen --python 3.12
uv pip install --python .venv-gen/bin/python datasets==5.2.0 transformers==5.27.1 torch==2.16.0 pydantic==2.14.4
PYTHONPATH=../kev .venv-gen/bin/python v3/build.py
.venv-gen/bin/python transfer/build.py v3/runs/transfer
PYTHONPATH=training python3 v3/prepare.py v3/runs/transfer/exam.jsonl
# On a fresh CUDA machine with the generated splits
bash v3/job.sh
```

The GPU job writes results/ with row-level probabilities, epoch checkpoints and a selected checkpoint name. Use a new output directory for each run.

## Score new cases

From the repository root, use the CUDA environment with the original backbone and selected directory. Scores are uncalibrated probabilities over the supplied options. Keep observations and questions in the same format as training.

```bash
echo '{"observation":"A claim requests $49.","question":"Approve amounts strictly below $49. Reject all others. Which action applies?","options":["Approve","Reject"]}' | PYTHONPATH=training python v3/predict.py "results/train/$(cat results/train/selected)"
python v3/report.py results
```

The generated training set contains 10,001 Kev-derived records with 9,496 distinct observation/question pairs. Some contrast sets reuse the original case. The evidence subset includes 256 soft targets. These counts describe this project's regenerated sample.

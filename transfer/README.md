# Transfer test

This benchmark asks whether the Bitext and mixed-task adapters transfer to tasks withheld from project fine-tuning. The term zero-shot applies to our adaptation. We cannot audit Gemma pretraining for exposure to public datasets. Some skills overlap, including sentiment and comprehension.

## Design frozen before scoring

Each task has 500 questions. The prompt replaces "Customer message" with "Observation" for every model. No demonstrations or tuning. The paired comparison uses the same BF16 backbone and tokenizer revision as the A100 training runs. V0 is the base checkpoint. V1 and V2 load only their respective adapter on a fresh copy of V0. The V2 checkpoint was selected on the preceding development set.

| Source | Task | Split |
|---|---|---|
| [BoolQ](https://huggingface.co/datasets/google/boolq) | Answer yes or no from a passage | Validation |
| [ARC Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | Answer science questions | Test |
| [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) | Determine entailment, contradiction or neutrality | Test, labeled rows |
| [SST-5](https://huggingface.co/datasets/SetFit/sst5) | Choose one of five movie sentiment ratings | Test |
| [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) | Answer everyday reasoning questions | Validation |
| Generated pairs | Assign invented codes from numeric rules | 250 fresh panels, two dimensions each |

The rule test uses a different mapping per panel. Its first threshold separates the two dimensions. The top band is a distractor throughout. Both-correct measures whether both answers were correct for the same panel. All six tasks have equal weight. There are 2,750 distinct observations.

The primary test requires V2 accuracy of at least 80% and a positive lower endpoint for the 95% paired bootstrap interval on V2 minus V0. We resample within tasks 10,000 times with both questions from each panel kept together. Uncertainty is conditional on these tasks. Individual intervals are descriptive, with no correction for multiple comparisons. Secondary metrics include V1, pooled top-choice calibration error (10 equal-width bins), and public-only accuracy.

## Reproduce from the repository root

Install PyArrow and NumPy in addition to training/cuda.txt. Use Python 3.12 and curl. Place the original V1 and V2 adapter folders under scratch/v1 and scratch/v2. The build downloads pinned splits and checks normalized observations against prior data. Input text stays outside Git. Predictions are stored in source order by row ID even if the file is length-sorted.

    python transfer/build.py scratch
    python transfer/benchmark.py scratch
    python transfer/report.py scratch

Inference requires new prediction files. To reproduce metrics alone use build and report with the committed predictions. The arrays in summary.json are in V0, V1, V2 order. Treat the exam as a regression set if its results guide later training.

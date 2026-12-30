# decision_model

Gemma 3 4B IT ranks 2–27 supplied answers in one forward pass. This experiment measures how LoRA changes accuracy and confidence calibration.

**Status** — The local 4-bit MLX baseline is complete. Full fine-tuning and the NVIDIA benchmark are pending.

## Quick start

From the repository root, check the training data with Python 3.12. This requires no GPU or model download.

```bash
python training/train.py check
```

Expect 21,399 training rows and 600 validation rows. See the [GPU pilot](#vastai-single-gpu-pilot) for training instructions.

## Baseline results

| Evaluation | Cases | Accuracy |
| --- | ---: | ---: |
| Bitext held-out | 2,391 | 81.60% |
| Banking | 500 | 82.00% |
| Alternative questions | 500 | 58.20% |
| News | 500 | 59.00% |
| Question comprehension | 500 | 61.60% |
| Shuffled options | 500 | 91.20% |

Gemma selected the same answer across all five rotations in 82 of 100 groups. See the [full results](evals/summary.json).

## How scoring works

A request supplies the observation, question and options. Gemma reads them once. We select the next-token logits for A–Z and @, mask absent choices and normalize across supplied options. Cross-entropy uses the zero-based answer_index only as the target. The original output head stays frozen. Rank-8 adapters update query and value projections in the last eight transformer layers. No answer text is decoded. This version supports 2–27 choices. It has no dedicated ordinal head.

## Files and data

- [training/gpu.py](training/gpu.py) runs the NVIDIA pilot, evaluation and training. [Configuration](training/config.json) sets the adapter, learning rate and epochs. CUDA batch size defaults to 8.
- [training/train.py](training/train.py) contains the shared split and Mac MLX trainer. [Prompt](training/prompt.py) matches the frozen baseline.
- [bitext](bitext), [choices](choices) and [mixed](mixed) contain prepared source records, question menus, training data, provenance and build scripts. Use mixed/train.jsonl once. The task files duplicate its contents.
- [baseline](baseline) stores the original MLX training-split benchmark. [evals](evals) holds the frozen additional questions, checksums, results and scripts. The Bitext exam is choices/test.jsonl. Preserve these directories and write new predictions in runs/.
- 21,899 mixed rows. The split reserves 500 for development and adds 100 from Bitext validation. Fit on 21,399 rows. Select by equal-weight mean accuracy over six development groups. Related examples stay together. Calibration is separate. All five additional tasks now have training data. After tuning these exams measure familiar tasks. They cannot establish new-task transfer.
- Prepared data only. The source cards and license notes are in the dataset READMEs. Keep private pending redistribution review, particularly for AG News. Do not upload credentials or weights.

## Mac weights and checks

The existing Hugging Face cache contains mlx-community/gemma-3-text-4b-it-4bit at revision 4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e. See the load call in training/train.py. The weights stay outside Git. On another Apple Silicon Mac, install training/requirements.txt in a fresh Python 3.12 environment and use hf download with that revision first.

    python training/train.py check
    python training/train.py smoke

Smoke tests verify mechanics only. Prior MLX smoke loss rose over four steps on seven cases. Do not infer learning from that check. No full adapter has been trained.

## Vast.ai single-GPU pilot

Use one verified A100 80 GB instance with a CUDA 12.8 compatible driver, Python 3.12, and 60 GB free storage. Transfer a clean Git archive from the local checkout via SSH. Avoid forwarding GitHub credentials. Check transfer and disk rates before renting. This script does not provision or terminate hosts. Destroy the rental after copying results back. Stopping alone may retain storage charges.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r training/cuda.txt
    python training/train.py check
    python training/gpu.py tiny
    python training/gpu.py pilot --steps 40 --batch 8 --out runs/pilot

The GPU loader downloads unsloth/gemma-3-4b-it at bf46152c47f5dd20b896357cb51abc4c03b8ee8c and runs BF16. MLX 4-bit results are historical context. Benchmark the exact BF16 model before and after. The 40-step pilot gives a rough training-only time estimate, excluding setup and evaluations. Check finite loss, peak memory and development metrics. Reduce batch size if needed. This trainer uses one GPU. Do not launch eight independent copies.

## Full experiment after the pilot

    python training/gpu.py eval --out runs/before
    python training/gpu.py train --out runs/fit
    python training/gpu.py eval --adapter runs/fit/best --out runs/after
    python training/compare.py runs/before runs/after

Use fresh run directories. Training starts fresh after the pilot. Epoch zero is eligible for best, so an unchanged baseline can win. Check metrics.jsonl before claiming improvement. Adapter snapshots do not contain optimizer state. Copy the full runs folder back before terminating the instance. Only evaluate frozen exams for the planned comparison. ECE uses 10 bins and uncalibrated top-option confidence.

# Gemma baseline • evaluation v1

These data are for evaluation only. Keep them out of training, prompt selection and calibration. Zero-shot means withheld from this project's Bitext adaptation. The base model's pretraining exposure is unknown.

## Frozen inputs

- E01 uses 25 test messages each for 20 banking intents. Every example includes all 20 choices. The topic is still customer support. The option names differ from Bitext.
- E02 uses five new questions with 100 template examples each. The labels follow explicit facts or sentiment cues. These are simple controlled checks.
- E03 uses 125 test stories per AG News category. This measures transfer to one additional domain.
- E04 uses 125 synthetic order scenarios. Each has four questions. The ordered and received product questions use identical menus and different answers.
- E05 uses 100 additional banking requests. Each has five cyclic rotations of one five-option menu. Report both unchanged answers and correctness on every rotation. These are correlated observations. The probability range measures the maximum minus minimum probability of the designated correct answer per group, averaged over groups.
- Bitext uses the original held-out 2,391 examples and two withheld question phrasings. Synthetic templates may overlap training despite removal of normalized duplicates.

Banking77 source [PolyAI](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6), CC BY 4.0. Labels reformatted and sampled. AG News source [fancyzhx](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4). Its license field is unknown. Check rights before redistribution. Group IDs for public data use zero-based test row numbers. Bitext attribution is in the choices directory.

## Reproduce

From the project root, use the existing MLX environment on Apple silicon. The model is mlx-community/gemma-3-text-4b-it-4bit, snapshot 4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e. Use the pinned test parquet files as work/bank.parquet and work/news.parquet to rebuild. The build script requires PyArrow. The frozen JSONL is sufficient for inference.

    uv run --with pyarrow python outputs/evals/build.py work
    work/mlxenv/bin/python outputs/evals/run.py zero
    work/mlxenv/bin/python outputs/evals/run.py bitext
    python3 outputs/evals/report.py

Existing predictions resume by row. Preserve this directory as the baseline. Use a separate run directory without existing predictions for a new checkpoint. Reuse the same model precision, tokenizer, prompt and options. Compare by zero-based row ID, since predictions are saved in batch order. The answer key is excluded from the prompt. Scores use one forward pass and a softmax restricted to the supplied answer symbols. ECE uses ten equal-width top-confidence bins. Inference seconds exclude setup and tokenization. Report paired results by group, since aggregate accuracy combines tasks with different numbers of options. No model was fine-tuned or calibrated.

# Bitext baseline preparation

Input is ../choices/train.jsonl. Use the original line order and zero-based answer_index for scoring only. prompt.py renders a single question with single-symbol choices A through Z plus @ for choice 27. Validate that symbols have unique single-token IDs before inference. Archive prompt, tokenizer, checkpoint and precision for reuse. The last symbol can introduce position bias. Check reordered menus separately.

report.py expects predictions.jsonl in this directory with row, correct and probabilities fields. It summarizes accuracy and uniform random guessing by option count. Training-set results measure fit. Use the untouched test split to assess generalization after freezing training.

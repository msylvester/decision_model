# Mixed training set v1

Use train.jsonl alone. It includes the original 16,899 Bitext examples and 5,000 new decisions. The five task files are copies with task and group metadata for auditing. Do not append them again. Only observation, question and options go into the prompt. The zero-based answer_index identifies the target.

Each new task receives 1,000 rows as a pilot allocation. Banking uses 20 supplied intents. News uses 250 examples per topic. Alternative questions cover prior calls, counts, contact method, timing and frustration. Comprehension uses four questions on each of 250 orders. Order testing uses 200 additional banking requests with five cyclic permutations each. The two synthetic tasks use deterministic labels and limited template families. No independent human review was performed.

Validation, calibration and test sets are unchanged. The new tasks have no dedicated development split. Do not tune on the evaluation files. After adaptation these are held-out examples from familiar tasks. The original baseline has already been inspected. Use fresh independent tasks for future zero-shot claims. Normalized text checks do not rule out paraphrases.

Rebuild with python build.py /path/to/parquet-directory using PyArrow and the original sibling choices and evals directories. Save each linked train parquet file as bank-train.parquet or news-train.parquet respectively.

- [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/data), CC BY 4.0. Sampled and reformatted with shuffled choices.
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4/data), sampled and reformatted. License marked unknown. Check terms before redistribution.
- [Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/tree/430d1a89bd93bd1fa23c16f29dd53e73f0087443), CDLA-Sharing-1.0. See ../choices for preprocessing.

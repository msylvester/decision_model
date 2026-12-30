# Bitext intent classification pilot

Source: [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/tree/430d1a89bd93bd1fa23c16f29dd53e73f0087443), Bitext. Data and derived splits under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). See report.json for source revision and checksum.

Run python3 prepare.py in an empty working directory to regenerate. Each JSONL line contains the trimmed instruction and intent. The script retains one row per case-folded word sequence, quarantines conflicting groups, and splits by intent with seed 42. Formatting differences are collapsed. Similar synthetic templates may remain in different splits. labels.json maps intents to categories.

Use train for fitting, validation for model selection, calibration for temperature scaling, and test only for final comparisons. This is a closed-set synthetic benchmark. It contains no independent urgency or frustration scores.

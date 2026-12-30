# Bitext • supplied options

Source [Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/tree/430d1a89bd93bd1fa23c16f29dd53e73f0087443). Derived data under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).

Each JSONL line has one observation, a question and a shuffled list of options. Feed only these three fields to the model. Use answer_index as the zero-based target during training or scoring. It identifies the original Bitext intent under options.json. No probabilities were assigned. The model must learn scores for the supplied options.

One example per deduplicated request. The original partitions are unchanged. Use train to fit, validation to select a checkpoint, calibration to adjust confidence and test for final evaluation. Six question phrasings are available before testing. Two are reserved for test. All ask about intent.

Menus have 3, 9 or 27 choices. For shorter menus the script randomly chooses between a shared group and random alternatives. Shared groups include close alternatives such as requesting and tracking refunds. Some options overlap. The original label is the scoring key. Human reviewers have not resolved ambiguities.

Report accuracy and calibration separately by menu size. Use all 27 choices for a full routing benchmark. For order sensitivity, reshuffle each held-out menu and compare the selected answer text. Every menu includes the answer. This cannot measure rejection of unsupported requests or transfer to new tasks. These are generic JSONL examples. A trainer must support variable option counts and mask padding. Open-Jev TOD may shortlist menus over 16 options.

To rebuild from the earlier prepared splits run python3 build.py /path/to/bitext with assertions enabled. Seed 42. Outputs are written beside the script.

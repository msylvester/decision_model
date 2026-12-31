#!/bin/bash
set -euo pipefail
export PYTHONPATH=training HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pip install -q -r training/cuda.txt
python v3/smoke.py
python v3/run.py base results/base
python v3/run.py v2 results/v2 --adapter v2
python v3/run.py train results/train
python v3/run.py v3 results/v3 --adapter "results/train/$(cat results/train/selected)"
echo COMPLETE

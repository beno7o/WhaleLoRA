#!/usr/bin/env bash
# Every experiment of EVALUATION.md, in order (about 4-5 h on an RTX 5050 laptop GPU).
# Run from the repository root with the virtual environment active, after `python -m src.data --build-cache`.
set -euo pipefail
mkdir -p logs
SPLIT=${SPLIT:-grouped}

python -m src.baseline_frozen --split "$SPLIT"                       2>&1 | tee "logs/frozen_${SPLIT}.log"
for SEED in 42 43 44; do
  python -m src.train --split "$SPLIT" --method lora --seed "$SEED"   2>&1 | tee "logs/lora_${SPLIT}_s${SEED}.log"
done
python -m src.train --split "$SPLIT" --method full --seed 42          2>&1 | tee "logs/full_${SPLIT}_s42.log"

python -m src.evaluate models/frozen_${SPLIT} models/lora_${SPLIT}_s42 models/lora_${SPLIT}_s43 \
  models/lora_${SPLIT}_s44 models/full_${SPLIT}_s42 --latency 200 --cpu-latency 50 2>&1 | tee "logs/evaluate_${SPLIT}.log"
python -m src.analysis --split "$SPLIT"                              2>&1 | tee "logs/analysis_${SPLIT}.log"

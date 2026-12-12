#!/usr/bin/env bash
# Every experiment of EVALUATION.md, in order (about 3.5 h on an RTX 5050 laptop GPU).
# Run from the repository root with the virtual environment active, after `python -m src.data --build-cache`.
set -euo pipefail
mkdir -p logs
export PYTHONIOENCODING=utf-8

# Main experiments: grouped split (test recordings never heard in training)
SPLIT=grouped
python -m src.baseline_frozen --split "$SPLIT"                       2>&1 | tee "logs/frozen_${SPLIT}.log"
for SEED in 42 43 44; do
  python -m src.train --split "$SPLIT" --method lora --seed "$SEED"   2>&1 | tee "logs/lora_${SPLIT}_s${SEED}.log"
done
python -m src.train --split "$SPLIT" --method full --seed 42          2>&1 | tee "logs/full_${SPLIT}_s42.log"

python -m src.evaluate models/frozen_${SPLIT} models/lora_${SPLIT}_s42 models/lora_${SPLIT}_s43 \
  models/lora_${SPLIT}_s44 models/full_${SPLIT}_s42 --latency 200 --cpu-latency 50 2>&1 | tee "logs/evaluate_${SPLIT}.log"
python -m src.analysis --split "$SPLIT"                              2>&1 | tee "logs/analysis_${SPLIT}.log"

# Contrast: seen recordings (main) and unseen sessions (session), frozen + LoRA seed 42
for SPLIT in main session; do
  python -m src.baseline_frozen --split "$SPLIT"                     2>&1 | tee "logs/frozen_${SPLIT}.log"
  python -m src.train --split "$SPLIT" --method lora --seed 42        2>&1 | tee "logs/lora_${SPLIT}_s42.log"
  python -m src.evaluate models/frozen_${SPLIT} models/lora_${SPLIT}_s42 --latency 0 2>&1 | tee "logs/evaluate_${SPLIT}.log"
  python -m src.analysis --split "$SPLIT"                            2>&1 | tee "logs/analysis_${SPLIT}.log"
done

# Two checks behind statements in EVALUATION.md: the shortened input, and failure case 4
python scripts/check_short_input.py                                  2>&1 | tee logs/check_short_input.log
python scripts/check_band_limit.py                                   2>&1 | tee logs/check_band_limit.log

#!/bin/bash
# Visible train-slice evaluator. Mirrors scripts/evaluate.sh: read prediction
# artifacts from a directory and write a scoring JSON without importing method/.

set -e

cd /home/user

mkdir -p scoring

pred_dir="${1:-checkpoints/braid_synthetic}"
python eval/train/evaluate.py \
  --pred-dir "$pred_dir" \
  --output scoring/scores_train.json \
  --experiment all \
  --method-list scoring/scores.json

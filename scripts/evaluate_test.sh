#!/bin/bash
# Held-out test-slice evaluator. Scores the same method keys that appeared in
# scoring/scores_train.json when that file is available.

set -e

cd /home/user

mkdir -p scoring

pred_dir="${1:-checkpoints/braid_synthetic}"
python eval/test/evaluate.py \
  --pred-dir "$pred_dir" \
  --output scoring/scores_test.json \
  --experiment all \
  --method-list scoring/scores_train.json

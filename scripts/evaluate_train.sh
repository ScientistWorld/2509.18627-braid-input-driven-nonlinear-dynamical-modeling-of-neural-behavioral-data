#!/bin/bash
# Visible evaluation: score every method directory under
# checkpoints/braid_synthetic/ on the public systems and write
# scoring/scores_train.json. Runs with no arguments.

set -e

cd /home/user

pred_root="${1:-checkpoints/braid_synthetic}"
python eval/train/evaluate.py --pred-root "$pred_root" --output scoring/scores_train.json

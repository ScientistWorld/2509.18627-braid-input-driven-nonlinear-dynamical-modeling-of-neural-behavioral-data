#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

rm -rf checkpoints/braid_synthetic
mkdir -p checkpoints/braid_synthetic

BRAID_EPOCHS="${BRAID_EPOCHS:-450}" bash scripts/baseline.sh dpad
BRAID_EPOCHS="${BRAID_EPOCHS:-450}" bash scripts/method.sh

# Exercise the paper's second residual section without adding an unreported
# method to official scores.
python -m method.train \
  --variant braid_stage2 \
  --simulation trig_behavior \
  --output-dir tmp/braid_stage2_smoke \
  --seed 1 \
  --state-dim 2 \
  --stage1-dim 1 \
  --n-sequences 32 \
  --seq-len 96 \
  --horizons 1,2,4 \
  --epochs 60

bash scripts/evaluate.sh /home/user/checkpoints/braid_synthetic
bash scripts/evaluate_train.sh /home/user/checkpoints/braid_synthetic
bash scripts/evaluate_test.sh /home/user/checkpoints/braid_synthetic
python eval/audit_split_scores.py

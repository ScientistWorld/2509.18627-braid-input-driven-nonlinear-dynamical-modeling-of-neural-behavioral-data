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

python -m method.train \
  --variant braid_nonlin_k \
  --simulation trig_input \
  --output-dir checkpoints/braid_synthetic \
  --seed 0 \
  --state-dim 1 \
  --horizons 1,2,3,4,5 \
  --epochs "${BRAID_EPOCHS:-450}"

python -m method.train \
  --variant dpad \
  --simulation trig_input \
  --output-dir checkpoints/braid_synthetic \
  --seed 0 \
  --state-dim 1 \
  --horizons 1,2,3,4,5 \
  --epochs "${BRAID_EPOCHS:-450}"

bash scripts/evaluate.sh /home/user/checkpoints/braid_synthetic
bash scripts/evaluate_train.sh /home/user/checkpoints/braid_synthetic
bash scripts/evaluate_test.sh /home/user/checkpoints/braid_synthetic
python eval/audit_split_scores.py

#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

for variant in braid_nonlin_a braid_nonlin_k braid_nonlin_cy braid; do
  python -m method.train \
    --variant "$variant" \
    --simulation trig_behavior \
    --output-dir checkpoints/braid_synthetic \
    --seed 0 \
    --state-dim 1 \
    --horizons 1,2,3,4,5 \
    --epochs "${BRAID_EPOCHS:-450}"
done

python -m method.train \
  --variant braid \
  --simulation spiral \
  --output-dir checkpoints/braid_synthetic \
  --seed 0 \
  --state-dim 2 \
  --horizons 1,2,3,4,5 \
  --epochs "${BRAID_EPOCHS:-450}"

python -m method.train \
  --variant braid_nonlin_k \
  --simulation trig_input \
  --output-dir checkpoints/braid_synthetic \
  --seed 0 \
  --state-dim 1 \
  --horizons 1,2,3,4,5 \
  --epochs "${BRAID_EPOCHS:-450}"

bash scripts/evaluate.sh checkpoints/braid_synthetic

#!/bin/bash
# Run the paper's method: BRAID stage 1 with a nonlinear behavior decoder
# (Table 2 "BRAID Nonlin Cz"), state dimension = ground truth, m-step loss with
# m = 1..5, Adam lr 1e-3, batch 32, up to 2500 epochs with early stopping
# (patience 200) for both stage 1a and stage 1b, and the paper code's retry
# initialization with 5 attempts per system (init_attempts / "RTR5": keep the
# attempt with the smallest stage-1a validation loss). Trains every benchmark
# system (public and test pools) and writes the query forecasts to
# checkpoints/braid_synthetic/braid/, then scores the public systems.
#
# Usage: bash scripts/method.sh

set -e

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -m method.train \
  --variant braid \
  --name braid \
  --seeds 0,1,2,3,4 \
  --init-attempts 5 \
  --out-root checkpoints/braid_synthetic \
  --epochs 2500 \
  --patience 200

bash scripts/evaluate.sh

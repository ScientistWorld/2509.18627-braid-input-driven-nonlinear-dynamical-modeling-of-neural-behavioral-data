#!/bin/bash
# Reproduce the reference end to end: BRAID and its baselines on every
# benchmark system, then the train-side and (where present) hidden-test scores.
# Runs inside the compute container (GPU recommended), workspace at /home/user.

set -e

cd /home/user

if [ ! -f data/benchmark/manifest.json ]; then
  echo "data/benchmark/ is missing (it is tracked in git; see scripts/download.sh)" >&2
  exit 1
fi

rm -rf checkpoints/braid_synthetic
mkdir -p checkpoints/braid_synthetic

bash scripts/method.sh
bash scripts/baseline.sh all
bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi

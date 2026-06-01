#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

name="${1:-all}"
epochs="${BRAID_EPOCHS:-450}"

case "$name" in
  all)
    python -m method.train --variant dpad --simulation trig_behavior --output-dir checkpoints/braid_synthetic --seed 0 --state-dim 1 --horizons 1,2,3,4,5 --epochs "$epochs"
    python -m method.train --variant linear_braid --simulation trig_behavior --output-dir checkpoints/braid_synthetic --seed 0 --state-dim 1 --horizons 1,2,3,4,5 --epochs "$epochs"
    python -m method.train --variant dpad --simulation spiral --output-dir checkpoints/braid_synthetic --seed 0 --state-dim 2 --horizons 1,2,3,4,5 --epochs "$epochs"
    python -m method.train --variant dpad --simulation trig_input --output-dir checkpoints/braid_synthetic --seed 0 --state-dim 1 --horizons 1,2,3,4,5 --epochs "$epochs"
    ;;
  linear_braid|dpad)
    python -m method.train --variant "$name" --simulation trig_behavior --output-dir checkpoints/braid_synthetic --seed 0 --state-dim 1 --horizons 1,2,3,4,5 --epochs "$epochs"
    ;;
  dpad_spiral)
    python -m method.train --variant dpad --simulation spiral --output-dir checkpoints/braid_synthetic --seed 0 --state-dim 2 --horizons 1,2,3,4,5 --epochs "$epochs"
    ;;
  dpad_trig_input)
    python -m method.train --variant dpad --simulation trig_input --output-dir checkpoints/braid_synthetic --seed 0 --state-dim 1 --horizons 1,2,3,4,5 --epochs "$epochs"
    ;;
  *)
    echo "Unknown baseline '$name'. Use all, linear_braid, dpad, dpad_spiral, or dpad_trig_input." >&2
    exit 2
    ;;
esac

bash scripts/evaluate.sh checkpoints/braid_synthetic

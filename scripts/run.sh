#!/bin/bash
# Reproduce the reference end to end inside the gym container (GPU
# recommended, no internet needed): build the benchmark if it is missing (it is
# tracked in git, so normally it is present), train BRAID (scripts/method.sh)
# and its baselines (scripts/baseline.sh) on every system, then write
# scoring/scores.json, scoring/scores_train.json and scoring/scores_test.json.
# The hardening check (variants, brute force, probe, shortcuts) is
# redteam/hardening/check.sh.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [ ! -f data/benchmark/manifest.json ] || [ ! -d eval/test/answers/spiral_lowdata ]; then
  python eval/test/build_benchmark.py
fi

bash scripts/reproduce.sh
python validate.py --post-design || true

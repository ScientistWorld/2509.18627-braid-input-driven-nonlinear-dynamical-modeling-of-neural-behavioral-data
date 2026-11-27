#!/bin/bash
# Score every method directory under the prediction root on the public
# systems (data/benchmark/<sim>/public_*.npz) and write scoring/scores.json.
# Uses only eval/; never imports method/.
#
# Each method writes <pred_root>/<method>/<sim>/<system>.npz with
# y_pred (256, 16, n_y) and z_pred (256, 16, n_z) for every system listed in
# data/benchmark/<sim>/ (see data/braid_benchmark.py and briefing/evaluation.md).
#
# Usage: bash scripts/evaluate.sh [pred_root]

set -e

cd /home/user

pred_root="${1:-checkpoints/braid_synthetic}"
python eval/train/evaluate.py --pred-root "$pred_root" --output scoring/scores.json

#!/bin/bash
# Hidden-test evaluation: score every method directory under
# checkpoints/braid_synthetic/ on the hidden test systems and write
# scoring/scores_test.json (any previous file is removed first). Runs with no
# arguments. Methods that are missing outputs, write malformed or non-finite
# forecasts, or do not forecast at all get the worst value of every metric.

set -e

cd /home/user

pred_root="${1:-checkpoints/braid_synthetic}"
rm -f scoring/scores_test.json
python eval/test/evaluate.py --pred-root "$pred_root" --output scoring/scores_test.json

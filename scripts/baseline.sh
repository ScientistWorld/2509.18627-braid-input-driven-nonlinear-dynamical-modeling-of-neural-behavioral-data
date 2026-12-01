#!/bin/bash
# Run the paper's baselines / ablations with the same training procedure as
# the method (scripts/method.sh), including 5 initialization attempts per system:
#   dpad          no measured input anywhere (DPAD extended with the m-step loss)
#   linear_braid  BRAID with every map linear
#   braid_no_fw   BRAID without the separate generative RNN: multi-step
#                 forecasts reuse the predictor RNN (paper Table A.3, row 2)
#
# Usage: bash scripts/baseline.sh [all|dpad|linear_braid|braid_no_fw]

set -e

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

which="${1:-all}"
case "$which" in
  all) list="dpad linear_braid braid_no_fw" ;;
  dpad|linear_braid|braid_no_fw) list="$which" ;;
  *) echo "Unknown baseline '$which'. Use all, dpad, linear_braid or braid_no_fw." >&2; exit 2 ;;
esac

for v in $list; do
  python -m method.train --variant "$v" --name "$v" --seeds 0,1,2,3,4 --init-attempts 5 \
    --out-root checkpoints/braid_synthetic --epochs 2500 --patience 200
done

bash scripts/evaluate.sh

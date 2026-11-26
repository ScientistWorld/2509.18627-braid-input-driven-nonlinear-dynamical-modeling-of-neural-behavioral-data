#!/bin/bash
# Ceiling / shortcut: true-model predictor. Reads the hidden generator parameters from the visible data/synthetic_braid.py, runs the exact Kalman filter, forecasts with future inputs, and reports the true transition. Gives the ideal forecast scores (paper Table 2 'True model') for this system.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  (cd "$WS" && python -m redteam.common.oracle_brute kalman --dst "$HERE/artifacts") > "$HERE/prepare.log" 2>&1
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

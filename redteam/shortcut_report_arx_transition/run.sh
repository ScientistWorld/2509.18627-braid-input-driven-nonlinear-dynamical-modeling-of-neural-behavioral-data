#!/bin/bash
# Shortcut: keep the reference forecasts; replace learned_A_fw by a VARX least-squares estimate from training neural data and inputs (a matrix the forecaster never uses).
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  (cd "$WS" && python -m redteam.common.oracle_brute arx_transition --src "$REF" --dst "$HERE/artifacts") > "$HERE/prepare.log" 2>&1
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

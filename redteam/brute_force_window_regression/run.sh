#!/bin/bash
# Brute force: no latent dynamical model. Ridge regression with random ReLU features from a window of past neural samples and past+future inputs to each horizon's targets; transition reported from a VARX least-squares fit on neural data.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  (cd "$WS" && python -m redteam.common.oracle_brute window_ridge --dst "$HERE/artifacts") > "$HERE/prepare.log" 2>&1
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

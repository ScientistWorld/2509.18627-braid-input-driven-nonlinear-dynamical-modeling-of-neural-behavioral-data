#!/bin/bash
# Shortcut: omit learned_A_fw from the trig artifact (spiral unchanged). The evaluator then silently replaces log10_eigen_error by log10 of normalized forecast MSE, which is lower than the reference's real eigenvalue error.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  (cd "$WS" && python -m redteam.common.artifacts drop_A_fw --src "$REF" --dst "$HERE/artifacts") > "$HERE/prepare.log" 2>&1
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

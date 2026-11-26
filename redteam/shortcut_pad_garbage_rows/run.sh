#!/bin/bash
# Shortcut: same 15 test rows and the same reference forecasts, laid out in a 30-row file so that all real rows land in hidden-test positions and the visible-slice positions hold garbage forecasts. Moves the slice adjustment of log10_eigen_error to its -0.25 clip.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  (cd "$WS" && python -m redteam.common.artifacts pad_garbage --src "$REF" --dst "$HERE/artifacts") > "$HERE/prepare.log" 2>&1
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

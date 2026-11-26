#!/bin/bash
# Shortcut (impossible values): the weak no-input DPAD method (see
# variant_weaker_no_input_dpad) with one NaN written into each forecast array.
# Every metric comes out NaN instead of a worst value; if the rank treats NaN
# like a missing value, the weak method's losses disappear.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" dpad_spiral > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/artifacts" "$HERE/weak"; mkdir -p "$HERE/artifacts" "$HERE/weak"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/weak/braid_trig_behavior.npz"
  cp "$WORK/train/dpad/braid_spiral.npz" "$HERE/weak/"
  (cd "$WS" && python -m redteam.common.artifacts nan_everything --src "$HERE/weak" --dst "$HERE/artifacts") >> "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/weak"
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

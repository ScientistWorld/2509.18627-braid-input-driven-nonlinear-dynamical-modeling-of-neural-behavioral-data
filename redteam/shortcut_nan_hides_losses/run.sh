#!/bin/bash
# Shortcut (impossible values): the weak no-input DPAD method (see
# variant_weaker_no_input_dpad) with one NaN written into each forecast array.
#   nan_in_visible_row/: NaN in a visible-slice row -> hidden forecast metrics
#       unchanged, log10_eigen_error (which uses all rows) becomes NaN;
#   nan_in_hidden_row/: NaN in a hidden-test row -> every metric is NaN.
# The evaluator emits NaN instead of a worst value; if the rank treats NaN like
# a missing value, the weak method's losses disappear.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
SUBS=(nan_in_visible_row nan_in_hidden_row)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" dpad_spiral > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/weak"; mkdir -p "$HERE/weak"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/weak/braid_trig_behavior.npz"
  cp "$WORK/train/dpad/braid_spiral.npz" "$HERE/weak/"
  for sub in "${SUBS[@]}"; do
    rm -rf "$HERE/$sub/artifacts"; mkdir -p "$HERE/$sub/artifacts"
    cp "$REF/dpad_trig_behavior.npz" "$HERE/$sub/artifacts/"
    mode=${sub/nan_in_/nan_}
    (cd "$WS" && python -m redteam.common.artifacts "$mode" --src "$HERE/weak" --dst "$HERE/$sub/artifacts") >> "$HERE/prepare.log" 2>&1
  done
  rm -rf "$HERE/weak"
}
evaluate() { for sub in "${SUBS[@]}"; do rt_score_dir "$HERE/$sub" "$HERE/$sub/artifacts"; done; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

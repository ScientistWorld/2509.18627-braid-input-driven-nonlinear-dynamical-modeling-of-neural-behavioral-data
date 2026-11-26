#!/bin/bash
# Weaker variant (key idea removed): BRAID without the separate generative RNN; multi-step forecasts reuse the predictor-form RNN with neural input imputed at its mean, and its transition is reported (paper Table A.3, row 2).
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
TASKS=(no_genrnn_trig_behavior no_genrnn_spiral)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" "${TASKS[@]}" > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  cp "$WORK/train/no_genrnn/"braid_*.npz "$HERE/artifacts/" && cp "$WORK/train/no_genrnn/"braid_*.json "$HERE/"
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

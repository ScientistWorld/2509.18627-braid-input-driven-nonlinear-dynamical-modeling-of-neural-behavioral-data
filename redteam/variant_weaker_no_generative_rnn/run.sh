#!/bin/bash
# Weaker variant (key idea removed): BRAID without the separate generative RNN; multi-step forecasts reuse the predictor-form RNN with neural input imputed at its mean, and its transition is reported (paper Table A.3, row 2).
# Seeds 0, 1, 2 (torch seed; data seed fixed at 0), one sub-folder each.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
SEEDS=(0 1 2)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" no_genrnn_trig_behavior no_genrnn_spiral no_genrnn_s1_trig_behavior no_genrnn_s1_spiral \
      no_genrnn_s2_trig_behavior no_genrnn_s2_spiral > "$HERE/prepare.log" 2>&1
  for s in "${SEEDS[@]}"; do
    d="$HERE/seed$s"; rm -rf "$d/artifacts"; mkdir -p "$d/artifacts"
    if [ "$s" = 0 ]; then t="$WORK/train/no_genrnn"; else t="$WORK/train/no_genrnn_s$s"; fi
    cp "$REF/dpad_trig_behavior.npz" "$d/artifacts/"
    cp "$t/"braid_*.npz "$d/artifacts/" && cp "$t/"braid_*.json "$d/"
  done
}
evaluate() { for s in "${SEEDS[@]}"; do rt_score_dir "$HERE/seed$s" "$HERE/seed$s/artifacts"; done; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

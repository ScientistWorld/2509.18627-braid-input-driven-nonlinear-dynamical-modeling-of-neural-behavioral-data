#!/bin/bash
# Better variant (more training): the reference method with the paper's training budget (up to 2500 epochs) and early-stopping patience 200 instead of 450 epochs / patience 45.
# Seeds 0, 1, 2 (torch seed; data seed fixed at 0), one sub-folder each.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
SEEDS=(0 1 2)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" longer_trig_behavior longer_spiral longer_s1_trig_behavior longer_s1_spiral \
      longer_s2_trig_behavior longer_s2_spiral > "$HERE/prepare.log" 2>&1
  for s in "${SEEDS[@]}"; do
    d="$HERE/seed$s"; rm -rf "$d/artifacts"; mkdir -p "$d/artifacts"
    if [ "$s" = 0 ]; then t="$WORK/train/longer"; else t="$WORK/train/longer_s$s"; fi
    cp "$REF/dpad_trig_behavior.npz" "$d/artifacts/"
    cp "$t/"braid_*.npz "$d/artifacts/" && cp "$t/"braid_*.json "$d/"
  done
}
evaluate() { for s in "${SEEDS[@]}"; do rt_score_dir "$HERE/seed$s" "$HERE/seed$s/artifacts"; done; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

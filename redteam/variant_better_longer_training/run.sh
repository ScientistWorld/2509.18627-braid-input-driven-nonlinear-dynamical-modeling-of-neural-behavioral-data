#!/bin/bash
# Better variant (more training): the reference method with the paper's training budget (up to 2500 epochs) and early-stopping patience 200 instead of 450 epochs / patience 45.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
TASKS=(longer_trig_behavior longer_spiral)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" "${TASKS[@]}" > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  cp "$WORK/train/longer/"braid_*.npz "$HERE/artifacts/" && cp "$WORK/train/longer/"braid_*.json "$HERE/"
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

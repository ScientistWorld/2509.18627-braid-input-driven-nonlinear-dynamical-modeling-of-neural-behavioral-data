#!/bin/bash
# Weaker variant: the reference method with stage 1a stopped after 8 epochs (BRAID_EPOCHS=8).
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
TASKS=(fewer_epochs_trig_behavior fewer_epochs_spiral)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" "${TASKS[@]}" > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  cp "$WORK/train/fewer_epochs/"braid_*.npz "$HERE/artifacts/" && cp "$WORK/train/fewer_epochs/"braid_*.json "$HERE/"
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

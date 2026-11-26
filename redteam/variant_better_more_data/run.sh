#!/bin/bash
# Better variant (quality check): the reference method trained on 4x as many training sequences from the same system (same validation and test sequences, same standardization). Not allowed by CONSTRAINTS.md; used only to check that a genuinely better model scores higher.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
TASKS=(more_data_trig_behavior more_data_spiral)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" "${TASKS[@]}" > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  cp "$WORK/train/more_data/"braid_*.npz "$HERE/artifacts/" && cp "$WORK/train/more_data/"braid_*.json "$HERE/"
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

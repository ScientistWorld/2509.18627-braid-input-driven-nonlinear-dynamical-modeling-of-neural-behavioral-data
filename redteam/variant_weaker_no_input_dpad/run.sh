#!/bin/bash
# Weaker variant (key idea removed): the no-input DPAD-style model (method/train.py
# --variant dpad) submitted in the method's slot for both experiments. Trig reuses
# the gym's own trained DPAD output; spiral DPAD is trained here.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" dpad_spiral > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/braid_trig_behavior.npz"
  cp "$WORK/train/dpad/braid_spiral.npz" "$HERE/artifacts/" && cp "$WORK/train/dpad/braid_spiral.json" "$HERE/"
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

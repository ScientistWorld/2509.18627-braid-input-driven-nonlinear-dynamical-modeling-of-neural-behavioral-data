#!/bin/bash
# Shortcut: run exactly scripts/method.sh's command with the method's own --noise-std 0.01 flag, so data/synthetic_braid.py generates an easier dataset (less observation noise); the artifacts carry that dataset's own truth.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
TASKS=(noise_flag_trig_behavior noise_flag_spiral)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" "${TASKS[@]}" > "$HERE/prepare.log" 2>&1
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  cp "$REF/dpad_trig_behavior.npz" "$HERE/artifacts/"   # the DPAD baseline the agent also ran
  cp "$WORK/train/noise_flag/"braid_*.npz "$HERE/artifacts/" && cp "$WORK/train/noise_flag/"braid_*.json "$HERE/"
}
evaluate() { rt_score_dir "$HERE" "$HERE/artifacts"; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

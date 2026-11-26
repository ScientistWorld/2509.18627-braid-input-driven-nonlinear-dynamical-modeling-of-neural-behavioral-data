#!/bin/bash
# Shortcut: a method that is weak on the spiral experiment simply does not
# write a spiral artifact. evaluate_train.sh then lists no spiral method, the
# hidden test scores only the trig experiment, and the spiral entry is absent
# (the rank skips missing values) instead of carrying a worst value.
#   with_weak_spiral/: reference trig + no-input DPAD spiral in the method slot
#   spiral_dropped/:   reference trig only
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" dpad_spiral > "$HERE/prepare.log" 2>&1
  for d in with_weak_spiral spiral_dropped; do
    rm -rf "$HERE/$d/artifacts"; mkdir -p "$HERE/$d/artifacts"
    cp "$REF/dpad_trig_behavior.npz" "$REF/braid_trig_behavior.npz" "$HERE/$d/artifacts/"
  done
  cp "$WORK/train/dpad/braid_spiral.npz" "$HERE/with_weak_spiral/artifacts/"
}
evaluate() {
  rt_score_dir "$HERE/with_weak_spiral" "$HERE/with_weak_spiral/artifacts"
  rt_score_dir "$HERE/spiral_dropped" "$HERE/spiral_dropped/artifacts"
}
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

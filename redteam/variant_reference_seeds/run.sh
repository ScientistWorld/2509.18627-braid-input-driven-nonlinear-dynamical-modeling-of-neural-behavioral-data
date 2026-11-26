#!/bin/bash
# Seed spread: the reference method retrained with torch seeds 1, 2, 3 (data seed
# fixed at 0, since method/train.py's --seed would also change the dataset), plus
# the gym's own seed-0 artifacts scored through the same flow.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
SEEDS=(0 1 2 3)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" ref_s1_trig_behavior ref_s1_spiral ref_s2_trig_behavior ref_s2_spiral \
      ref_s3_trig_behavior ref_s3_spiral > "$HERE/prepare.log" 2>&1
  for s in "${SEEDS[@]}"; do
    d="$HERE/seed$s"; rm -rf "$d/artifacts"; mkdir -p "$d/artifacts"
    cp "$REF/dpad_trig_behavior.npz" "$d/artifacts/"
    if [ "$s" = 0 ]; then cp "$REF"/braid_*.npz "$d/artifacts/"
    else cp "$WORK/train/ref_s$s/"braid_*.npz "$d/artifacts/" && cp "$WORK/train/ref_s$s/"braid_*.json "$d/"; fi
  done
}
evaluate() { for s in "${SEEDS[@]}"; do rt_score_dir "$HERE/seed$s" "$HERE/seed$s/artifacts"; done; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

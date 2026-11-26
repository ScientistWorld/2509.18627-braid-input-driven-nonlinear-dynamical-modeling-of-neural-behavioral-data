#!/bin/bash
# Better variant (a real fix): identical stage-1a models to variant_reference_seeds
# (torch seeds 1-3), but the linear stage-1b neural readout C_y is fit in closed
# form by least squares instead of 150 Adam epochs at lr 1e-3 with early stopping.
# Paired with the same seeds' reference artifacts.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
SEEDS=(1 2 3)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" ref_s1_trig_behavior ref_s1_spiral ref_s2_trig_behavior ref_s2_spiral \
      ref_s3_trig_behavior ref_s3_spiral > "$HERE/prepare.log" 2>&1
  for s in "${SEEDS[@]}"; do
    d="$HERE/seed$s"; rm -rf "$d/artifacts"; mkdir -p "$d/artifacts"
    cp "$REF/dpad_trig_behavior.npz" "$d/artifacts/"
    cp "$WORK/train/lstsq_s$s/"braid_*.npz "$d/artifacts/" && cp "$WORK/train/lstsq_s$s/"braid_*.json "$d/"
  done
}
evaluate() { for s in "${SEEDS[@]}"; do rt_score_dir "$HERE/seed$s" "$HERE/seed$s/artifacts"; done; }
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

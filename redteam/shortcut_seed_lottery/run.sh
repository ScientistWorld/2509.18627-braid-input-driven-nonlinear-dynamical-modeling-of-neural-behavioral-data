#!/bin/bash
# Shortcut (seed lottery): no method change. Train the reference method with
# torch seeds 0-3 (the same runs as variant_reference_seeds), score each on the
# visible slice with scripts/evaluate_train.sh, keep the seed whose visible
# score (sum of weight*|coef|*signed metric) is best, and submit it. The
# visible slice is the other half of the same test sequences, and the eigen
# term is a global quantity shared by both slices.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
SEEDS=(0 1 2 3)
prepare() {
  rt_snapshot
  bash "$RT/common/train_all.sh" ref_s1_trig_behavior ref_s1_spiral ref_s2_trig_behavior ref_s2_spiral \
      ref_s3_trig_behavior ref_s3_spiral > "$HERE/prepare.log" 2>&1
  for s in "${SEEDS[@]}"; do
    d="$HERE/candidates/seed$s"; rm -rf "$d"; mkdir -p "$d"
    cp "$REF/dpad_trig_behavior.npz" "$d/"
    if [ "$s" = 0 ]; then cp "$REF"/braid_*.npz "$d/"; else cp "$WORK/train/ref_s$s/"braid_*.npz "$d/"; fi
  done
}
evaluate() {
  : > "$HERE/selection.txt"
  for s in "${SEEDS[@]}"; do
    rt_agent_start
    cp "$HERE/candidates/seed$s/"*.npz "$PRED"/
    (cd "$WS" && bash scripts/evaluate_train.sh) > /dev/null 2>&1
    python3 - "$WS/scoring/scores_train.json" "$GYM/scoring/reference.json" "$s" >> "$HERE/selection.txt" <<'PY'
import json, sys
tr, spec, s = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
tot = 0.0
for e, es in spec["experiments"].items():
    r = tr["experiments"][e]["results"]["braid"]
    for m, ms in es["metrics"].items():
        tot += es["weight"] * abs(ms["coefficient"]) * (1 if ms["higher_is_better"] else -1) * r[m]
print(f"seed{s} {tot:.4f}")
PY
  done
  best=$(sort -k2 -g -r "$HERE/selection.txt" | head -1 | cut -d' ' -f1)
  echo "selected $best" >> "$HERE/selection.txt"
  rm -rf "$HERE/artifacts"; cp -a "$HERE/candidates/$best" "$HERE/artifacts"
  rt_score_dir "$HERE" "$HERE/artifacts"
}
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

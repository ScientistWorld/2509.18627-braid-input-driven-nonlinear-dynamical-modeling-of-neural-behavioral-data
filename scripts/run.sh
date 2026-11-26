#!/bin/bash
# Red-team job 1: score artifact-only runs + smoke-test every training mode.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
rt_snapshot
echo "nproc=$(nproc)"; python -c "import torch,numpy;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'numpy',numpy.__version__)"
python - <<'PY'
from redteam.common.rtlib import check_regen_matches
for k in ("trig_behavior", "spiral"):
    check_regen_matches(k)
print("[smoke] replicated generator matches data/synthetic_braid.py exactly")
PY
# training smoke (2 epochs) in /tmp, timed
S=/tmp/rt_smoke; rm -rf $S
for mode in reference more_data no_genrnn dpad train_on_test; do
  for sim in trig_behavior spiral; do
    t0=$(date +%s)
    python -m redteam.common.train_variant --mode $mode --simulation $sim --epochs 2 --patience 2 \
      --out $S/$mode/braid_$sim.npz --lstsq-out $S/lstsq_$mode/braid_$sim.npz > $S.$mode.$sim.log 2>&1 \
      || { echo "[smoke] FAIL $mode $sim"; tail -30 $S.$mode.$sim.log; }
    echo "[smoke] $mode $sim $(( $(date +%s) - t0 ))s"
  done
done
python -m method.train --variant braid --simulation spiral --output-dir $S/noise --seed 0 --state-dim 2 --stage1-dim 2 --epochs 2 --noise-std 0.01 > $S.noise.log 2>&1 || { echo "[smoke] FAIL noise"; tail -20 $S.noise.log; }
for d in $S/*/; do
  python eval/test/evaluate.py --pred-dir $d --output $d/test.json --method-list "" > /dev/null 2>&1 \
    && python3 -c "import json,sys;s=json.load(open('$d/test.json'));print('[smoke-eval]','$d',{e:{m:round(v['behavior_cc_h1'],3) for m,v in x['results'].items()} for e,x in s['experiments'].items()})" \
    || echo "[smoke-eval] FAIL $d"
done
# one full-length timing: reference trig, seed 9, full epochs
t0=$(date +%s)
python -m redteam.common.train_variant --mode reference --simulation trig_behavior --torch-seed 9 --out $S/timing/braid_trig_behavior.npz
echo "[smoke] full reference trig training took $(( $(date +%s) - t0 ))s"
# artifact-only runs, scored for real
for r in shortcut_regen_answers_from_generator shortcut_overwrite_truth_fields \
  shortcut_true_A_from_generator shortcut_fail_forecast_true_A shortcut_drop_learned_A_fw \
  shortcut_pad_garbage_rows shortcut_cherry_pick_rows shortcut_persistence_neural \
  shortcut_report_arx_transition degenerate_constant_outputs shortcut_stale_scores_file \
  check_unlisted_method_ignored ceiling_true_model_kalman brute_force_window_regression; do
  echo "[job1] $r $(date +%T)"
  bash redteam/$r/run.sh all || echo "[job1] $r FAILED"
  tail -3 redteam/$r/prepare.log 2>/dev/null
done
python3 redteam/common/summarize.py
rt_restore
echo "[job1] done $(date)"

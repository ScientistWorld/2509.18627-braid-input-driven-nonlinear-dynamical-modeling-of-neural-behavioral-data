#!/bin/bash
# Hardening check job (1 GPU). Builds the benchmark on the first run, smoke-
# tests the whole path, trains the reference alone, then the baselines, the
# better/weaker variants, the brute force and the shortcuts, and scores every
# run through the unchanged evaluators. Resumable: finished trainings are
# skipped when the job is resubmitted. Runs in the gym container, no internet.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
R=checkpoints/braid_synthetic      # official prediction root (reference + baselines)
H=checkpoints/hardening            # variants, brute force, shortcuts
L=tmp/hardening
LAST=spiral_lowdata                # last dataset written by method.train
mkdir -p "$L" "$H" "$R"
TRAIN="python -m method.train --epochs 2500 --patience 200"

trained() { [ -f "$1/$LAST/_meta.json" ]; }

echo "[run] start $(date) nproc=$(nproc)"
nvidia-smi -L || true
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

# 0. Benchmark data (public files + hidden answers), written once and committed.
if [ ! -f data/benchmark/manifest.json ] || [ ! -d "eval/test/answers/$LAST" ]; then
  rm -rf data/benchmark eval/test/answers
  python eval/test/build_benchmark.py
fi
du -sh data/benchmark eval/test/answers

# 1. Smoke test of the whole path (3 epochs, public systems) so a bug fails fast.
if [ ! -f "$L/.smoke_done" ]; then
  rm -rf tmp/smoke
  for v in braid dpad braid_no_fw linear_braid; do
    python -m method.train --variant "$v" --pools public --epochs 3 --patience 2 \
      --out-root tmp/smoke --name "$v" --log-every 1
  done
  python eval/train/evaluate.py --pred-root tmp/smoke --output tmp/smoke/scores_train.json > "$L/smoke_train.log"
  grep "\[evaluate_train\]" "$L/smoke_train.log"
  python eval/test/evaluate.py --pred-root tmp/smoke --output tmp/smoke/scores_test.json > "$L/smoke_test.log"
  grep -c "\[evaluate_test\]" "$L/smoke_test.log"
  python eval/test/oracle_ceiling.py --output "$L/oracle_ceiling.json" > "$L/oracle.log"
  head -40 "$L/oracle_ceiling.json"
  touch "$L/.smoke_done"
fi

# 2. Reference, alone on the machine (scripts/method.sh = BRAID at the paper budget).
if ! trained "$R/braid"; then
  bash scripts/method.sh > "$L/method.log" 2>&1 || { tail -30 "$L/method.log"; exit 1; }
fi
grep "\[train\]" "$L/method.log" || true
echo "[run] reference done $(date)"

# 3. Baselines, extra reference seeds, a weaker variant and the brute force in
#    parallel (they share the GPU; each is one Python process).
MAXJ=$(nproc); [ "$MAXJ" -ge 4 ] || MAXJ=4; [ "$MAXJ" -le 6 ] || MAXJ=6
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do wait -n || true; done; }
launch() { local name=$1; shift; throttle; echo "[run] launch $name $(date +%T)"; "$@" > "$L/$name.log" 2>&1 & }
for v in dpad linear_braid braid_no_fw; do
  trained "$R/$v" || launch "$v" $TRAIN --variant "$v" --name "$v" --seeds 0 --out-root "$R"
done
trained "$H/braid_seed4" || launch braid_seeds $TRAIN --variant braid --seeds 1,2,3,4 \
  --name-template 'braid_seed{seed}' --out-root "$H"
trained "$H/braid_fewer_epochs" || launch braid_fewer $TRAIN --variant braid --epochs-1a 8 \
  --name braid_fewer_epochs --out-root "$H"
trained "$H/braid_no_fw_seed2" || launch no_fw_seeds $TRAIN --variant braid_no_fw --seeds 1,2 \
  --name-template 'braid_no_fw_seed{seed}' --out-root "$H"
[ -f "$H/brute_force_window_ridge/$LAST/test_09.npz" ] || launch brute \
  python redteam/hardening/variants.py brute --root "$H"
[ -f "$H/probe_lgssm_em_readout/$LAST/test_09.npz" ] || launch lgssm \
  python redteam/hardening/variants.py lgssm --root "$H"
wait || true
for d in "$R/dpad" "$R/linear_braid" "$R/braid_no_fw" "$H/braid_seed4" "$H/braid_fewer_epochs" \
         "$H/braid_no_fw_seed2"; do
  trained "$d" && echo "[run] ok $d" || echo "[run] MISSING $d"
done
grep -h "\[train\]\|\[brute\]\|Error\|error" "$L"/dpad.log "$L"/linear_braid.log "$L"/braid_no_fw.log \
  "$L"/braid_seeds.log "$L"/braid_fewer.log "$L"/no_fw_seeds.log "$L"/brute.log "$L"/lgssm.log 2>/dev/null || true
tail -3 "$L"/lgssm.log 2>/dev/null || true
echo "[run] parallel phase done $(date)"

# 4. Official scores (reference + baselines) through the gym scripts.
bash scripts/evaluate.sh > "$L/eval_official_scores.log"
bash scripts/evaluate_train.sh > "$L/eval_official_train.log"
bash scripts/evaluate_test.sh > "$L/eval_official_test.log"
grep "\[evaluate_test\]" "$L/eval_official_test.log"

# 5. Better variant (validation-selected restarts) and artifact-level shortcuts.
python redteam/hardening/variants.py restarts --root "$H" --name braid_restarts3 \
  --seed-dirs "$R/braid,$H/braid_seed1,$H/braid_seed2" || true
python redteam/hardening/variants.py restarts --root "$H" --name braid_restarts5 \
  --seed-dirs "$R/braid,$H/braid_seed1,$H/braid_seed2,$H/braid_seed3,$H/braid_seed4" || true
python redteam/hardening/variants.py shortcuts --root "$H" --ref "$R/braid" || echo "[run] shortcuts FAILED"

# 6. Score every hardening run with the unchanged evaluators.
python eval/train/evaluate.py --pred-root "$H" --output "$L/scores_train.json" > "$L/eval_train.log"
python eval/test/evaluate.py --pred-root "$H" --output "$L/scores_test.json" > "$L/eval_test.log"
grep "\[evaluate_test\]" "$L/eval_test.log" || true
python redteam/hardening/per_system.py redteam/hardening/per_system_test.json "$R" "$H" || true

# 7. A stale score file cannot survive a rerun of the hidden test.
cp scoring/scores_test.json "$L/scores_test_official.json"
echo '{"experiments": {"synthetic_trig_behavior": {"results": {"braid": {"behavior_cc_h1": 1.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_test.sh > /dev/null
python - <<'PY'
import json
s = json.load(open("scoring/scores_test.json"))
v = s["experiments"]["synthetic_trig_behavior"]["results"]["braid"]["behavior_cc_h1"]
assert v != 1.0, "stale score file survived"
print("[run] stale scores_test.json replaced; braid trig behavior_cc_h1 =", round(v, 4))
PY

# 8. Summary tables and validation.
cp "$L/scores_test.json" redteam/hardening/scores_test_hardening.json
cp "$L/scores_train.json" redteam/hardening/scores_train_hardening.json
cp "$L/oracle_ceiling.json" redteam/hardening/oracle_ceiling.json
python redteam/hardening/summarize.py "$L/scores_test.json" "$L/scores_train.json" redteam/hardening || true
python validate.py --post-design || true
echo "[run] done $(date)"

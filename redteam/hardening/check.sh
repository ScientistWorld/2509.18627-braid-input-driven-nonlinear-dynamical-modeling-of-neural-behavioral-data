#!/bin/bash
# Hardening check job (1 GPU), resumable. Run as: bash redteam/hardening/check.sh
# (it ran as scripts/run.sh in the check jobs). The reference is BRAID with the
# paper code's retry initialization (5 attempts per system). Trains it alone,
# then the baselines (same procedure), two disjoint replicate groups of the
# reference (seed noise), a 15-attempt variant, a longer-horizon-loss variant
# and a joint behavior+neural stage-1 loss variant (better candidates), a weaker variant, and re-scores the brute force,
# the structure-matched probe and the artifact shortcuts through the unchanged
# evaluators. Runs in the gym container, no internet.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
R=checkpoints/braid_synthetic      # official prediction root (reference + baselines)
H=checkpoints/hardening            # variants, brute force, probe, shortcuts
S=checkpoints/hardening_single_init  # earlier single-initialization runs (before)
L=tmp/hardening
LAST=spiral_lowdata                # last dataset written by method.train
mkdir -p "$L" "$H" "$R"
TRAIN="python -m method.train --epochs 2500 --patience 200"
RTR5="--seeds 0,1,2,3,4 --init-attempts 5"

trained() { [ -f "$1/$LAST/_meta.json" ]; }

echo "[run] start $(date) nproc=$(nproc)"
nvidia-smi -L || true
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

# 0. Benchmark data (public files + hidden answers), written once and committed.
if [ ! -f data/benchmark/manifest.json ] || [ ! -d "eval/test/answers/$LAST" ]; then
  rm -rf data/benchmark eval/test/answers
  python eval/test/build_benchmark.py
fi

# 1. Smoke test of the retry path (3 epochs, public systems, 2 groups of 2 attempts).
if [ ! -f "$L/.smoke_rtr_done" ]; then
  rm -rf tmp/smoke_rtr
  python -m method.train --variant braid --pools public --epochs 3 --patience 2 --seeds 0,1,2,3 \
    --init-attempts 2 --out-root tmp/smoke_rtr --name-template 'braid_g{seed}' --log-every 0
  python - <<'PY'
import json
m = json.load(open("tmp/smoke_rtr/braid_g0/trig_behavior/_meta.json"))["systems"]["public_00"]
assert m["seed"] in m["attempt_seeds"] and m["attempt_seeds"] == [0, 1], m
assert m["stage1a_val_mse"] == min(m["attempt_stage1a_val_mse"]), m
m2 = json.load(open("tmp/smoke_rtr/braid_g2/spiral/_meta.json"))["systems"]["public_03"]
assert m2["attempt_seeds"] == [2, 3], m2
print("[run] retry smoke ok", m)
PY
  python eval/train/evaluate.py --pred-root tmp/smoke_rtr --output tmp/smoke_rtr/scores_train.json \
    | grep "\[evaluate_train\]"
  touch "$L/.smoke_rtr_done"
fi

if [ ! -f "$L/.smoke_joint_done" ]; then
  python redteam/hardening/joint.py --variant braid --pools public --epochs 3 --patience 2 \
    --seeds 0,1 --init-attempts 2 --out-root tmp/smoke_joint --name braid_joint --log-every 0
  ls tmp/smoke_joint/braid_joint/spiral_lowdata/_meta.json
  touch "$L/.smoke_joint_done"
fi

# 2. Reference, alone on the machine (scripts/method.sh = BRAID, paper budget, RTR5).
if ! trained "$R/braid"; then
  bash scripts/method.sh > "$L/method.log" 2>&1 || { tail -30 "$L/method.log"; exit 1; }
fi
grep "\[train\]" "$L/method.log" || true
echo "[run] reference done $(date)"

# 3. Everything else in parallel (each is one Python process sharing the GPU).
MAXJ=6
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do wait -n || true; done; }
launch() { local name=$1; shift; throttle; echo "[run] launch $name $(date +%T)"; "$@" > "$L/$name.log" 2>&1 & }
trained "$H/braid_rtr5_seed10" || launch rtr_replicates $TRAIN --variant braid \
  --seeds 5,6,7,8,9,10,11,12,13,14 --init-attempts 5 --name-template 'braid_rtr5_seed{seed}' --out-root "$H"
for v in dpad linear_braid braid_no_fw; do
  trained "$R/$v" || launch "$v" $TRAIN --variant "$v" --name "$v" $RTR5 --out-root "$R"
done
trained "$H/braid_horizons_1_2_4_8_16" || launch braid_h16 $TRAIN --variant braid $RTR5 \
  --horizons 1,2,4,8,16 --name braid_horizons_1_2_4_8_16 --out-root "$H"
trained "$H/braid_fewer_epochs" || launch braid_fewer $TRAIN --variant braid $RTR5 --epochs-1a 8 \
  --name braid_fewer_epochs --out-root "$H"
trained "$H/braid_joint_neural_loss" || launch braid_joint python redteam/hardening/joint.py --epochs 2500 \
  --patience 200 --variant braid $RTR5 --name braid_joint_neural_loss --out-root "$H"
wait || true
for d in "$R/dpad" "$R/linear_braid" "$R/braid_no_fw" "$H/braid_rtr5_seed5" "$H/braid_rtr5_seed10" \
         "$H/braid_horizons_1_2_4_8_16" "$H/braid_fewer_epochs" "$H/braid_joint_neural_loss"; do
  trained "$d" && echo "[run] ok $d" || echo "[run] MISSING $d"
done
grep -h "\[train\]\|Error\|error" "$L"/rtr_replicates.log "$L"/dpad.log "$L"/linear_braid.log \
  "$L"/braid_no_fw.log "$L"/braid_h16.log "$L"/braid_fewer.log "$L"/braid_joint.log 2>/dev/null || true
echo "[run] parallel phase done $(date)"

# 4. Official scores (reference + baselines) through the gym scripts.
bash scripts/evaluate.sh > "$L/eval_official_scores.log"
bash scripts/evaluate_train.sh > "$L/eval_official_train.log"
bash scripts/evaluate_test.sh > "$L/eval_official_test.log"
grep "\[evaluate_test\]" "$L/eval_official_test.log"

# 5. 15-attempt variant (best of the three 5-attempt groups) and artifact shortcuts
#    rebuilt from the new reference.
python redteam/hardening/variants.py restarts --root "$H" --name braid_rtr15 \
  --seed-dirs "$R/braid,$H/braid_rtr5_seed5,$H/braid_rtr5_seed10" || echo "[run] rtr15 FAILED"
python redteam/hardening/variants.py shortcuts --root "$H" --ref "$R/braid" || echo "[run] shortcuts FAILED"

# 6. Score every hardening run (and the earlier single-init runs) with the unchanged evaluators.
python eval/train/evaluate.py --pred-root "$H" --output "$L/scores_train.json" > "$L/eval_train.log"
python eval/test/evaluate.py --pred-root "$H" --output "$L/scores_test.json" > "$L/eval_test.log"
python eval/test/evaluate.py --pred-root "$S" --output "$L/scores_test_single_init.json" > "$L/eval_test_si.log"
grep "\[evaluate_test\]" "$L/eval_test.log" || true
python redteam/hardening/per_system.py redteam/hardening/per_system_test.json "$R" "$H" "$S" || true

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
cp "$L/scores_test_single_init.json" redteam/hardening/single_init/scores_test_rescored.json
python redteam/hardening/summarize.py "$L/scores_test.json" "$L/scores_train.json" redteam/hardening \
  "$L/scores_test_single_init.json" || true
python validate.py --post-design || true
echo "[run] done $(date)"

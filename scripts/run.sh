#!/bin/bash
# Hardening job: build the benchmark (first run only), smoke-test the
# pipeline, reproduce the reference and its baselines alone, then run the
# better/weaker variants, the brute force and the shortcuts through the
# unchanged evaluators, and summarize. Runs in the gym container, no internet.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2
H=checkpoints/hardening
L=tmp/hardening
mkdir -p "$L"

echo "[run] start $(date) nproc=$(nproc)"
nvidia-smi -L || true
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

# 0. Benchmark data (public files + hidden answers), written once and committed.
if [ ! -f data/benchmark/manifest.json ] || [ ! -d eval/test/answers ]; then
  python eval/test/build_benchmark.py
fi

# 1. Smoke test of the whole path (a few epochs) so a bug fails fast.
rm -rf tmp/smoke
for v in braid dpad braid_no_fw; do
  python -m method.train --variant "$v" --pools public --epochs 3 --patience 2 \
    --out-root tmp/smoke --name "$v" --log-every 1
done
python eval/train/evaluate.py --pred-root tmp/smoke --output tmp/smoke/scores_train.json | tail -5
python eval/test/oracle_ceiling.py --output "$L/oracle_ceiling.json"

# 2. Reference and baselines, alone on the machine.
if [ ! -f "$L/.reference_done" ]; then
  bash scripts/reproduce.sh
  touch "$L/.reference_done"
else
  bash scripts/evaluate_train.sh > /dev/null
  bash scripts/evaluate_test.sh > /dev/null
fi
cat scoring/scores_test.json | head -60

# 3. Variants (better / weaker / seed spread) and the brute force, in parallel.
mkdir -p "$H"
pids=()
if [ ! -f "$H/braid_seed2/spiral/_meta.json" ]; then
  python -m method.train --variant braid --seeds 1,2 --name-template 'braid_seed{seed}' \
    --out-root "$H" > "$L/train_seeds.log" 2>&1 & pids+=($!)
fi
if [ ! -f "$H/braid_fewer_epochs/spiral/_meta.json" ]; then
  python -m method.train --variant braid --epochs-1a 8 --name braid_fewer_epochs \
    --out-root "$H" > "$L/train_fewer.log" 2>&1 & pids+=($!)
fi
python redteam/hardening/variants.py brute --root "$H" > "$L/brute.log" 2>&1 & pids+=($!)
# data-size probe of the reference (first 32 / 64 training sequences), seeds 0-2
for n in 32 64; do
  if [ ! -f "checkpoints/hardening_n$n/braid_n${n}_seed2/spiral/_meta.json" ]; then
    python -m method.train --variant braid --seeds 0,1,2 --max-train-seqs $n \
      --name-template "braid_n${n}_seed{seed}" --out-root "checkpoints/hardening_n$n" \
      > "$L/train_n$n.log" 2>&1 & pids+=($!)
  fi
done
for p in "${pids[@]}"; do wait "$p" || echo "[run] background job $p failed"; done
tail -3 "$L"/train_*.log "$L/brute.log" || true

python redteam/hardening/variants.py restarts \
  --seed-dirs checkpoints/braid_synthetic/braid,$H/braid_seed1,$H/braid_seed2 --root "$H"
python redteam/hardening/variants.py shortcuts --root "$H" --ref checkpoints/braid_synthetic/braid

# 4. Score every hardening run with the unchanged evaluators.
python eval/train/evaluate.py --pred-root "$H" --output "$L/scores_train.json" > "$L/eval_train.log"
python eval/test/evaluate.py --pred-root "$H" --output "$L/scores_test.json" > "$L/eval_test.log"
grep "\[evaluate_test\]" "$L/eval_test.log" || true

for n in 32 64; do
  D=checkpoints/hardening_n$n
  python redteam/hardening/variants.py restarts --root "$D" --name "braid_n${n}_restarts" \
    --seed-dirs "$D/braid_n${n}_seed0,$D/braid_n${n}_seed1,$D/braid_n${n}_seed2" || true
  python eval/test/evaluate.py --pred-root "$D" --output "$L/scores_test_n$n.json" > "$L/eval_test_n$n.log" || true
  python eval/train/evaluate.py --pred-root "$D" --output "$L/scores_train_n$n.json" > /dev/null || true
  cp "$L/scores_test_n$n.json" "redteam/hardening/scores_test_datasize_n$n.json" || true
done

# 5. A stale score file cannot survive a rerun of the hidden test.
echo '{"experiments": {"synthetic_trig_behavior": {"results": {"braid": {"behavior_cc_h1": 1.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_test.sh > /dev/null
python - <<'PY'
import json
s = json.load(open("scoring/scores_test.json"))
v = s["experiments"]["synthetic_trig_behavior"]["results"]["braid"]["behavior_cc_h1"]
assert v != 1.0, "stale score file survived"
print("[run] stale scores_test.json replaced; braid trig behavior_cc_h1 =", round(v, 4))
PY

# 6. Summary tables and validation.
cp "$L/scores_test.json" redteam/hardening/scores_test_hardening.json
cp "$L/scores_train.json" redteam/hardening/scores_train_hardening.json
cp "$L/oracle_ceiling.json" redteam/hardening/oracle_ceiling.json
python redteam/hardening/summarize.py "$L/scores_test.json" "$L/scores_train.json" redteam/hardening
python validate.py --post-design || true
echo "[run] done $(date)"

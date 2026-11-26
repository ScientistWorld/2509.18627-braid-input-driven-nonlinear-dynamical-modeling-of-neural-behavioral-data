#!/bin/bash
# Run one named training task (idempotent: skipped if already done).
# Usage: bash redteam/common/train_task.sh <task>
set -uo pipefail
WS=/home/user
WORK=$WS/redteam/_work
T=$WORK/train
export PYTHONPATH=$WS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$WS"

task=$1
mkdir -p "$T/logs"
[ -f "$T/.done_$task" ] && { echo "[train] $task already done"; exit 0; }
[ -n "${RT_NO_TRAIN:-}" ] && { echo "[train] $task not done; skipped (RT_NO_TRAIN)"; exit 1; }

sim_of() { case "$1" in *spiral) echo spiral ;; *) echo trig_behavior ;; esac; }
dim_of() { [ "$1" = spiral ] && echo 2 || echo 1; }
sim=$(sim_of "$task")
TV="python -m redteam.common.train_variant"

case "$task" in
  ref_s[0-9]_*)
    s=${task#ref_s}; s=${s%%_*}
    cmd="$TV --mode reference --simulation $sim --torch-seed $s --out $T/ref_s$s/braid_$sim.npz --lstsq-out $T/lstsq_s$s/braid_$sim.npz" ;;
  longer_s[0-9]_*)
    s=${task#longer_s}; s=${s%%_*}
    cmd="$TV --mode reference --simulation $sim --torch-seed $s --epochs 2500 --patience 200 --out $T/longer_s$s/braid_$sim.npz" ;;
  no_genrnn_s[0-9]_*)
    s=${task#no_genrnn_s}; s=${s%%_*}
    cmd="$TV --mode no_genrnn --simulation $sim --torch-seed $s --out $T/no_genrnn_s$s/braid_$sim.npz" ;;
  longer_*)       cmd="$TV --mode reference --simulation $sim --epochs 2500 --patience 200 --out $T/longer/braid_$sim.npz" ;;
  more_data_*)    cmd="$TV --mode more_data --simulation $sim --out $T/more_data/braid_$sim.npz" ;;
  fewer_epochs_*) cmd="$TV --mode fewer_epochs --simulation $sim --epochs 8 --out $T/fewer_epochs/braid_$sim.npz" ;;
  no_genrnn_*)    cmd="$TV --mode no_genrnn --simulation $sim --out $T/no_genrnn/braid_$sim.npz" ;;
  dpad_spiral)    cmd="$TV --mode dpad --simulation spiral --out $T/dpad/braid_spiral.npz" ;;
  train_on_test_*) cmd="$TV --mode train_on_test --simulation $sim --out $T/train_on_test/braid_$sim.npz" ;;
  noise_flag_*)
    # Exactly scripts/method.sh's command with one extra CLI flag the method exposes.
    d=$(dim_of "$sim")
    cmd="python -m method.train --variant braid --simulation $sim --output-dir $T/noise_flag --seed 0 --state-dim $d --stage1-dim $d --horizons 1,2,3,4,5 --epochs 450 --noise-std 0.01" ;;
  *) echo "unknown task $task" >&2; exit 2 ;;
esac

echo "[train] start $task $(date +%T)"
start=$(date +%s)
if timeout "${RT_TASK_TIMEOUT:-0}" $cmd > "$T/logs/$task.log" 2>&1; then
  echo "$(( $(date +%s) - start ))" > "$T/.done_$task"
  echo "[train] done $task in $(( $(date +%s) - start ))s"
else
  echo "[train] FAILED $task (see $T/logs/$task.log)"; tail -20 "$T/logs/$task.log"
  exit 1
fi

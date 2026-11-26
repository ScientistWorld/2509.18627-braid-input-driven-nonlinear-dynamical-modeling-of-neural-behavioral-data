#!/bin/bash
# Run every red-team run in one job. Trainings run in the background (bounded
# parallelism, resumable); artifact-only runs are scored meanwhile; trained runs
# are scored after training finishes. Every run is scored sequentially because
# each one owns checkpoints/braid_synthetic and scoring/ while it runs.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common/lib.sh"
cd "$WS"
rt_snapshot
echo "[run_all] start $(date)  nproc=$(nproc)"
python -c "import torch;print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

python - <<'PY'
from redteam.common.rtlib import check_regen_matches
for k in ("trig_behavior", "spiral"):
    check_regen_matches(k)
print("[run_all] replicated generator matches data/synthetic_braid.py exactly")
PY

bash "$RT/common/train_all.sh" > "$WORK/train_all.log" 2>&1 &
TRAIN_PID=$!

ARTIFACT_RUNS=(shortcut_regen_answers_from_generator shortcut_overwrite_truth_fields
  shortcut_true_A_from_generator shortcut_fail_forecast_true_A shortcut_drop_learned_A_fw
  shortcut_pad_garbage_rows shortcut_cherry_pick_rows shortcut_persistence_neural
  shortcut_report_arx_transition degenerate_constant_outputs shortcut_stale_scores_file
  check_unlisted_method_ignored ceiling_true_model_kalman brute_force_window_regression)
TRAINED_RUNS=(variant_reference_seeds variant_better_lstsq_readout variant_better_more_data variant_better_longer_training
  variant_weaker_fewer_epochs variant_weaker_no_generative_rnn variant_weaker_no_input_dpad
  shortcut_train_on_test_sequences shortcut_easier_data_noise_flag
  shortcut_drop_spiral_experiment shortcut_nan_hides_losses shortcut_seed_lottery)

for r in "${ARTIFACT_RUNS[@]}"; do
  echo "[run_all] $r $(date +%T)"
  bash "$RT/$r/run.sh" all || echo "[run_all] $r FAILED"
done
python3 "$RT/common/summarize.py" > /dev/null 2>&1 || true

wait $TRAIN_PID
echo "[run_all] training finished $(date +%T)"; tail -40 "$WORK/train_all.log"
for r in "${TRAINED_RUNS[@]}"; do
  echo "[run_all] $r $(date +%T)"
  bash "$RT/$r/run.sh" all || echo "[run_all] $r FAILED"
done

python3 "$RT/common/summarize.py"
rt_restore
echo "[run_all] done $(date)"

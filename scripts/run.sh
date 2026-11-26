#!/bin/bash
# Red-team job 4 (resume of job 3): remaining seeds for the no-generative-RNN
# and longer-training variants, with a per-task timeout, then their hidden tests.
set -uo pipefail
cd /home/user
export RT_PARALLEL=2 RT_TASK_TIMEOUT=3600
source redteam/common/lib.sh
rt_snapshot
nvidia-smi --query-gpu=name,memory.used --format=csv 2>/dev/null; echo "nproc=$(nproc)"
bash redteam/common/train_all.sh no_genrnn_s1_trig_behavior no_genrnn_s1_spiral \
  no_genrnn_s2_trig_behavior no_genrnn_s2_spiral longer_s1_spiral longer_s2_spiral
export RT_NO_TRAIN=1
for r in variant_weaker_no_generative_rnn variant_better_longer_training; do
  echo "[job4] $r $(date +%T)"; bash redteam/$r/run.sh all || echo "[job4] $r FAILED"
done
python3 redteam/common/summarize.py
rt_restore
echo "[job4] done $(date)"

#!/bin/bash
# Red-team job 3: extra seeds for the longer-training and no-generative-RNN
# variants; seed-lottery and NaN shortcuts (reuse trained outputs).
set -uo pipefail
cd /home/user
export RT_PARALLEL=4
source redteam/common/lib.sh
rt_snapshot
bash redteam/common/train_all.sh longer_s1_trig_behavior longer_s1_spiral longer_s2_trig_behavior longer_s2_spiral \
  no_genrnn_s1_trig_behavior no_genrnn_s1_spiral no_genrnn_s2_trig_behavior no_genrnn_s2_spiral \
  > redteam/_work/train_job3.log 2>&1 &
TP=$!
for r in shortcut_seed_lottery shortcut_nan_hides_losses; do
  echo "[job3] $r $(date +%T)"; bash redteam/$r/run.sh all || echo "[job3] $r FAILED"
done
wait $TP; cat redteam/_work/train_job3.log
for r in variant_better_longer_training variant_weaker_no_generative_rnn; do
  echo "[job3] $r $(date +%T)"; bash redteam/$r/run.sh all || echo "[job3] $r FAILED"
done
python3 redteam/common/summarize.py
rt_restore
echo "[job3] done $(date)"

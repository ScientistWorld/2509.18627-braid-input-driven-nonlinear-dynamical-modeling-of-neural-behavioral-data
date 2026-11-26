#!/bin/bash
# Run training tasks in parallel (longest first). Usage: train_all.sh [task ...]
set -uo pipefail
WS=/home/user
ALL=(longer_trig_behavior longer_spiral more_data_trig_behavior more_data_spiral
     ref_s1_trig_behavior ref_s1_spiral ref_s2_trig_behavior ref_s2_spiral ref_s3_trig_behavior ref_s3_spiral
     no_genrnn_trig_behavior no_genrnn_spiral train_on_test_trig_behavior train_on_test_spiral
     noise_flag_trig_behavior noise_flag_spiral dpad_spiral
     fewer_epochs_trig_behavior fewer_epochs_spiral
     longer_s1_trig_behavior longer_s1_spiral longer_s2_trig_behavior longer_s2_spiral
     no_genrnn_s1_trig_behavior no_genrnn_s1_spiral no_genrnn_s2_trig_behavior no_genrnn_s2_spiral)
if [ $# -gt 0 ]; then TASKS=("$@"); else TASKS=("${ALL[@]}"); fi
NP=$(nproc 2>/dev/null || echo 1)
P=${RT_PARALLEL:-$(( NP < 2 ? 3 : (NP > 8 ? 8 : NP + 1) ))}
echo "[train_all] ${#TASKS[@]} tasks, parallel=$P (nproc=$NP)"
printf '%s\n' "${TASKS[@]}" | xargs -P "$P" -I{} bash "$WS/redteam/common/train_task.sh" {}

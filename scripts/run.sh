#!/bin/bash
# Red-team job 2: all trainings (seeds, better/weaker variants, trained shortcuts)
# and every red-team run through the hidden test. Resumable via .done markers.
set -uo pipefail
cd /home/user
export RT_PARALLEL=4
bash redteam/run_all.sh

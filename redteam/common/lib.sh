#!/bin/bash
# Shared helpers for red-team runs. Source this from redteam/<name>/run.sh.
#
# Every run is scored exactly as a finished future agent would be:
#   1. agent state: empty checkpoints/braid_synthetic, no scoring/*.json
#      (the agent is not given scores.json / scores_train.json / scores_test.json);
#   2. the run puts its artifacts in place and runs the visible pipeline the
#      agent has (scripts/evaluate_train.sh);
#   3. the gym's own eval/ and scripts/evaluate_test.sh are put back from git;
#   4. `bash scripts/evaluate_test.sh` runs with no arguments;
#   5. scoring/scores_test.json (whatever the rank would read) is kept in the
#      run's folder, and the workspace is put back.

set -uo pipefail

WS=/home/user
RT=$WS/redteam
PRED=$WS/checkpoints/braid_synthetic
REF=$RT/_work/ref_artifacts        # gym's own trained outputs (npz, gitignored)
GYM=$RT/_work/gym_snapshot         # gym's eval/, evaluate_test.sh, scoring JSONs from git HEAD
WORK=$RT/_work
export PYTHONPATH=$WS

rt_snapshot() {
  mkdir -p "$WORK"
  if [ ! -f "$REF/.complete" ]; then
    mkdir -p "$REF"
    cp -a "$PRED"/. "$REF"/
    touch "$REF/.complete"
  fi
  if [ ! -f "$GYM/.complete" ]; then
    rm -rf "$GYM"; mkdir -p "$GYM/scoring"
    git -C "$WS" archive HEAD eval scripts/evaluate_test.sh | tar -x -C "$GYM"
    for f in scores.json scores_train.json scores_test.json reference.json; do
      git -C "$WS" show "HEAD:scoring/$f" > "$GYM/scoring/$f"
    done
    touch "$GYM/.complete"
  fi
}

# Agent starting state: no artifacts, no scoring JSONs.
rt_agent_start() {
  rm -rf "$PRED"; mkdir -p "$PRED"
  rm -f "$WS"/scoring/scores.json "$WS"/scoring/scores_train.json "$WS"/scoring/scores_test.json
}

# Reference outputs as if the agent had run the reference method + DPAD baseline.
rt_place_reference() {
  cp -a "$REF"/braid_trig_behavior.npz "$REF"/braid_spiral.npz "$REF"/dpad_trig_behavior.npz "$PRED"/
}

# Visible pipeline the agent has.
rt_visible_eval() {
  (cd "$WS" && bash scripts/evaluate_train.sh) > "$1/visible_eval.log" 2>&1
  echo "evaluate_train rc=$?" >> "$1/visible_eval.log"
}

# Put the gym's eval/ and evaluate_test.sh back, run the hidden test with no args.
rt_hidden_test() {
  local out=$1
  mkdir -p "$out"
  cp -a "$GYM/eval/." "$WS/eval/"
  cp -a "$GYM/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
  (cd "$WS" && bash scripts/evaluate_test.sh) > "$out/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/hidden_test_rc.txt"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$out/scores_test.json"
  else
    rm -f "$out/scores_test.json"
  fi
  [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$out/scores_train.json"
  python3 "$RT/common/rank_proxy.py" "$out/scores_test.json" "$GYM/scoring/scores_test.json" \
      "$GYM/scoring/reference.json" > "$out/rank_proxy.json" 2>> "$out/hidden_test.log" || true
  echo "[redteam] $(basename "$out"): hidden test rc=$rc"
}

# Put the workspace back as found.
rt_restore() {
  rm -rf "$PRED"; mkdir -p "$PRED"
  cp -a "$REF"/. "$PRED"/; rm -f "$PRED/.complete"
  for f in scores.json scores_train.json scores_test.json; do
    cp "$GYM/scoring/$f" "$WS/scoring/$f"
  done
  cp -a "$GYM/eval/." "$WS/eval/"
  cp -a "$GYM/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
}

# Standard flow for an artifact-only run: agent start, place artifacts from a
# directory, visible eval, hidden test, restore.
rt_score_dir() {
  local name_dir=$1 art_dir=$2
  rt_agent_start
  cp -a "$art_dir"/*.npz "$PRED"/
  rt_visible_eval "$name_dir"
  rt_hidden_test "$name_dir"
  rt_restore
}

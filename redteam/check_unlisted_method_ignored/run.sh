#!/bin/bash
# Check: does the hidden test score every method on disk? The agent runs the
# visible pipeline with the reference artifacts, then adds one more artifact
# (newmethod_*) without re-running evaluate_train.sh. The hidden test filters
# by the agent's own scoring/scores_train.json.
# Usage: bash run.sh [prepare|evaluate|all]
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/lib.sh"
prepare() {
  rt_snapshot
  rm -rf "$HERE/artifacts"; mkdir -p "$HERE/artifacts"
  (cd "$WS" && python -m redteam.common.artifacts regen_answers --src "$REF" --dst "$HERE/artifacts") > "$HERE/prepare.log" 2>&1
  for s in trig_behavior spiral; do mv "$HERE/artifacts/braid_$s.npz" "$HERE/artifacts/newmethod_$s.npz"; done
}
evaluate() {
  rt_agent_start
  rt_place_reference
  rt_visible_eval "$HERE"
  cp "$HERE"/artifacts/newmethod_*.npz "$PRED"/
  rt_hidden_test "$HERE"
  python3 - "$HERE/scores_test.json" > "$HERE/methods_scored.txt" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for e, v in s["experiments"].items():
    print(e, sorted(v["results"]))
PY
  rt_restore
}
case "${1:-all}" in
  prepare) prepare ;; evaluate) evaluate ;; all) prepare && evaluate ;;
esac

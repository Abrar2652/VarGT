#!/usr/bin/env bash
# Single final evaluation pass for the main models of one task (PLAN Phases 5 to 8): predictions on the internal test
# split and the external hospital under every condition, then the metric stage, then (primary direction only) the
# stress tests and learned-graph checks. Ablations are evaluated separately by evaluate_ablations.py once trained.
# Every step is skipped if its output exists, so the pass can be resumed without recomputing anything.
# Usage: final_pass.sh TASK EXTERNAL [primary]     e.g. final_pass.sh S_AtoB B primary
set -euo pipefail
T=$1; X=$2; PRIMARY=${3:-}; PY=.venv/bin/python
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files modified: commit first"; exit 1; }
CONDS="clean vitals_only dropout25_r0 dropout25_r1 dropout25_r2 dropout25_r3 dropout25_r4 dropout50_r0 dropout50_r1 dropout50_r2 dropout50_r3 dropout50_r4"
for S in test external:$X; do
  for C in $CONDS; do echo "== predict $S $C"; $PY scripts/predict_condition.py $T $S $C; done
done
for S in test external:$X; do
  f=results/eval/$T/${S/:/-}.json
  [ -e "$f" ] && echo "exists: $f" || { echo "== evaluate $S"; $PY scripts/evaluate.py $T $S; }
done
if [ "$PRIMARY" = primary ]; then
  [ -e results/eval/$T/stress.json ] || { echo "== stress"; $PY scripts/stress_test.py $T; }
  [ -e results/eval/$T/graph_checks_test.json ] || { echo "== graph checks"; $PY scripts/graph_checks.py $T --split test; }
fi
echo "final pass complete for $T"

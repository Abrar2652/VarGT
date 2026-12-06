#!/usr/bin/env bash
# Training for a second direction, end to end, once its tuning studies exist: wait for every tuning job, export the
# hyperparameters and the PLAN 2.3 gates (stop if a gate fails), commit the two tracked outputs, write the job lists,
# then lambda selection and finals without L_resp, then the runs that need lambda. No ablations or stress tests in this
# direction (docs/decisions.md item 24). Stops before any test-set step. Usage: chain_mirror.sh TASK GPUS
set -euo pipefail
T=$1; G=$2; PY=.venv/bin/python
MODELS="lr rf xgb mlp lstm grud tcn transformer stgcn mtgnn raindrop hrtgnn"
for m in $MODELS; do
  until [ -e runs/tune_${T}_$m/0/DONE ] || [ -e runs/tune_${T}_$m/0/FAILED ]; do sleep 120; done
  [ -e runs/tune_${T}_$m/0/DONE ] || { echo "tuning of $m failed"; exit 1; }
done
CUDA_VISIBLE_DEVICES="" $PY scripts/make_hparams.py $T
$PY - <<PYEOF
import json, sys
g = json.load(open("results/tables/gates_${T}.json"))
bad = g["any_below_chance"] or g["any_suspected_leakage"]
print("gates:", "FAILED" if bad else "passed", {k: v for k, v in g.items() if k != "models"})
sys.exit(1 if bad else 0)
PYEOF
git add results/tables/hparams.csv results/tables/gates_${T}.json
git commit -q -m "Tuning outputs for ${T}: hyperparameter table and sanity gates" -- results/tables/hparams.csv results/tables/gates_${T}.json
$PY scripts/make_jobs_final.py $T
$PY scripts/sweep.py configs/jobs_final_${T}_1.jsonl --max-jobs 8 --gpus $G --headroom 300
$PY scripts/sweep.py configs/jobs_final_${T}_2.jsonl --max-jobs 6 --gpus $G --headroom 300
echo "training complete for $T"

#!/usr/bin/env bash
# Remaining training for one task once lambda of HR-TGNN is selected: HR-TGNN finals with L_resp, then the Phase 4
# ablations. Waits on marker files. Stops before any test-set step. Usage: chain_train_rest.sh TASK GPUS
set -euo pipefail
T=$1; G=$2; PY=.venv/bin/python
wait_for() { until [ -e "$1/DONE" ] || [ -e "$1/FAILED" ]; do sleep 60; done; [ -e "$1/DONE" ]; }
wait_for runs/lambda_${T}_hrtgnn/0
CUDA_VISIBLE_DEVICES=${G%%,*} $PY scripts/select_lambda.py $T hrtgnn | tail -1          # cached runs; applies the fallback rule of decision 21
$PY scripts/sweep.py configs/jobs_final_${T}_2b.jsonl --max-jobs 5 --gpus $G --headroom 300
wait_for runs/tune_${T}_tsgraph/0
$PY - <<PYEOF
import json
from hrtgnn.train import ablations
from hrtgnn.train.data import TASKS
jobs = [dict(exp=f"ablation_${T}_{n}", seed=k, cmd=[".venv/bin/python", "scripts/train_ablation.py", "${T}", n, str(k)], mib=2500 if n == "nodes_as_timestamps" else 5200)
        for n in ablations.runs_needed("${T}", TASKS["${T}"][0]) for k in ablations.ABLATION_SEEDS]
open("runs/jobs_ablation_${T}.jsonl", "w").write("".join(json.dumps(j) + "\n" for j in jobs))
print(len(jobs), "ablation jobs")
PYEOF
$PY scripts/sweep.py runs/jobs_ablation_${T}.jsonl --max-jobs 6 --gpus $G --headroom 300
echo "training complete for $T"

#!/usr/bin/env python
"""Choose lambda of L_resp for one tuned model by the pre-specified tolerance rule (docs/analysis_plan.md section 8):
the largest lambda whose validation AUPRC is at most 0.005 below, and whose validation ECE is at most 0.01 above, the
lambda = 0 run; if no value qualifies, the grid value with the highest validation AUPRC (flagged). Training seed 0, same protocol as tuning. Resumable. Usage: select_lambda.py TASK BASE_MODEL"""
import json
import sys

import numpy as np

from hrtgnn.eval import metrics
from hrtgnn.paths import REPO
from hrtgnn.train import loop, tuning, variants

task, base = sys.argv[1], sys.argv[2]
P = tuning.PROTOCOL
hp0 = variants.best_params(task, base)
rows = []
for lam in (0.0,) + variants.LAMBDA_GRID:
    d = REPO / "runs" / "lambda" / task / base / f"lam{lam:g}"
    r = loop.train(task, base, {**hp0, "lresp": lam}, P["train_seed"], d, max_epochs=P["max_epochs"], patience=P["patience"],
                   wall_cap_s=60 * P["wall_cap_minutes"], verbose=False)
    y = loop.load_dev(task, "cuda")["val"].y[:-1].cpu().numpy()
    p = metrics.sigmoid(np.load(d / "val_logit.npy"))
    keep = y >= 0
    rows.append(dict(lam=lam, val_auprc=r["val_auprc"], val_auroc=r["val_auroc"], val_ece=metrics.ece(y[keep], p[keep]), epochs=r["epochs"]))
    print(rows[-1], flush=True)
ref = rows[0]
ok = [r for r in rows[1:] if r["val_auprc"] >= ref["val_auprc"] - variants.TOL_AUPRC and r["val_ece"] <= ref["val_ece"] + variants.TOL_ECE]
# No lambda inside the tolerance: the "+ L_resp" rows would otherwise be trained without L_resp. Fallback fixed in
# docs/decisions.md item 21: the grid value with the highest validation AUPRC, reported as outside the tolerance.
chosen = max(r["lam"] for r in ok) if ok else max(rows[1:], key=lambda r: r["val_auprc"])["lam"]
out = dict(task=task, base=base, rule=f"largest lambda with AUPRC drop <= {variants.TOL_AUPRC} and ECE rise <= {variants.TOL_ECE} vs lambda 0",
           runs=rows, chosen_lambda=chosen, none_within_tolerance=not ok)
variants.lambda_file(task, base).write_text(json.dumps(out, indent=1))
print("chosen lambda", chosen, flush=True)

#!/usr/bin/env python
"""Final evaluation, prediction stage: apply every frozen model to one evaluation split under one condition.
This is the only script that loads test or external data. It refuses to run unless the analysis plan is committed and
unmodified, and it logs every access. Usage: predict_condition.py TASK SPLIT CONDITION
SPLIT: test | external:<name>.  CONDITION: clean | vitals_only | dropout25_r<k> | dropout50_r<k>
Seeds: clean and vitals_only use all final seeds; dropout repetition k is scored with model seed k."""
import datetime
import json
import subprocess
import sys

import joblib
import numpy as np
import torch

from hrtgnn.data import preprocess as pp
from hrtgnn.models import build
from hrtgnn.paths import REPO, processed
from hrtgnn.train import loop, tabular, variants
from hrtgnn.train.data import TASKS, apply_condition, build_seq, load_split, load_stats

task, split, cond = sys.argv[1], sys.argv[2], sys.argv[3]
assert split == "test" or split.startswith("external:")
if subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "docs/analysis_plan.md"], capture_output=True, text=True).stdout.strip():
    sys.exit("docs/analysis_plan.md has uncommitted changes: commit the plan before any test-set evaluation")
commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
tag = f"{split.replace(':', '-')}__{cond}"
seeds = variants.FINAL_SEEDS if "_r" not in cond else (int(cond.split("_r")[1]),)
with open(REPO / "results" / "test_access_log.jsonl", "a") as fh:
    fh.write(json.dumps(dict(task=task, split=split, condition=cond, git_commit=commit,
                             time=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))) + "\n")
st = load_stats(task)
stays = apply_condition(load_split(task, split), cond, TASKS[task][0])
dev = "cuda" if torch.cuda.is_available() else "cpu"
seq = build_seq(stays, st).to(dev)
graphs = {k: torch.from_numpy(v) for k, v in np.load(processed(TASKS[task][0]) / f"graphs_{task}.npz").items() if k in ("corr_topk", "pcorr")}
X = None
for variant, v in variants.VARIANTS.items():
    for seed in (seeds if v["kind"] != "score" else (0,)):
        d = REPO / "runs" / "final" / task / variant / f"seed{seed}"
        out = d / f"{tag}_logit.npy"
        if out.exists():
            continue
        if v["kind"] == "score":
            from hrtgnn.models.news2 import news2
            s = np.concatenate([news2(stays.X[stays.rows(i)], stays.var_names) for i in range(len(stays))])
        elif v["kind"] == "tab":
            if X is None:
                X, _ = pp.tabular_matrix(stays, st)
            s = joblib.load(d / "model.joblib").score(X)
        else:
            cfg = json.loads((d / "final_config.json").read_text())
            hp = {k: val for k, val in cfg["hp"].items() if k not in ("lr", "weight_decay", "imbalance", "lresp", "prior_reg")}
            model = build(cfg["model"], seq.x.shape[1], seq.static.shape[1], graphs, **hp).to(dev)
            model.load_state_dict(torch.load(d / "best.pt", map_location=dev, weights_only=True))
            s = loop.predict(model, seq)
        np.save(out, np.asarray(s, np.float32))
        print(variant, seed, tag, "saved", flush=True)

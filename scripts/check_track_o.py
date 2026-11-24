#!/usr/bin/env python
"""PLAN 1.5 leakage and correctness tests on the real Track O data. Writes results/tables/track_o_leakage_tests.json.
Usage: check_track_o.py TASK"""
import json
import sys
import tempfile

import numpy as np
import torch

from hrtgnn.data import preprocess as pp
from hrtgnn.data import splits
from hrtgnn.data.container import Stays
from hrtgnn.paths import REPO, processed
from hrtgnn.train import loop
from hrtgnn.train.data import TASKS, load_split, load_stats

task = sys.argv[1]
ds, dev_file, split_file, _, ext = TASKS[task]
out = {"task": task}

# 1. patient disjointness, including against the external hospital
sp = splits.read(processed(ds) / split_file)
dev_ids = set(Stays.load(processed(ds) / dev_file).patient_id.tolist())
ext_ids = set().union(*[set(Stays.load(processed(ds) / f).patient_id.tolist()) for f in ext.values()])
all_split = sum((v for v in sp.values()), [])
out["patient_disjointness"] = dict(passed=len(set(all_split)) == len(all_split) == len(dev_ids) and not (dev_ids & ext_ids),
                                   n_dev=len(dev_ids), n_in_splits=len(all_split), overlap_with_external=len(dev_ids & ext_ids))

# 2. future-invariance of every model input on real stays
st = load_stats(task)
val = load_split(task, "val")
rng = np.random.default_rng(0)
n_checked, ok = 0, True
for i in rng.choice(len(val), 300, replace=False):
    x = val.X[val.rows(i)].copy()
    t = int(rng.integers(0, len(x) - 1))
    x2 = x.copy()
    x2[t + 1:] = rng.normal(size=x2[t + 1:].shape) * 100
    x2[t + 1:][rng.random(x2[t + 1:].shape) < 0.5] = np.nan
    a, b = pp.sequence_channels(x, st), pp.sequence_channels(x2, st)
    ok &= all(a[k][:t + 1].tobytes() == b[k][:t + 1].tobytes() for k in a)
    ok &= pp.window_features(x, st)[:t + 1].tobytes() == pp.window_features(x2, st)[:t + 1].tobytes()
    n_checked += 1
out["future_invariance_inputs"] = dict(passed=bool(ok), stays_checked=n_checked)

# 3. label audit: inputs by name; nothing derived from the label, the outcome or the end of the record
names = pp.window_feature_names(val.var_names) + [f"static__{s}" for s in val.static_names] + ["time__log_hours"]
banned = ("SepsisLabel", "event", "onset", "length", "Unit1", "Unit2")
out["label_audit"] = dict(passed=not any(b.lower() in n.lower() for n in names for b in banned), model_inputs=val.var_names + val.static_names + ["hours since ICU admission"],
                          note="record length, onset time, the label and the ICU unit codes are not inputs; every input at hour t is computed from rows <= t")

# 4. shuffled-label control: train on permuted training labels, evaluate on true validation labels
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = loop.load_dev(task, dev)
y_true = D["train"].y.clone()
perm = torch.randperm(len(y_true) - 1, generator=torch.Generator().manual_seed(0)).to(y_true.device)
D["train"].y[:-1] = y_true[:-1][perm]
ctrl = {}
for model in ("lstm", "hrtgnn"):
    with tempfile.TemporaryDirectory() as d:
        r = loop.train(task, model, dict(lr=1e-3, weight_decay=1e-4, imbalance="none"), 0, d, max_epochs=8, patience=8, verbose=False, save_val_pred=False)
    last = r["history"][-1]
    ctrl[model] = dict(val_auroc_last_epoch=last["auroc"], val_auroc_selected_epoch=r["val_auroc"])
D["train"].y[:] = y_true
out["shuffled_label_control"] = dict(models=ctrl, passed=all(abs(v["val_auroc_last_epoch"] - 0.5) <= 0.02 for v in ctrl.values()),
                                     criterion="validation AUROC within 0.50 +/- 0.02 at the last epoch (the selected epoch is the maximum over 8 noisy epochs and is shown for information)")

# 5. prevalence per split and dataset
summ = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["directions"][task.split("_")[1]]
out["prevalence"] = {k: dict(hourly=v["hourly_prevalence"], patients=v["septic_patient_rate"]) for k, v in summ.items()}
p = REPO / "results/tables/track_o_leakage_tests.json"
allr = json.loads(p.read_text()) if p.exists() else {}
allr[task] = out
p.write_text(json.dumps(allr, indent=1))
print(json.dumps({k: (v.get("passed") if isinstance(v, dict) and "passed" in v else "see file") for k, v in out.items() if k != "task"}, indent=1))
print(json.dumps(ctrl, indent=1))

#!/usr/bin/env python
"""Final training of one variant with one seed (PLAN 2.2: best configuration, 5 seeds). Saves the model and its
validation scores under runs/final/<task>/<variant>/seed<k>/ and writes validation AUROC/AUPRC to the registry.
Test and external data are not touched here. Usage: train_final.py TASK VARIANT SEED"""
import json
import sys

import joblib
import numpy as np

from hrtgnn import registry
from hrtgnn.eval.basic import auroc_auprc
from hrtgnn.paths import REPO
from hrtgnn.train import loop, tabular, tuning, variants
from hrtgnn.train.data import TASKS, load_stats

task, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
kind, model, hp = variants.config(task, variant)
d = REPO / "runs" / "final" / task / variant / f"seed{seed}"
d.mkdir(parents=True, exist_ok=True)
P = tuning.PROTOCOL
extra = {}
if kind == "seq":
    r = loop.train(task, model, hp, seed, d, max_epochs=P["max_epochs"], patience=P["patience"], wall_cap_s=60 * P["wall_cap_minutes"])
    m = dict(auroc=r["val_auroc"], auprc=r["val_auprc"], prevalence=r["val_prevalence"])
    extra = dict(epochs=r["epochs"], best_epoch=r["best_epoch"], train_seconds=r["train_seconds"], n_params=r["n_params"], capped=r["capped"])
else:
    if kind == "tab":
        if not (d / "model.joblib").exists():
            sc, info = tabular.fit(task, model, hp, seed, wall_cap_s=60 * P["wall_cap_minutes"])
            joblib.dump(sc, d / "model.joblib")
            extra = {k: v for k, v in info.items() if isinstance(v, (int, float, bool))}
        X, y = tabular.features(task, "val")
        score = joblib.load(d / "model.joblib").score(X)
    else:
        score, y = tabular.news2_scores(task, "val")
    np.save(d / "val_logit.npy", score.astype(np.float32))
    m = auroc_auprc(y[y >= 0], score[y >= 0])
    (d / "result.json").write_text(json.dumps(dict(val_auroc=m["auroc"], val_auprc=m["auprc"], **extra), indent=1))
cfg = dict(task=task, variant=variant, model=model, hp=hp, protocol=P)
(d / "final_config.json").write_text(json.dumps(cfg, indent=1))
version = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["dataset_version"]
for metric in ("auroc", "auprc", "prevalence"):
    registry.append(dict(experiment="final_training", task=task, dataset=TASKS[task][0] + ":" + TASKS[task][1], dataset_version=version,
                         split="val", model=variant, seed=seed, metric=f"instance_{metric}", value=m[metric], level="instance", **extra), cfg)
print(variant, seed, {k: round(v, 4) for k, v in m.items() if k != "n"}, flush=True)

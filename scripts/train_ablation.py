#!/usr/bin/env python
"""Train one Phase 4 ablation of the headline model with one seed. Saves under runs/ablation/<task>/<name>/seed<k>/ and
writes validation AUROC/AUPRC to the registry. Test data are not touched here. Usage: train_ablation.py TASK NAME SEED"""
import json
import sys

from hrtgnn import registry
from hrtgnn.paths import REPO
from hrtgnn.train import ablations, loop, tuning
from hrtgnn.train.data import TASKS

task, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
model, hp, drop = ablations.config(task, TASKS[task][0], name)
d = REPO / "runs" / "ablation" / task / name / f"seed{seed}"
P = tuning.PROTOCOL
r = loop.train(task, model, {**hp, "drop_vars": drop}, seed, d, max_epochs=P["max_epochs"], patience=P["patience"],
               wall_cap_s=60 * P["wall_cap_minutes"])
cfg = dict(task=task, ablation=name, model=model, hp=hp, drop_vars=drop, protocol=P)
(d / "final_config.json").write_text(json.dumps(cfg, indent=1))
version = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["dataset_version"]
for metric in ("auroc", "auprc"):
    registry.append(dict(experiment="ablation_training", task=task, dataset=TASKS[task][0] + ":" + TASKS[task][1], dataset_version=version,
                         split="val", model=f"ablation:{name}", seed=seed, metric=f"instance_{metric}", value=r[f"val_{metric}"], level="instance",
                         epochs=r["epochs"], n_params=r["n_params"], capped=r["capped"]), cfg)
print(name, seed, round(r["val_auroc"], 4), round(r["val_auprc"], 4), flush=True)

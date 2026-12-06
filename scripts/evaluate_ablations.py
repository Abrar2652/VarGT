#!/usr/bin/env python
"""Phase 4 ablation table: every ablation of the headline model on the validation split and on the internal test split
(mean and SD over the ablation seeds). Loads the internal test split, so it is gated like predict_condition.py and is
run in the single final evaluation pass; nothing here is used for model selection.
Writes results/eval/<task>/ablations.json and registry records. Usage: evaluate_ablations.py TASK [--no-registry] [--val-only]"""
import argparse
import datetime
import json
import subprocess
import sys

import numpy as np
import torch

from hrtgnn import registry
from hrtgnn.eval import pipeline as pl
from hrtgnn.models import build
from hrtgnn.paths import REPO, processed
from hrtgnn.train import ablations, loop
from hrtgnn.train.data import HORIZON, TASKS, build_seq, load_split, load_stats

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("--no-registry", action="store_true"); ap.add_argument("--val-only", action="store_true")
a = ap.parse_args()
task, ds = a.task, TASKS[a.task][0]
splits = ("val",) if a.val_only else ("val", "test")
if not a.val_only:
    if subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "docs/analysis_plan.md"], capture_output=True, text=True).stdout.strip():
        sys.exit("docs/analysis_plan.md has uncommitted changes: commit the plan before any test-set evaluation")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(REPO / "results" / "test_access_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(task=task, split="test", condition="ablations", git_commit=commit,
                                 time=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))) + "\n")
st = load_stats(task)
dev = "cuda" if torch.cuda.is_available() else "cpu"
graphs = {k: torch.from_numpy(v) for k, v in np.load(processed(ds) / f"graphs_{task}.npz").items() if k in ("corr_topk", "pcorr")}
raw = {s: load_split(task, s) for s in splits}
co = {s: dict(y=x.y, offsets=x.offsets, event_hour=x.event_hour, patient_id=x.patient_id) for s, x in raw.items()}
_seq: dict = {}


def seq_of(split, drop):
    key = (split, tuple(drop))
    if key not in _seq:
        _seq.clear()                       # one variable set at a time on the device
        _seq[key] = build_seq(loop.withhold(raw[split], drop), st).to(dev)
    return _seq[key]


def scores(d, split):
    f = d / ("val_logit.npy" if split == "val" else "test__clean_logit.npy")
    if f.exists():
        return np.load(f).astype(np.float64)
    cfg = json.loads((d / "final_config.json").read_text())
    data = seq_of(split, cfg.get("drop_vars", []))
    hp = {k: v for k, v in cfg["hp"].items() if k not in ("lr", "weight_decay", "imbalance", "lresp", "prior_reg")}
    model = build(cfg["model"], data.x.shape[1], data.static.shape[1], graphs, **hp).to(dev)
    model.load_state_dict(torch.load(d / "best.pt", map_location=dev, weights_only=True))
    s = loop.predict(model, data)
    np.save(f, s.astype(np.float32))
    return s.astype(np.float64)


def msd(v):
    v = np.array(v, float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n_seeds=len(v))


tab = ablations.table(task, ds)
res = dict(task=task, seeds=list(ablations.ABLATION_SEEDS), rows={})
for name, spec in tab.items():
    dirs = [REPO / "runs" / ("final" if "same_as" in spec else "ablation") / task / spec.get("same_as", name) / f"seed{k}" for k in ablations.ABLATION_SEEDS]
    if not all((d / "result.json").exists() for d in dirs):
        print("missing runs:", name, flush=True)
        continue
    row = dict(same_run_as=spec.get("same_as"), change=spec.get("override") or ({"withheld": spec["drop"]} if "drop" in spec else {"model": spec.get("model")} if "model" in spec else {}),
               retuned_reduced_budget="model" in spec, n_params=json.loads((dirs[0] / "result.json").read_text()).get("n_params"))
    for split in splits:
        per = []
        for d in dirs:
            sv, sc = scores(d, "val"), scores(d, split)
            m = pl.discrimination(co[split], sc)
            tau = pl.operating_points(co["val"], sv, HORIZON[task])["sensitivity=0.8"]["tau"]
            al = pl.alarm_evaluation(co[split], sc, tau, HORIZON[task])[0]
            per.append(dict(instance_auroc=m["instance_auroc"], instance_auprc=m["instance_auprc"], stay_auroc=m["stay_auroc"], stay_auprc=m["stay_auprc"],
                            sens80_sensitivity=al["sensitivity"], sens80_false_alarms_per_patient_day=al["false_alarms_per_patient_day"],
                            sens80_mean_lead_misses_zero=al["mean_lead_misses_zero"]))
        row[split] = {k: msd([p[k] for p in per]) for k in per[0]}
    res["rows"][name] = row
    print(name, {s: (round(row[s]["instance_auroc"]["mean"], 4), round(row[s]["instance_auprc"]["mean"], 4)) for s in splits}, flush=True)
out = REPO / "results" / "eval" / task
out.mkdir(parents=True, exist_ok=True)
(out / ("ablations_val.json" if a.val_only else "ablations.json")).write_text(json.dumps(res, indent=1, default=float))
if not a.no_registry and not a.val_only:
    version = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["dataset_version"]
    cfg = dict(task=task, seeds=list(ablations.ABLATION_SEEDS), horizon=HORIZON[task])
    for name, row in res["rows"].items():
        for k, v in row["test"].items():
            registry.append(dict(experiment="ablation_evaluation", task=task, dataset=ds + ":" + TASKS[task][1], dataset_version=version, split="test_internal",
                                 model=f"ablation:{name}", seed=-1, metric=k, value=v["mean"], seed_sd=v["sd"], n_seeds=v["n_seeds"], aggregation="mean over seeds"), cfg)
print("written", flush=True)

#!/usr/bin/env python
"""Learned-graph checks for the headline model (PLAN Phase 9 item 2, docs/decisions.md item 23).

1. Stability: the learned adjacency A of every final seed; Spearman rank correlation of the off-diagonal weights between
   every pair of seeds, Jaccard overlap of the selected (top-k) edge sets, and how often each edge is selected.
2. Edge knockout: for each seed, disable the m highest-weight selected edges (log-prior slot set to -inf, so attention
   cannot use them) and compare the change in hourly AUPRC and in predicted risk with disabling m selected edges drawn at
   random (N_RANDOM = 10 draws). m is 10%, 25% and 50% of the selected edges. If the learned weights carry information the
   model uses, the top-weight knockout changes predictions more than most random knockouts.
Usage: graph_checks.py TASK [--split val|test|external:<k>] [--model hrtgnn] [--no-registry]
For split test or external this script is gated like predict_condition.py."""
import argparse
import datetime
import itertools
import json
import subprocess
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

from hrtgnn import registry
from hrtgnn.eval.basic import auroc_auprc
from hrtgnn.eval import metrics
from hrtgnn.models import build
from hrtgnn.paths import REPO, processed
from hrtgnn.train import loop, variants
from hrtgnn.train.data import TASKS, build_seq, load_split, load_stats

FRACTIONS, N_RANDOM, RNG_SEED = (0.10, 0.25, 0.50), 10, 20261206

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("--split", default="val"); ap.add_argument("--model", default="hrtgnn")
ap.add_argument("--no-registry", action="store_true"); ap.add_argument("--seeds", default="", help="dry runs only, e.g. 0,1")
a = ap.parse_args()
task, split = a.task, a.split
if split != "val":
    if subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "docs/analysis_plan.md"], capture_output=True, text=True).stdout.strip():
        sys.exit("docs/analysis_plan.md has uncommitted changes: commit the plan before any test-set evaluation")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(REPO / "results" / "test_access_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(task=task, split=split, condition="graph_checks", git_commit=commit,
                                 time=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))) + "\n")

st = load_stats(task)
stays = load_split(task, split)
dev = "cuda" if torch.cuda.is_available() else "cpu"
seq = build_seq(stays, st).to(dev)
y = seq.y[:-1].cpu().numpy()
keep = y >= 0
graphs = {k: torch.from_numpy(v) for k, v in np.load(processed(TASKS[task][0]) / f"graphs_{task}.npz").items() if k in ("corr_topk", "pcorr")}
names = list(stays.var_names)
rng = np.random.default_rng(RNG_SEED)


def load_model(seed):
    d = REPO / "runs" / "final" / task / a.model / f"seed{seed}"
    cfg = json.loads((d / "final_config.json").read_text())
    hp = {k: v for k, v in cfg["hp"].items() if k not in ("lr", "weight_decay", "imbalance", "lresp", "prior_reg")}
    m = build(cfg["model"], seq.x.shape[1], seq.static.shape[1], graphs, **hp).to(dev)
    m.load_state_dict(torch.load(d / "best.pt", map_location=dev, weights_only=True))
    return m.eval()


def with_knockout(model, slots):
    """slots: list of (target, slot) pairs, slot >= 1 (slot 0 is the self loop). Returns logits with those edges disabled."""
    g = model.graph
    orig = g.forward

    def fwd():
        nbr, lp, A = orig()
        lp = lp.clone()
        for t, s in slots:
            lp[t, s] = -torch.inf
        return nbr, lp, A
    g.forward = fwd
    try:
        with torch.no_grad():
            return loop.predict(model, seq)
    finally:
        g.forward = orig


out = dict(task=task, split=split, model=a.model, fractions=FRACTIONS, n_random=N_RANDOM, seeds={})
As, sel = [], []
SEEDS = tuple(int(s) for s in a.seeds.split(",")) if a.seeds else variants.FINAL_SEEDS
if a.seeds and split != "val":
    sys.exit("--seeds is for validation dry runs only")
for seed in SEEDS:
    model = load_model(seed)
    if model.graph.mode != "learned":
        sys.exit(f"{a.model} does not use a learned graph")
    with torch.no_grad():
        nbr, lp, A = model.graph()
        A, nbr = A.cpu().numpy(), nbr.cpu().numpy()
    As.append(A)
    edges = [(int(src), int(t)) for t in range(len(names)) for src in nbr[t, 1:]]     # (source, target)
    sel.append(set(edges))
    w = np.array([A[t, nbr[t, s]] for t in range(len(names)) for s in range(1, nbr.shape[1])])
    slots = [(t, s) for t in range(len(names)) for s in range(1, nbr.shape[1])]
    with torch.no_grad():
        base = loop.predict(model, seq)
    b_auprc = auroc_auprc(y[keep], base[keep])["auprc"]
    pb = metrics.sigmoid(base[keep])
    res = dict(base_auprc=b_auprc, n_selected_edges=len(slots), knockout={})
    order = np.argsort(-w, kind="stable")
    for f in FRACTIONS:
        m = max(1, int(round(f * len(slots))))
        def effect(idx):
            z = with_knockout(model, [slots[i] for i in idx])
            return dict(auprc_change=auroc_auprc(y[keep], z[keep])["auprc"] - b_auprc,
                        mean_abs_risk_change=float(np.mean(np.abs(metrics.sigmoid(z[keep]) - pb))))
        top = effect(order[:m])
        rand = [effect(rng.choice(len(slots), m, replace=False)) for _ in range(N_RANDOM)]
        rr = np.array([r["mean_abs_risk_change"] for r in rand]); ra = np.array([r["auprc_change"] for r in rand])
        res["knockout"][f"{f:.2f}"] = dict(
            m=m, top=top,
            random_mean_abs_risk_change=dict(mean=float(rr.mean()), q05=float(np.quantile(rr, .05)), q95=float(np.quantile(rr, .95))),
            random_auprc_change=dict(mean=float(ra.mean()), q05=float(np.quantile(ra, .05)), q95=float(np.quantile(ra, .95))),
            share_random_with_larger_risk_change=float((rr >= top["mean_abs_risk_change"]).mean()),
            share_random_with_larger_auprc_drop=float((ra <= top["auprc_change"]).mean()))
        print(seed, f, json.dumps(res["knockout"][f"{f:.2f}"]["top"]), "random risk change mean", round(float(rr.mean()), 5), flush=True)
    out["seeds"][str(seed)] = res

V = len(names)
off = ~np.eye(V, dtype=bool)
pairs = list(itertools.combinations(range(len(As)), 2))
rho = [float(spearmanr(As[i][off], As[j][off]).statistic) for i, j in pairs]
jac = [len(sel[i] & sel[j]) / len(sel[i] | sel[j]) for i, j in pairs]
k = len(next(iter(sel)))
chance_jaccard = (k / (V * (V - 1))) / (2 - k / (V * (V - 1)))     # expected Jaccard of two random edge sets of size k
freq = {}
for s in sel:
    for e in s:
        freq[e] = freq.get(e, 0) + 1
meanA = np.mean(As, 0)
top_edges = sorted(((meanA[t, s], s, t) for s in range(V) for t in range(V) if s != t), reverse=True)[:20]
out["stability"] = dict(
    spearman_offdiag=dict(mean=float(np.mean(rho)), min=float(np.min(rho)), max=float(np.max(rho))),
    jaccard_selected=dict(mean=float(np.mean(jac)), min=float(np.min(jac)), max=float(np.max(jac)), chance=float(chance_jaccard)),
    edges_selected_in_all_seeds=int(sum(c == len(sel) for c in freq.values())),
    edges_selected_in_at_least_one_seed=len(freq), edges_per_seed=k,
    top_edges_by_mean_weight=[dict(source=names[s], target=names[t], mean_weight=float(w), sd_weight=float(np.std([A[t, s] for A in As])),
                                   selected_in_seeds=freq.get((s, t), 0)) for w, s, t in top_edges])
agg = {}
for f in FRACTIONS:
    key = f"{f:.2f}"
    xs = [out["seeds"][s]["knockout"][key] for s in out["seeds"]]
    agg[key] = dict(top_mean_abs_risk_change=float(np.mean([x["top"]["mean_abs_risk_change"] for x in xs])),
                    random_mean_abs_risk_change=float(np.mean([x["random_mean_abs_risk_change"]["mean"] for x in xs])),
                    top_auprc_change=float(np.mean([x["top"]["auprc_change"] for x in xs])),
                    random_auprc_change=float(np.mean([x["random_auprc_change"]["mean"] for x in xs])),
                    seeds_where_top_exceeds_all_random=int(sum(x["share_random_with_larger_risk_change"] <= 0.05 for x in xs)))
out["knockout_summary"] = agg
print(json.dumps(out["stability"]["spearman_offdiag"]), json.dumps(out["stability"]["jaccard_selected"]), flush=True)
print(json.dumps(agg, indent=1), flush=True)
tag = split.replace(":", "-")
f = REPO / "results" / "eval" / task / f"graph_checks_{tag}.json"
f.parent.mkdir(parents=True, exist_ok=True)
f.write_text(json.dumps(out, indent=1))
print("written", f, flush=True)
if not a.no_registry:
    version = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["dataset_version"]
    rsplit = {"val": "val", "test": "test_internal"}.get(split, "test_external")
    ds = TASKS[task][0] + ":" + (task[2] if split in ("val", "test") else split.split(":")[1])
    cfg = dict(script="graph_checks.py", fractions=FRACTIONS, n_random=N_RANDOM, rng_seed=RNG_SEED, model=a.model)
    flat = {"graph.spearman_offdiag_mean": out["stability"]["spearman_offdiag"]["mean"],
            "graph.jaccard_selected_mean": out["stability"]["jaccard_selected"]["mean"]}
    for key, x in agg.items():
        flat.update({f"graph.knockout[{key}].{k}": v for k, v in x.items()})
    for k, v in flat.items():
        registry.append(dict(experiment="graph_checks", task=task, dataset=ds, dataset_version=version, split=rsplit, model=a.model,
                             seed=-1, metric=k, value=v, aggregation="over final seeds"), cfg)

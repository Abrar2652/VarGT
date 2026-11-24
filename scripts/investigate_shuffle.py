#!/usr/bin/env python
"""Follow-up to the shuffled-label control: is a validation AUROC away from 0.50 after training on permuted labels a
leak, or the AUROC of an arbitrary, nearly constant function of the inputs? Compares, over seeds, (a) untrained models,
(b) models trained on permuted labels, and reports the spread of the predictions. Usage: investigate_shuffle.py TASK"""
import json, sys, tempfile
import numpy as np, torch
from hrtgnn.eval.basic import auroc_auprc
from hrtgnn.models import build
from hrtgnn.paths import REPO
from hrtgnn.seeding import seed_everything
from hrtgnn.train import loop

task = sys.argv[1]
D = loop.load_dev(task, "cuda")
tr, va = D["train"], D["val"]
yv = va.y[:-1].cpu().numpy()
y_true = tr.y.clone()
res = {}
for model in ("lstm", "hrtgnn"):
    rows = []
    for seed in range(5):
        seed_everything(seed, deterministic=False)
        m = build(model, tr.x.shape[1], tr.static.shape[1], D["graphs"]).to("cuda")
        untrained = auroc_auprc(yv, loop.predict(m, va))["auroc"]
        perm = torch.randperm(len(y_true) - 1, generator=torch.Generator().manual_seed(100 + seed)).to(y_true.device)
        tr.y[:-1] = y_true[:-1][perm]
        with tempfile.TemporaryDirectory() as d:
            r = loop.train(task, model, dict(lr=1e-3, weight_decay=1e-4, imbalance="none"), seed, d, max_epochs=8, patience=8, verbose=False, save_val_pred=True)
            logit = np.load(f"{d}/val_logit.npy")
        tr.y[:] = y_true
        p = 1 / (1 + np.exp(-logit))
        rows.append(dict(seed=seed, untrained_auroc=untrained, shuffled_auroc_last=r["history"][-1]["auroc"],
                         shuffled_auroc_by_epoch=[h["auroc"] for h in r["history"]],
                         pred_p01=float(np.quantile(p, 0.01)), pred_p50=float(np.quantile(p, 0.5)), pred_p99=float(np.quantile(p, 0.99))))
        print(model, rows[-1], flush=True)
    a = np.array([r["shuffled_auroc_last"] for r in rows]); u = np.array([r["untrained_auroc"] for r in rows])
    res[model] = dict(runs=rows, shuffled_mean=float(a.mean()), shuffled_min=float(a.min()), shuffled_max=float(a.max()),
                      untrained_mean=float(u.mean()), untrained_min=float(u.min()), untrained_max=float(u.max()))
p = REPO / "results/tables/track_o_shuffle_investigation.json"
allr = json.loads(p.read_text()) if p.exists() else {}
allr[task] = res
p.write_text(json.dumps(allr, indent=1))
print({k: {kk: round(vv, 3) for kk, vv in v.items() if kk != "runs"} for k, v in res.items()})

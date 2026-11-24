#!/usr/bin/env python
"""Timing run (PLAN section 11): one training epoch and one validation pass per model on real data. No results are kept."""
import sys, time, tempfile
import torch
from hrtgnn.train import loop

task = sys.argv[1]
names = sys.argv[2].split(",")
base = dict(lr=1e-3, weight_decay=1e-4, imbalance="none")
for name in names:
    hp = dict(base)
    if len(sys.argv) > 3:
        hp.update(eval(sys.argv[3]))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        r = loop.train(task, name, hp, 0, d, max_epochs=1, verbose=False, save_val_pred=False)
    print(f"{name:12s} epoch+val {time.time() - t0:6.1f}s  peak GPU {torch.cuda.max_memory_allocated() / 2**20:6.0f} MiB  params {r['n_params']:7d}  "
          f"val auroc {r['val_auroc']:.3f} auprc {r['val_auprc']:.4f}", flush=True)

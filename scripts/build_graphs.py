#!/usr/bin/env python
"""Variable graphs from the training split only: correlation (ST-GCN baseline) and partial correlation (HR-TGNN prior).
Both are computed on the causally filled z-scored values. Usage: build_graphs.py TASK"""
import sys

import numpy as np
from sklearn.covariance import LedoitWolf

from hrtgnn.data import preprocess as pp
from hrtgnn.paths import processed
from hrtgnn.train.data import TASKS, load_split, load_stats

task = sys.argv[1]
st = load_stats(task)
train = load_split(task, "train")
Z = np.concatenate([pp.sequence_channels(train.X[train.rows(i)], st)["value"] for i in range(len(train))])
av = st.available
V = len(av)
corr = np.zeros((V, V), np.float32)
corr[np.ix_(av, av)] = np.corrcoef(Z[:, av], rowvar=False)
prec = LedoitWolf().fit(Z[:, av]).precision_
d = np.sqrt(np.diag(prec))
pc = np.zeros((V, V), np.float32)
pc[np.ix_(av, av)] = -prec / d[:, None] / d[None, :]
np.fill_diagonal(corr, 0); np.fill_diagonal(pc, 0)
k = 8
a = np.abs(corr)
top = np.zeros_like(a)
idx = np.argsort(-a, 1)[:, :k]
np.put_along_axis(top, idx, np.take_along_axis(a, idx, 1), 1)
top = np.maximum(top, top.T)
out = processed(TASKS[task][0]) / f"graphs_{task}.npz"
np.savez(out, corr=corr, corr_topk=top, pcorr=np.abs(pc), var_names=np.array(st.var_names))
print(task, "rows", len(Z), "edges in corr_topk", int((top > 0).sum()), "max |pcorr|", float(np.abs(pc).max()))
names = st.var_names
flat = [(np.abs(pc)[i, j], names[i], names[j]) for i in range(V) for j in range(i)]
print("strongest partial correlations:", [(round(float(w), 2), a_, b_) for w, a_, b_ in sorted(flat, reverse=True)[:8]])

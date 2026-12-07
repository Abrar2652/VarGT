from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc_auprc(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """y in {0, 1} (rows with y < 0 must already be removed)."""
    y = np.asarray(y)
    if y.min() == y.max():
        return dict(auroc=float("nan"), auprc=float("nan"), prevalence=float(y.mean()), n=int(len(y)))
    return dict(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)), prevalence=float(y.mean()),
                n=int(len(y)))

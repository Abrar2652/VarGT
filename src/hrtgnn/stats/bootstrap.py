"""Patient-level cluster bootstrap (PLAN Phase 5 items 4 and 5; docs/analysis_plan.md section 8).

A resample draws patients with replacement; all rows of a patient move together. A resample is represented by the
multiplicity of each patient, so instance-level AUROC and AUPRC are computed as weighted statistics without re-sorting.
The same multiplicities are used for every model on a dataset, which makes model comparisons paired.
"""
from __future__ import annotations

import numpy as np
import torch

N_BOOT = 2000
BOOT_SEED = 20261123


def multiplicities(n_patients: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """[n_boot, n_patients] int32 counts; each row sums to n_patients."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, n_patients), np.int32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients)
    return out


def patient_index(patient_ids: np.ndarray) -> tuple[np.ndarray, int]:
    """Map each element to its patient number (order of first appearance)."""
    _, first, inv = np.unique(patient_ids, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    return rank[inv], len(first)


class WeightedRanker:
    """AUROC and average precision of one score vector under many row-weight vectors (ties handled as in scikit-learn)."""

    def __init__(self, y: np.ndarray, score: np.ndarray, row_patient: np.ndarray, device: str = "cpu"):
        order = np.argsort(-score, kind="stable")
        s = score[order]
        self.ends = torch.as_tensor(np.r_[np.flatnonzero(np.diff(s)), len(s) - 1], device=device)
        self.y = torch.as_tensor(y[order].astype(np.float64), device=device)
        self.pat = torch.as_tensor(row_patient[order], device=device, dtype=torch.long)
        self.device = device

    def __call__(self, mult: np.ndarray, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """mult [R, n_patients] -> (auroc [R], auprc [R])"""
        au, ap = [], []
        for i in range(0, len(mult), chunk):
            w = torch.as_tensor(mult[i:i + chunk], device=self.device, dtype=torch.float64)[:, self.pat]     # [r, n_rows]
            tp = torch.cumsum(w * self.y, 1)[:, self.ends]
            fp = torch.cumsum(w * (1 - self.y), 1)[:, self.ends]
            P, N = tp[:, -1:], fp[:, -1:]
            z = torch.zeros_like(P)
            tpr, fpr = torch.cat([z, tp / P], 1), torch.cat([z, fp / N], 1)
            au.append(torch.trapezoid(tpr, fpr, dim=1))
            prec = tp / (tp + fp).clamp_min(1e-300)
            ap.append(((tpr[:, 1:] - tpr[:, :-1]) * prec).sum(1))
        return torch.cat(au).cpu().numpy(), torch.cat(ap).cpu().numpy()


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.nanquantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def paired_p_value(diff_samples: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a difference: 2 * min(share <= 0, share >= 0), floored at 1 / (R + 1)."""
    d = diff_samples[np.isfinite(diff_samples)]
    R = len(d)
    return float(max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / (R + 1)))


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    names = sorted(p, key=p.get)
    m, out, running = len(names), {}, 0.0
    for i, n in enumerate(names):
        running = max(running, min(1.0, (m - i) * p[n]))
        out[n] = running
    return out

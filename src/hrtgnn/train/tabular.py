"""Tabular baselines on the causal window features (PLAN 2.1): logistic regression, random forest, XGBoost, MLP; NEWS2."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ..data import preprocess as pp
from ..eval.basic import auroc_auprc
from ..models.news2 import news2
from ..paths import processed
from ..seeding import seed_everything
from . import losses
from .data import TASKS, load_split, load_stats

N_JOBS = 8
LR_MAX_ITER = 3000
_CACHE: dict = {}


def features(task: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """[n_rows, F] float32 and hourly labels; cached on disk under the processed folder (derived data, gitignored)."""
    key = (task, split)
    if key not in _CACHE:
        f = processed(TASKS[task][0]) / f"tab_{task}_{split.replace(':', '-')}.npy"
        stays = load_split(task, split)
        if not f.exists():
            M, _ = pp.tabular_matrix(stays, load_stats(task))
            np.save(f, M)
        _CACHE[key] = (np.load(f, mmap_mode="r"), stays.y.copy())
    return _CACHE[key]


def scaler(task: str) -> tuple[np.ndarray, np.ndarray]:
    X, _ = features(task, "train")
    mu = np.asarray(X.mean(0, dtype=np.float64), np.float32)
    sd = np.asarray(X.std(0, dtype=np.float64), np.float32)
    return mu, np.where(sd > 0, sd, 1.0).astype(np.float32)


def news2_scores(task: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    stays = load_split(task, split)
    return np.concatenate([news2(stays.X[stays.rows(i)], stays.var_names) for i in range(len(stays))]), stays.y.copy()


class Scorer:
    """Fitted tabular model: .score(X) -> risk scores (logits or decision values), monotone in predicted risk."""

    def __init__(self, kind, obj, mu=None, sd=None):
        self.kind, self.obj, self.mu, self.sd = kind, obj, mu, sd

    def score(self, X) -> np.ndarray:
        X = np.asarray(X)
        if self.kind == "lr":
            return self.obj.decision_function((X - self.mu) / self.sd).astype(np.float32)
        if self.kind == "rf":
            p = np.clip(self.obj.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            return np.log(p / (1 - p)).astype(np.float32)
        if self.kind == "xgb":
            return self.obj.predict(X, output_margin=True).astype(np.float32)
        if self.kind == "mlp":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            net = self.obj.to(dev).eval()
            mu, sd = torch.from_numpy(self.mu).to(dev), torch.from_numpy(self.sd).to(dev)
            with torch.no_grad():
                out = [net((torch.from_numpy(np.ascontiguousarray(X[i:i + 65536])).to(dev) - mu) / sd).squeeze(-1).cpu()
                       for i in range(0, len(X), 65536)]
            self.obj.cpu()
            return torch.cat(out).numpy().astype(np.float32)
        raise ValueError(self.kind)


def fit(task: str, model: str, hp: dict, seed: int, wall_cap_s: float | None = None) -> tuple[Scorer, dict]:
    """Fit on the training split (validation is used only for early stopping of xgb and mlp)."""
    Xtr, ytr = features(task, "train")
    keep = ytr >= 0
    Xtr, ytr = (np.asarray(Xtr)[keep], ytr[keep]) if not keep.all() else (Xtr, ytr)
    ratio = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    t0 = time.time()
    info: dict = {}
    if model == "lr":
        mu, sd = scaler(task)
        cw = None if hp["class_weight"] == "none" else hp["class_weight"]
        clf = LogisticRegression(C=hp["C"], class_weight=cw, max_iter=LR_MAX_ITER, solver="lbfgs", random_state=seed)
        clf.fit((np.asarray(Xtr) - mu) / sd, ytr)
        info["n_iter"] = int(clf.n_iter_[0]); info["converged"] = bool(clf.n_iter_[0] < LR_MAX_ITER)
        sc = Scorer("lr", clf, mu, sd)
    elif model == "rf":
        cw = None if hp["class_weight"] == "none" else hp["class_weight"]
        mf = hp["max_features"] if isinstance(hp["max_features"], str) else float(hp["max_features"])
        clf = RandomForestClassifier(n_estimators=300, max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                     max_features=mf, max_samples=hp["max_samples"], class_weight=cw, n_jobs=N_JOBS, random_state=seed)
        clf.fit(Xtr, ytr)
        sc = Scorer("rf", clf)
    elif model == "xgb":
        import xgboost as xgb
        Xva, yva = features(task, "val")
        clf = xgb.XGBClassifier(n_estimators=3000, learning_rate=hp["learning_rate"], max_depth=hp["max_depth"],
                                min_child_weight=hp["min_child_weight"], subsample=hp["subsample"], colsample_bytree=hp["colsample_bytree"],
                                reg_lambda=hp["reg_lambda"], scale_pos_weight=ratio if hp["imbalance"] == "pos_weight" else 1.0,
                                tree_method="hist", n_jobs=N_JOBS, random_state=seed, eval_metric="aucpr", early_stopping_rounds=50)
        clf.fit(Xtr, ytr, eval_set=[(np.asarray(Xva)[yva >= 0], yva[yva >= 0])], verbose=False)
        info["best_iteration"] = int(clf.best_iteration)
        sc = Scorer("xgb", clf)
    elif model == "mlp":
        net, info = _mlp(task, hp, seed, Xtr, ytr, ratio, wall_cap_s)
        mu, sd = scaler(task)
        sc = Scorer("mlp", net, mu, sd)
    else:
        raise ValueError(model)
    info["fit_seconds"] = time.time() - t0
    return sc, info


def fit_predict(task: str, model: str, hp: dict, seed: int, splits: tuple[str, ...] = ("val",), wall_cap_s: float | None = None):
    sc, info = fit(task, model, hp, seed, wall_cap_s)
    return {s: sc.score(features(task, s)[0]) for s in splits}, info


def _mlp(task, hp, seed, Xtr, ytr, ratio, wall_cap_s, max_epochs=60, patience=10, batch=4096):
    seed_everything(seed, deterministic=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = (torch.from_numpy(a).to(dev) for a in scaler(task))
    X = torch.from_numpy(np.ascontiguousarray(Xtr)).to(dev)
    y = torch.from_numpy(ytr.astype(np.int64)).to(dev)
    Xva, yva = features(task, "val")
    Xv = torch.from_numpy(np.ascontiguousarray(Xva)).to(dev)
    d, layers = hp["hidden"], []
    f = X.shape[1]
    for _ in range(hp["layers"]):
        layers += [nn.Linear(f, d), nn.ReLU(), nn.Dropout(hp["dropout"])]; f = d
    net = nn.Sequential(*layers, nn.Linear(f, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    gen = torch.Generator(device=dev).manual_seed(seed)

    @torch.no_grad()
    def score(Z):
        net.eval()
        return torch.cat([net((Z[i:i + 65536] - mu) / sd).squeeze(-1) for i in range(0, len(Z), 65536)]).cpu().numpy()

    best, best_state, bad, t0, epochs = -1.0, None, 0, time.time(), 0
    while epochs < max_epochs and bad < patience:
        net.train()
        perm = torch.randperm(len(X), generator=gen, device=dev)
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            loss = losses.classification_loss(net((X[b] - mu) / sd).squeeze(-1), y[b], hp["imbalance"], ratio)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        epochs += 1
        m = auroc_auprc(yva[yva >= 0], score(Xv)[yva >= 0])
        if m["auprc"] > best:
            best, bad, best_state = m["auprc"], 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if wall_cap_s and time.time() - t0 > wall_cap_s:
            break
    net.load_state_dict(best_state)
    return net.cpu(), dict(epochs=epochs, n_params=int(sum(p.numel() for p in net.parameters())))

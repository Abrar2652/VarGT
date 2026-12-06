"""Training of sequence and graph models with early stopping on validation AUPRC. Resumable from runs/<...>/last.pt."""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..eval.basic import auroc_auprc
from ..models import build
from ..paths import REPO, processed
from ..seeding import seed_everything
from . import losses
from .data import TASKS, SeqData, build_seq, length_bucketed_batches, load_split, load_stats

ROWS_PER_BATCH = 2048       # padded rows (stays x longest stay) per batch; identical for every model
MAX_EPOCHS = 60
PATIENCE = 10
GRAD_CLIP = 1.0
_CACHE: dict = {}


def withhold(stays, drop_vars):
    """The named variables are never observed (feature-group ablations, PLAN Phase 4). Statistics are unchanged."""
    if not drop_vars:
        return stays
    X = stays.X.copy()
    X[:, [stays.var_names.index(v) for v in drop_vars]] = np.nan
    return dataclasses.replace(stays, X=X)


def load_dev(task: str, device, splits=("train", "val"), drop_vars=()) -> dict:
    """Training and validation tensors on the device, the training statistics and the training-split graphs."""
    key = (task, str(device), tuple(splits), tuple(drop_vars))
    if key not in _CACHE:
        st = load_stats(task)
        g = np.load(processed(TASKS[task][0]) / f"graphs_{task}.npz")
        out = {s: build_seq(withhold(load_split(task, s), drop_vars), st).to(device) for s in splits}
        out["stats"] = st
        out["graphs"] = {k: torch.from_numpy(g[k]) for k in ("corr_topk", "pcorr")}
        _CACHE[key] = out
    return _CACHE[key]


@torch.no_grad()
def predict(model, data: SeqData, rows_per_batch: int = ROWS_PER_BATCH) -> np.ndarray:
    """Logits for every row of `data`, in storage order."""
    model.eval()
    out = torch.zeros(len(data.y) - 1, device=data.x.device)
    for idx in length_bucketed_batches(data.lengths, rows_per_batch, None):
        b = data.batch(idx)
        logit = model(b["x"], b["time"], b["static"])
        rows = torch.as_tensor(data.offsets[idx], device=logit.device)[:, None] + torch.arange(logit.shape[1], device=logit.device)
        out[rows[b["valid"]]] = logit[b["valid"]]
    return out.cpu().numpy()


def evaluate(model, data: SeqData) -> tuple[dict, np.ndarray]:
    logit = predict(model, data)
    y = data.y[:-1].cpu().numpy()
    keep = y >= 0
    return auroc_auprc(y[keep], logit[keep]), logit


def train(task: str, model_name: str, hp: dict, seed: int, run_dir: Path, device="cuda", max_epochs: int = MAX_EPOCHS,
          patience: int = PATIENCE, wall_cap_s: float | None = None, save_val_pred: bool = True, verbose: bool = True) -> dict:
    """hp: model hyperparameters plus lr, weight_decay, imbalance, and optionally lresp (lambda), prior_reg."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "result.json"
    if done.exists():
        return json.loads(done.read_text())
    seed_everything(seed, deterministic=False)
    hp = dict(hp)
    D = load_dev(task, device, drop_vars=tuple(hp.pop("drop_vars", ())))
    tr, va, st = D["train"], D["val"], D["stats"]
    lr, wd, imb = hp.pop("lr"), hp.pop("weight_decay"), hp.pop("imbalance")
    lam, prior_reg = float(hp.pop("lresp", 0.0)), float(hp.pop("prior_reg", 0.0))
    model = build(model_name, tr.x.shape[1], tr.static.shape[1], D["graphs"], **hp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ytr = tr.y[:-1]
    pos_weight = float((ytr == 0).sum() / (ytr == 1).sum().clamp_min(1))
    dirs = losses.Directions(st, REPO / "configs" / "clinical_directions.yaml").to(device) if lam > 0 else None
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    state = dict(epoch=0, best=-1.0, best_epoch=-1, bad=0, elapsed=0.0, history=[])
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        rng.bit_generator.state = ck["rng"]; gen.set_state(ck["gen"].to(device) if hasattr(ck["gen"], "to") else ck["gen"])
    (run_dir / "config.json").write_text(json.dumps(dict(task=task, model=model_name, hp={**hp, "lr": lr, "weight_decay": wd, "imbalance": imb, "lresp": lam, "prior_reg": prior_reg},
                                                         seed=seed, rows_per_batch=ROWS_PER_BATCH, max_epochs=max_epochs, patience=patience, wall_cap_s=wall_cap_s), indent=1))
    capped = False
    while state["epoch"] < max_epochs and state["bad"] < patience:
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for idx in length_bucketed_batches(tr.lengths, ROWS_PER_BATCH, rng):
            b = tr.batch(idx)
            logit = model(b["x"], b["time"], b["static"])
            loss = losses.classification_loss(logit, b["y"], imb, pos_weight)
            if lam > 0:
                xp, push = losses.perturb_adverse(b["x"], b["lengths"], dirs, gen)
                loss = loss + lam * losses.responsiveness_loss(logit, model(xp, b["time"], b["static"]), push, b["valid"])
            if prior_reg > 0 and hasattr(model, "regularizer"):
                loss = loss + model.regularizer(prior_reg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            tot += float(loss.detach()); n += 1
        if not np.isfinite(tot):
            raise FloatingPointError("training loss is not finite")
        m, _ = evaluate(model, va)
        state["epoch"] += 1
        state["elapsed"] += time.time() - t0
        state["history"].append(dict(epoch=state["epoch"], loss=tot / max(n, 1), **{k: m[k] for k in ("auroc", "auprc")}))
        if m["auprc"] > state["best"]:
            state.update(best=m["auprc"], best_epoch=state["epoch"], bad=0)
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            state["bad"] += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state, rng=rng.bit_generator.state, gen=gen.get_state()), last)
        if verbose:
            print(f"epoch {state['epoch']:3d} loss {tot / max(n, 1):.4f} val auprc {m['auprc']:.4f} auroc {m['auroc']:.4f} "
                  f"best {state['best']:.4f}@{state['best_epoch']} {time.time() - t0:.0f}s", flush=True)
        if wall_cap_s is not None and state["elapsed"] > wall_cap_s:
            capped = True
            break
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    m, logit = evaluate(model, va)
    if save_val_pred:
        np.save(run_dir / "val_logit.npy", logit.astype(np.float32))
    res = dict(val_auprc=m["auprc"], val_auroc=m["auroc"], val_prevalence=m["prevalence"], best_epoch=state["best_epoch"],
               epochs=state["epoch"], train_seconds=state["elapsed"], capped=capped,
               n_params=int(sum(p.numel() for p in model.parameters())), history=state["history"])
    done.write_text(json.dumps(res, indent=1))
    last.unlink(missing_ok=True)
    return res

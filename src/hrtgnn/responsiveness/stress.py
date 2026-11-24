"""Responsiveness stress tests (PLAN Phase 8), after Pias et al., Commun Med 2025;5:62 (docs/pias2025_method_notes.md).

These tests measure input sensitivity. They are not evidence of earlier detection.

Test cases are edits of real base stays in raw clinical units, so every model sees them through its normal preprocessing.
A case set is a `Stays` object plus a table `meta` with one row per case.
  single   : one variable set to a swept value at every hour, all else as recorded
  pair     : two variables set to grid values at every hour
  critical : one variable set inside its critical range at every hour
  trend    : over the last L hours one variable (or a combined pattern) moves from the patient's own value to the critical
             threshold, linearly or as a step at trend onset; hours before the trend are unchanged
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ..data.container import Stays

MAX_HOURS = 48
GRID_SINGLE, GRID_PAIR = 21, 9
TREND_HOURS = (6, 12, 24)


def load_zones(path: Path, var_names: list[str], available: np.ndarray) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    ok = {v for v, a in zip(var_names, available) if a}
    cfg["variables"] = {v: z for v, z in cfg["variables"].items() if v in ok}
    cfg["pairs"] = [p for p in cfg["pairs"] if all(v in ok for v in p)]
    cfg["combined"] = {k: {v: s for v, s in d.items() if v in ok} for k, d in cfg["combined"].items()}
    return cfg


def choose_base(stays: Stays, n: int, seed: int, min_hours: int = 24) -> np.ndarray:
    """Non-event stays with at least min_hours of record, chosen at random with a fixed seed."""
    ok = np.flatnonzero(~np.isfinite(stays.event_hour) & (stays.lengths >= min_hours))
    return np.sort(np.random.default_rng(seed).choice(ok, min(n, len(ok)), replace=False))


def _ffill_last(x: np.ndarray, default: float) -> np.ndarray:
    """Latest observed value at or before each hour, `default` before the first observation."""
    T = len(x)
    idx = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(T), -1))
    return np.where(idx >= 0, x[np.maximum(idx, 0)], default)


def _critical_value(z: dict, side: str) -> float:
    return float(z["critical_low"] if side == "low" else z["critical_high"])


def _sides(z: dict) -> list[str]:
    return [s for s in ("low", "high") if f"critical_{s}" in z]


def build(stays: Stays, base: np.ndarray, zones: dict) -> tuple[Stays, list[dict]]:
    names = stays.var_names
    col = {v: names.index(v) for v in zones["variables"]}
    Xs, meta = [], []

    def add(x, **m):
        Xs.append(x); meta.append(m)

    for b in base:
        x0 = stays.X[stays.rows(b)][:MAX_HOURS].copy()
        T = len(x0)
        add(x0.copy(), kind="base", base=int(b), T=T)
        for v, z in zones["variables"].items():
            j = col[v]
            for val in np.linspace(z["sweep"][0], z["sweep"][1], GRID_SINGLE):
                x = x0.copy(); x[:, j] = val
                add(x, kind="single", base=int(b), var=v, value=float(val), T=T)
            mid = float(np.mean(z["normal"]))
            x = x0.copy(); x[:, j] = mid
            add(x, kind="normal", base=int(b), var=v, value=mid, T=T)
            for side in _sides(z):
                edge = z["sweep"][0] if side == "low" else z["sweep"][1]
                for where, val in (("threshold", _critical_value(z, side)), ("deep", 0.5 * (_critical_value(z, side) + edge))):
                    x = x0.copy(); x[:, j] = val
                    add(x, kind="critical", base=int(b), var=v, side=side, where=where, value=float(val), T=T)
                own = _ffill_last(x0[:, j], mid)
                for L in TREND_HOURS:
                    if L >= T:
                        continue
                    start = own[T - L - 1]
                    for shape in ("linear", "step"):
                        x = x0.copy()
                        ramp = np.linspace(start, _critical_value(z, side), L + 1)[1:] if shape == "linear" else np.full(L, _critical_value(z, side))
                        x[T - L:, j] = ramp
                        add(x, kind="trend", base=int(b), var=v, side=side, shape=shape, hours=L, T=T)
        for name, pattern in zones["combined"].items():
            for L in TREND_HOURS:
                if L >= T or not pattern:
                    continue
                for shape in ("linear", "step"):
                    x = x0.copy()
                    for v, side in pattern.items():
                        z = zones["variables"][v]; j = col[v]
                        start = _ffill_last(x0[:, j], float(np.mean(z["normal"])))[T - L - 1]
                        x[T - L:, j] = np.linspace(start, _critical_value(z, side), L + 1)[1:] if shape == "linear" else _critical_value(z, side)
                    add(x, kind="trend", base=int(b), var=name, side="combined", shape=shape, hours=L, T=T)
    for b in base[: max(1, len(base) // 2)]:
        x0 = stays.X[stays.rows(b)][:MAX_HOURS].copy()
        for v1, v2 in zones["pairs"]:
            z1, z2 = zones["variables"][v1], zones["variables"][v2]
            for a in np.linspace(*z1["sweep"], GRID_PAIR):
                for c in np.linspace(*z2["sweep"], GRID_PAIR):
                    x = x0.copy(); x[:, col[v1]] = a; x[:, col[v2]] = c
                    add(x, kind="pair", base=int(b), var=f"{v1}|{v2}", value=float(a), value2=float(c), T=len(x0))
    lens = np.array([len(x) for x in Xs])
    bidx = np.array([m["base"] for m in meta])
    cases = Stays(np.concatenate(Xs).astype(np.float32), np.zeros(lens.sum(), np.int8), np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
                  stays.static[bidx], np.full(len(Xs), np.nan, np.float32), np.array([f"case{i:07d}" for i in range(len(Xs))]),
                  stays.patient_id[bidx], names, stays.static_names, stays.name + ":stress", stays.version, stays.start_hour[bidx])
    return cases, meta


def summarize(meta: list[dict], offsets: np.ndarray, risk: np.ndarray, threshold: float, zones: dict) -> dict:
    """risk: per-row risk (same scale as `threshold`) for the case set. Returns the Phase 8 summaries for one model/seed."""
    last = risk[offsets[1:] - 1]
    by = {}
    for i, m in enumerate(meta):
        by.setdefault(m["kind"], []).append(i)
    out: dict = {}
    crit = by.get("critical", [])
    out["critical_recognised_rate"] = float(np.mean(last[crit] >= threshold)) if crit else float("nan")
    normal = {(meta[i]["base"], meta[i]["var"]): last[i] for i in by.get("normal", [])}
    out["mean_risk_increase_normal_to_critical"] = float(np.mean([last[i] - normal[(meta[i]["base"], meta[i]["var"])] for i in crit])) if crit else float("nan")
    out["critical_recognised_rate_by_variable"] = {}
    for v in zones["variables"]:
        idx = [i for i in crit if meta[i]["var"] == v]
        if idx:
            out["critical_recognised_rate_by_variable"][v] = float(np.mean(last[idx] >= threshold))
    # monotonicity: moving outward from the normal range, risk should not fall
    viol = tot = 0
    curves: dict = {}
    for i in by.get("single", []):
        curves.setdefault((meta[i]["base"], meta[i]["var"]), []).append((meta[i]["value"], last[i]))
    sweep_mean: dict = {}
    for (b, v), pts in curves.items():
        pts.sort()
        vals, r = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        sweep_mean.setdefault(v, []).append(r)
        lo, hi = zones["variables"][v]["normal"]
        up, down = vals >= hi, vals <= lo
        d_up, d_down = np.diff(r[up]), np.diff(r[down][::-1])
        z = zones["variables"][v]
        if "critical_high" in z:
            viol += int((d_up < -1e-6).sum()); tot += len(d_up)
        if "critical_low" in z:
            viol += int((d_down < -1e-6).sum()); tot += len(d_down)
    out["monotonicity_violation_rate"] = float(viol / tot) if tot else float("nan")
    out["single_attribute_curves"] = {v: dict(values=np.linspace(*zones["variables"][v]["sweep"], len(rs[0])).tolist(),
                                              mean=np.mean(rs, 0).tolist(), sd=np.std(rs, 0).tolist()) for v, rs in sweep_mean.items()}
    # deteriorating time series: recognised at the end, and hours from trend onset to the first threshold crossing
    tr = by.get("trend", [])
    rec, hrs, groups = [], [], {}
    for i in tr:
        m = meta[i]
        seg = risk[offsets[i + 1] - m["hours"]: offsets[i + 1]]
        crossed = seg >= threshold
        rec.append(bool(crossed[-1])); hrs.append(float(np.argmax(crossed) + 1) if crossed.any() else np.nan)
        groups.setdefault((m["shape"], m["hours"], "combined" if m["side"] == "combined" else "single"), []).append((rec[-1], hrs[-1]))
    out["trend_recognised_rate"] = float(np.mean(rec)) if rec else float("nan")
    out["trend_hours_to_crossing_median"] = float(np.nanmedian(hrs)) if np.isfinite(hrs).any() else float("nan")
    out["trend_never_crossed_rate"] = float(np.mean(~np.isfinite(hrs))) if hrs else float("nan")
    out["trend_by_group"] = {f"{s}_{h}h_{k}": dict(recognised_rate=float(np.mean([g[0] for g in gs])),
                                                  never_crossed_rate=float(np.mean([not np.isfinite(g[1]) for g in gs])), n=len(gs))
                             for (s, h, k), gs in sorted(groups.items())}
    surf: dict = {}
    for i in by.get("pair", []):
        surf.setdefault(meta[i]["var"], {}).setdefault((meta[i]["value"], meta[i]["value2"]), []).append(last[i])
    out["pair_surfaces"] = {p: dict(v1=sorted({k[0] for k in d}), v2=sorted({k[1] for k in d}),
                                    mean=[[float(np.mean(d[(a, c)])) for c in sorted({k[1] for k in d})] for a in sorted({k[0] for k in d})])
                            for p, d in surf.items()}
    out["n_cases"] = {k: len(v) for k, v in by.items()}
    return out

"""One long-only, fully invested maximum-Sharpe portfolio (PRD 8.1, 8.3, 8.4, 8.6).

    maximise (w'mu - rf) / sqrt(w' Sigma w)
    s.t.  1'w = 1,  0 <= w_i <= stock_cap,  sector sums <= sector_cap,
          optional segment bands lo <= sum_seg w <= hi

SciPy SLSQP with deterministic multi-starts and post-solution checks. Infeasible constraint
sets are explained, never silently relaxed. The Efficient Frontier is a diagnostic curve for
the selected set only; it is not a menu of alternative portfolios.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import ModelConfig

TOL = 1e-6


@dataclass
class OptResult:
    status: str                       # OPTIMAL | INFEASIBLE | SOLVER_FAILED
    weights: pd.Series
    sharpe: float = np.nan
    exp_return: float = np.nan
    volatility: float = np.nan
    message: str = ""
    explanations: List[str] = field(default_factory=list)
    residuals: Dict[str, float] = field(default_factory=dict)
    starts: pd.DataFrame = field(default_factory=pd.DataFrame)


def _groups(names, mapping: Optional[dict]) -> Dict[str, List[int]]:
    g: Dict[str, List[int]] = {}
    if not mapping:
        return g
    for i, t in enumerate(names):
        g.setdefault(mapping.get(t) or "UNMAPPED", []).append(i)
    return g


def feasibility(names: List[str], cfg: ModelConfig, sector_map: Optional[dict], segment_map: Optional[dict]) -> List[str]:
    n = len(names)
    out = []
    if n == 0:
        return ["No stocks selected"]
    if n * cfg.stock_cap < 1 - TOL:
        out.append(f"INFEASIBLE: {n} names x {cfg.stock_cap:.0%} stock cap = {n * cfg.stock_cap:.0%} < 100%. "
                   f"Needs >= {int(np.ceil(1 / cfg.stock_cap))} names or a stock cap >= {1 / n:.1%}.")
    sec = _groups(names, sector_map)
    if sec and set(sec) != {"UNMAPPED"}:
        cap_total = sum(min(cfg.sector_cap if s != "UNMAPPED" else 1.0, len(ix) * cfg.stock_cap) for s, ix in sec.items())
        if cap_total < 1 - TOL:
            out.append(f"INFEASIBLE: sector caps allow at most {cap_total:.0%} invested across "
                       f"{len(sec)} sectors with a {cfg.sector_cap:.0%} sector cap.")
    if cfg.segment_bands and segment_map:
        seg = _groups(names, segment_map)
        lo_sum = sum(lo for lo, _ in cfg.segment_bands.values())
        hi_sum = sum(min(hi, len(seg.get(s, [])) * cfg.stock_cap) for s, (_, hi) in cfg.segment_bands.items())
        if lo_sum > 1 + TOL:
            out.append(f"INFEASIBLE: segment lower bands sum to {lo_sum:.0%} > 100%.")
        if hi_sum < 1 - TOL:
            out.append(f"INFEASIBLE: segment upper bands / names allow at most {hi_sum:.0%}.")
        for s, (lo, _) in cfg.segment_bands.items():
            cap = len(seg.get(s, [])) * cfg.stock_cap
            if lo > cap + TOL:
                out.append(f"INFEASIBLE: {s} lower band {lo:.0%} but selected {s} names can hold only {cap:.0%}.")
    return out


def _constraints(names, cfg, sector_map, segment_map):
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}]
    for s, ix in _groups(names, sector_map).items():
        if s == "UNMAPPED":
            continue
        a = np.zeros(len(names)); a[ix] = 1
        cons.append({"type": "ineq", "fun": lambda w, a=a: cfg.sector_cap - a @ w, "jac": lambda w, a=a: -a})
    if cfg.segment_bands and segment_map:
        seg = _groups(names, segment_map)
        for s, (lo, hi) in cfg.segment_bands.items():
            a = np.zeros(len(names)); a[seg.get(s, [])] = 1
            cons.append({"type": "ineq", "fun": lambda w, a=a, lo=lo: a @ w - lo, "jac": lambda w, a=a: a})
            cons.append({"type": "ineq", "fun": lambda w, a=a, hi=hi: hi - a @ w, "jac": lambda w, a=a: -a})
    return cons


def check(w: np.ndarray, names, cfg, sector_map, segment_map) -> Dict[str, float]:
    res = {"sum_minus_one": float(w.sum() - 1), "min_weight": float(w.min()),
           "max_weight_minus_cap": float(w.max() - cfg.stock_cap), "sector_cap_violation": 0.0,
           "segment_band_violation": 0.0}
    for s, ix in _groups(names, sector_map).items():
        if s != "UNMAPPED":
            res["sector_cap_violation"] = max(res["sector_cap_violation"], float(w[ix].sum() - cfg.sector_cap))
    if cfg.segment_bands and segment_map:
        seg = _groups(names, segment_map)
        for s, (lo, hi) in cfg.segment_bands.items():
            x = float(w[seg.get(s, [])].sum()) if seg.get(s) else 0.0
            res["segment_band_violation"] = max(res["segment_band_violation"], lo - x, x - hi)
    return res


def _ok(res: Dict[str, float]) -> bool:
    return (abs(res["sum_minus_one"]) < 1e-5 and res["min_weight"] > -1e-7 and res["max_weight_minus_cap"] < 1e-5
            and res["sector_cap_violation"] < 1e-5 and res["segment_band_violation"] < 1e-5)


def _starts(n, cap, vol, k, seed):
    rng = np.random.default_rng(seed)
    out = [np.full(n, 1 / n)]
    iv = 1 / vol
    out.append(iv / iv.sum())
    while len(out) < k:
        out.append(rng.dirichlet(np.ones(n)))
    return [np.minimum(x, cap) / np.minimum(x, cap).sum() for x in out]


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, rf: float, cfg: ModelConfig,
               sector_map: Optional[dict] = None, segment_map: Optional[dict] = None) -> OptResult:
    names = list(mu.index)
    expl = feasibility(names, cfg, sector_map, segment_map)
    if expl:
        return OptResult("INFEASIBLE", pd.Series(0.0, index=names), explanations=expl,
                         message="Constraints cannot be met together; nothing was relaxed.")
    m, S = mu.values, cov.loc[names, names].values
    if np.all(m <= rf):
        return OptResult("INFEASIBLE", pd.Series(0.0, index=names),
                         explanations=["No selected stock has expected return above the risk-free rate"])

    def neg_sharpe(w):
        v = np.sqrt(max(w @ S @ w, 1e-16))
        return -(w @ m - rf) / v

    def grad(w):
        v2 = max(w @ S @ w, 1e-16); v = np.sqrt(v2); ex = w @ m - rf
        return -(m * v - ex * (S @ w) / v) / v2

    cons = _constraints(names, cfg, sector_map, segment_map)
    bounds = [(0.0, cfg.stock_cap)] * len(names)
    rows, best = [], None
    for i, w0 in enumerate(_starts(len(names), cfg.stock_cap, np.sqrt(np.diag(S)), cfg.n_starts, cfg.seed)):
        r = minimize(neg_sharpe, w0, jac=grad, bounds=bounds, constraints=cons, method="SLSQP",
                     options={"maxiter": 1000, "ftol": 1e-12})
        w = np.clip(r.x, 0, cfg.stock_cap)
        res = check(w, names, cfg, sector_map, segment_map)
        rows.append({"start": i, "success": bool(r.success), "sharpe": -neg_sharpe(w), "n_iter": int(r.nit),
                     "message": r.message, "feasible": _ok(res)})
        if _ok(res) and (best is None or -neg_sharpe(w) > best[1] + 1e-12):
            best = (w, -neg_sharpe(w), r)
    starts = pd.DataFrame(rows)
    if best is None:
        return OptResult("SOLVER_FAILED", pd.Series(0.0, index=names), starts=starts,
                         message="No start produced a solution satisfying all constraints",
                         explanations=["Solver failed to find a feasible point; constraints not relaxed"])
    w = best[0].copy()
    # remove numerical dust and re-check (no renormalisation that could breach caps)
    dust = w < cfg.min_weight
    if dust.any() and w[~dust].sum() > 0:
        w2 = w.copy(); w2[dust] = 0; w2 = w2 / w2.sum()
        if _ok(check(w2, names, cfg, sector_map, segment_map)):
            w = w2
    res = check(w, names, cfg, sector_map, segment_map)
    er, vol = float(w @ m), float(np.sqrt(w @ S @ w))
    agree = (starts.feasible & (starts.sharpe > best[1] - 1e-4)).sum()
    return OptResult("OPTIMAL", pd.Series(w, index=names), sharpe=(er - rf) / vol, exp_return=er, volatility=vol,
                     message=f"SLSQP best of {len(starts)} starts ({agree} agree within 1e-4); local optimum for the "
                             f"selected set - no global claim over all 20-stock combinations",
                     residuals=res, starts=starts)


def efficient_frontier(mu: pd.Series, cov: pd.DataFrame, rf: float, cfg: ModelConfig,
                       sector_map=None, segment_map=None, points: Optional[int] = None) -> pd.DataFrame:
    names = list(mu.index)
    if feasibility(names, cfg, sector_map, segment_map):
        return pd.DataFrame(columns=["exp_return", "volatility", "sharpe"])
    m, S = mu.values, cov.loc[names, names].values
    cons = _constraints(names, cfg, sector_map, segment_map)
    bounds = [(0.0, cfg.stock_cap)] * len(names)
    w0 = np.full(len(names), 1 / len(names))
    mv = minimize(lambda w: w @ S @ w, w0, jac=lambda w: 2 * S @ w, bounds=bounds, constraints=cons,
                  method="SLSQP", options={"maxiter": 1000, "ftol": 1e-14})
    mr = minimize(lambda w: -(w @ m), w0, jac=lambda w: -m, bounds=bounds, constraints=cons,
                  method="SLSQP", options={"maxiter": 1000})
    lo, hi = float(mv.x @ m), float(mr.x @ m)
    rows = []
    w_prev = mv.x
    for tgt in np.linspace(lo, hi, points or cfg.frontier_points):
        c2 = cons + [{"type": "ineq", "fun": lambda w, t=tgt: w @ m - t, "jac": lambda w: m}]
        r = minimize(lambda w: w @ S @ w, w_prev, jac=lambda w: 2 * S @ w, bounds=bounds, constraints=c2,
                     method="SLSQP", options={"maxiter": 1000, "ftol": 1e-14})
        if r.success:
            w_prev = r.x
            v = float(np.sqrt(r.x @ S @ r.x)); e = float(r.x @ m)
            rows.append({"exp_return": e, "volatility": v, "sharpe": (e - rf) / v})
    return pd.DataFrame(rows)

"""INR budget -> whole shares (PRD 8.4, 8.5) and the single-portfolio build.

    target_inr_i = A * w_i
    shares_i     = floor(target_inr_i / P_i)          P_i = latest validated close (as-of date shown)
    spend        = sum(shares_i * P_i)      residual cash = A - spend   (never negative)

Budget feasibility: if any optimised holding cannot buy one share, the name with the largest
shortfall is removed, weights are re-optimised under the SAME constraints, and the step is
logged. If the constraints become infeasible the run stops and asks for a larger budget.
Brokerage, taxes, stamp duty, slippage and impact are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import optimiser
from .config import ModelConfig
from .estimates import Inputs, estimate
from .selection import select


def allocate(weights: pd.Series, prices: pd.Series, amount: float) -> (pd.DataFrame, dict):
    w = weights[weights > 0]
    p = prices.reindex(w.index)
    target = amount * w
    shares = np.floor(target / p).astype(int)
    spend_i = shares * p
    spend = float(spend_i.sum())
    df = pd.DataFrame({"nse_symbol": w.index, "target_weight": w.values, "target_inr": target.values,
                       "latest_price": p.values, "estimated_shares": shares.values,
                       "estimated_spend_inr": spend_i.values})
    df["realised_weight"] = df["estimated_spend_inr"] / amount
    df["rounding_drift"] = df["realised_weight"] - df["target_weight"]
    summary = {"investment_amount_inr": amount, "estimated_spend_inr": spend,
               "residual_cash_inr": amount - spend, "residual_cash_pct": (amount - spend) / amount,
               "n_holdings_with_shares": int((shares > 0).sum())}
    assert spend <= amount + 1e-6, "allocation overspent"   # never overspend
    return df, summary


@dataclass
class PortfolioRun:
    status: str
    messages: List[str]
    inputs: Optional[Inputs]
    selected: List[str]
    selection_trace: pd.DataFrame
    opt: Optional[optimiser.OptResult]
    holdings: pd.DataFrame
    allocation_summary: dict
    budget_trace: pd.DataFrame
    frontier: pd.DataFrame
    sensitivity: pd.DataFrame
    min_budget_for_all_names: float = np.nan
    extras: Dict = field(default_factory=dict)


def _maps(master):
    if master is None or not len(master):
        return None, None
    m = master.set_index("nse_symbol")
    return m["sector"].fillna("UNMAPPED").to_dict(), m["segment"].dropna().to_dict()


def build_portfolio(rets: pd.DataFrame, prices_asof: pd.Series, mkt: pd.Series, rf_daily: pd.Series,
                    cfg: ModelConfig, cluster_map: dict, master: Optional[pd.DataFrame] = None,
                    factor_prior: Optional[pd.Series] = None, amount: Optional[float] = None,
                    with_frontier: bool = True, with_sensitivity: bool = True) -> PortfolioRun:
    amount = float(cfg.investment_amount_inr if amount is None else amount)
    msgs: List[str] = []
    if amount <= 0:
        return PortfolioRun("INVALID_AMOUNT", ["Investment amount must be a positive INR value"], None, [],
                            pd.DataFrame(), None, pd.DataFrame(), {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    inp = estimate(rets, mkt, rf_daily, cfg, factor_prior=factor_prior)
    for t, why in inp.dropped.items():
        msgs.append(f"{t} dropped from estimation: {why}")
    sector_map, segment_map = _maps(master)
    if master is None:
        msgs.append("Sector caps and segment bands INACTIVE: universe master not supplied")
    selected, trace = select(inp, cfg, cluster_map, master)
    names = list(selected)
    btrace = []
    opt = None
    min_budget = np.nan
    while True:
        mu = inp.mu.loc[names]
        cov = inp.cov.loc[names, names]
        opt = optimiser.max_sharpe(mu, cov, inp.rf_annual, cfg, sector_map, segment_map)
        if opt.status != "OPTIMAL":
            msgs += opt.explanations
            if btrace:
                msgs.append("Budget too small for a feasible whole-share portfolio under the active constraints: "
                            f"increase the amount (estimated minimum to hold the original selection: INR {min_budget:,.0f})")
                status = "BUDGET_INFEASIBLE"
            else:
                status = opt.status
            return PortfolioRun(status, msgs, inp, selected, trace, opt, pd.DataFrame(), {},
                                pd.DataFrame(btrace), pd.DataFrame(), pd.DataFrame(), min_budget)
        w = opt.weights[opt.weights > 0]
        px = prices_asof.reindex(w.index)
        need = px / w                                   # budget at which each name affords 1 share
        if not btrace:
            min_budget = float(need.max())
        short = need[need > amount]
        if short.empty:
            break
        drop = short.idxmax()
        btrace.append({"iteration": len(btrace) + 1, "removed": drop, "price": float(px[drop]),
                       "target_inr": float(amount * w[drop]),
                       "reason": f"INR {amount * w[drop]:,.0f} target < 1 share at INR {px[drop]:,.2f}",
                       "holdings_after": len(w) - 1})
        names = [n for n in w.index if n != drop]
    holdings, summ = allocate(opt.weights, prices_asof, amount)
    if master is not None:
        holdings = holdings.merge(master[["nse_symbol", "company_name", "sector", "segment"]], on="nse_symbol", how="left")
    holdings["exp_return"] = holdings.nse_symbol.map(inp.mu)
    holdings["volatility"] = holdings.nse_symbol.map(pd.Series(np.sqrt(np.diag(inp.cov.values)), inp.cov.index))
    holdings["beta"] = holdings.nse_symbol.map(inp.beta)
    holdings = holdings.sort_values("target_weight", ascending=False).reset_index(drop=True)
    if btrace:
        msgs.append(f"Budget feasibility removed {len(btrace)} name(s); see budget trace")
    if summ["n_holdings_with_shares"] < len(holdings):
        msgs.append("Some holdings received zero shares after rounding")
    front = optimiser.efficient_frontier(inp.mu.loc[list(opt.weights.index)], inp.cov.loc[list(opt.weights.index), list(opt.weights.index)],
                                         inp.rf_annual, cfg, sector_map, segment_map) if with_frontier else pd.DataFrame()
    sens = sensitivity(rets, mkt, rf_daily, cfg, list(opt.weights.index), opt.weights, sector_map, segment_map,
                       factor_prior) if with_sensitivity else pd.DataFrame()
    return PortfolioRun("OPTIMAL", msgs, inp, selected, trace, opt, holdings, summ, pd.DataFrame(btrace), front,
                        sens, min_budget)


def sensitivity(rets, mkt, rf_daily, cfg: ModelConfig, names, base_w, sector_map, segment_map, factor_prior):
    """Diagnostics only: re-solve the SAME selected set under alternative lambda / MRP values.
    These are not alternative portfolios and are never returned as investment output."""
    rows = []
    variants = [("lambda", l, cfg.mrp_annual_assumption) for l in cfg.sensitivity_lambdas] + \
               [("mrp", cfg.shrinkage_lambda, m) for m in cfg.sensitivity_mrps]
    for kind, lam, mrp in variants:
        inp = estimate(rets[names], mkt, rf_daily, cfg, lam=lam, mrp=mrp, factor_prior=factor_prior)
        o = optimiser.max_sharpe(inp.mu.loc[names], inp.cov.loc[names, names], inp.rf_annual, cfg, sector_map, segment_map)
        if o.status != "OPTIMAL":
            rows.append({"variant": f"{kind}", "lambda": lam, "mrp": mrp, "status": o.status}); continue
        diff = (o.weights - base_w.reindex(o.weights.index).fillna(0)).abs().sum() / 2
        rows.append({"variant": kind, "lambda": lam, "mrp": mrp, "status": o.status, "sharpe_est": o.sharpe,
                     "exp_return": o.exp_return, "volatility": o.volatility, "weight_turnover_vs_base": diff,
                     "n_nonzero": int((o.weights > 0).sum())})
    return pd.DataFrame(rows)

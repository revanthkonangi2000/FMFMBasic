"""Fama-French five-factor and momentum-augmented six-factor regressions (PRD section 6).

Monthly frequency only: stock month-end simple returns minus monthly rf, aligned by calendar
month to the factor file. Regressions end at the latest COMMON month - missing months are
never invented. >= 36 aligned months required, >= 48 preferred.

Data-dictionary guard: the market column 'MKT' must be declared raw or excess
(cfg.factor_mkt_definition). If it is raw, RF is subtracted once; if excess, it is used as is.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from .capm import ols_hac
from .config import ModelConfig
from .timeseries import monthly_returns

FF5 = ["MKT_RF", "SMB", "HML", "RMW", "CMA"]
FF6 = FF5 + ["WML"]
FF3 = ["MKT_RF", "SMB", "HML"]
CARHART = FF3 + ["WML"]
MODEL_NAMES = {"FF5": "FF5", "FF6": "FF5+WML (momentum-augmented six-factor)",
               "FF3": "FF3 (RMW/CMA unavailable)", "CARHART": "FF3+WML (Carhart four-factor)"}


def available_models(design: pd.DataFrame) -> dict:
    has = lambda c: c in design and design[c].notna().any()
    wml = has("WML")
    if has("RMW") and has("CMA"):
        out = {MODEL_NAMES["FF5"]: FF5}
        if wml:
            out[MODEL_NAMES["FF6"]] = FF6
    else:
        out = {MODEL_NAMES["FF3"]: FF3}
        if wml:
            out[MODEL_NAMES["CARHART"]] = CARHART
    return out


def monthly_rf(factors: pd.DataFrame, rf_daily: pd.Series) -> pd.Series:
    if "RF" in factors and factors["RF"].notna().any():
        return factors.set_index("month")["RF"]
    return (1 + rf_daily).groupby(rf_daily.index.to_period("M")).prod() - 1


def factor_design(factors: pd.DataFrame, rf_m: pd.Series, cfg: ModelConfig) -> Tuple[Optional[pd.DataFrame], str]:
    if cfg.factor_mkt_definition == "unknown":
        return None, ("BLOCKED: declare whether factor column MKT is a raw market return or already "
                      "MKT-RF (config factor_mkt_definition = raw | excess) before regression")
    f = factors.set_index("month").copy()
    if cfg.factor_mkt_definition == "raw":
        f["MKT_RF"] = f["MKT"] - rf_m.reindex(f.index)
        note = "MKT declared raw: MKT_RF = MKT - RF (RF subtracted once)"
    else:
        f["MKT_RF"] = f["MKT"]
        note = "MKT declared excess: used as MKT_RF without subtracting RF"
    return f, note


def _diag(m) -> dict:
    resid = m.resid
    try:
        bp = het_breuschpagan(resid, m.model.exog)[1]
    except Exception:
        bp = np.nan
    return {"durbin_watson": durbin_watson(resid), "breusch_pagan_p": bp,
            "jarque_bera_p": jarque_bera(resid)[1]}


def regress(y_ex: pd.Series, design: pd.DataFrame, cols, cfg: ModelConfig, name: str, model: str) -> list:
    df = pd.concat([y_ex.rename("y"), design[cols]], axis=1).dropna()
    n = len(df)
    base = {"entity": name, "model": model, "n_months": n,
            "first_month": str(df.index.min()) if n else None, "last_month": str(df.index.max()) if n else None}
    if n < cfg.min_factor_months:
        return [{**base, "term": "ALL", "status": f"INSUFFICIENT_OBS (<{cfg.min_factor_months})"}]
    m = ols_hac(df["y"], df[cols], lags=3)
    rel = "OK" if n >= cfg.preferred_factor_months else f"LESS_RELIABLE (<{cfg.preferred_factor_months} months)"
    ci = m.conf_int()
    d = _diag(m)
    rows = []
    for term in ["const"] + list(cols):
        rows.append({**base, "term": "alpha" if term == "const" else term,
                     "coef": m.params[term], "t_stat": m.tvalues[term], "p_value": m.pvalues[term],
                     "ci_low": ci.loc[term, 0], "ci_high": ci.loc[term, 1],
                     "r_squared": m.rsquared, "adj_r_squared": m.rsquared_adj, "status": rel, **d})
    return rows


def run_factor_models(prices: pd.DataFrame, factors: Optional[pd.DataFrame], rf_daily: pd.Series,
                      cfg: ModelConfig, extra_series: Optional[dict] = None) -> Tuple[pd.DataFrame, str]:
    if factors is None:
        return pd.DataFrame(), "Factor file not supplied"
    rf_m = monthly_rf(factors, rf_daily)
    design, note = factor_design(factors, rf_m, cfg)
    if design is None:
        return pd.DataFrame(), note
    mr = monthly_returns(prices, drop_partial_last=True)
    rows = []
    models = available_models(design)
    if MODEL_NAMES["FF3"] in models:
        note += " | RMW / CMA not in the factor file: FF5 is not estimable, FF3 and FF3+WML (Carhart) are reported instead"
    entities = {t: mr[t] for t in mr.columns}
    for k, s in (extra_series or {}).items():
        entities[k] = s
    for name, r in entities.items():
        y_ex = (r - rf_m.reindex(r.index)).dropna()
        for model, cols in models.items():
            rows += regress(y_ex, design, cols, cfg, name, model)
    return pd.DataFrame(rows), note


def factor_implied_returns(results: pd.DataFrame, factors: pd.DataFrame, rf_annual: float,
                           cfg: ModelConfig, model: Optional[str] = None) -> pd.Series:
    """Model-implied annual return = rf + sum(loading * mean factor premium) x12."""
    if results is None or not len(results) or "coef" not in results:
        return pd.Series(dtype=float)
    f = factors.set_index("month")
    prem = {c: f[c].mean() * cfg.months_per_year for c in ["SMB", "HML", "RMW", "CMA", "WML"] if c in f}
    prem["MKT_RF"] = cfg.mrp_annual_assumption
    if model is None:   # the base (non-momentum) model that was estimated
        model = next((m for m in (MODEL_NAMES["FF5"], MODEL_NAMES["FF3"]) if m in set(results.model)), None)
        if model is None:
            return pd.Series(dtype=float)
    usable = results.status.eq("OK") | results.status.str.startswith("LESS")
    r = results[(results.model == model) & results.term.isin(list(prem)) & usable]
    out = r.assign(contrib=r.term.map(prem) * r.coef).groupby("entity")["contrib"].sum() + rf_annual
    return out

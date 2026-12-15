"""Expected-return vector and covariance matrix (PRD section 7).

Pre-declared expected-return estimator (fixed before any out-of-sample inspection):

    mu_i = (1 - lambda) * historical_mean_i + lambda * prior_i
    prior_i = average of the available model-implied returns:
              CAPM  rf + beta_i * MRP_assumed
              FF5   rf + sum(loading_ik * mean factor premium_k)   (only when factor data pass checks)

Covariance: Ledoit-Wolf shrinkage on synchronised daily simple returns, annualised x252.
Units: everything annual, simple-return based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .config import ModelConfig


@dataclass
class Inputs:
    mu: pd.Series
    cov: pd.DataFrame
    corr: pd.DataFrame
    hist_mean: pd.Series
    prior: pd.Series
    beta: pd.Series
    rf_annual: float
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    n_obs: int
    lw_shrinkage: float
    dropped: dict = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        vol = np.sqrt(np.diag(self.cov.values))
        return pd.DataFrame({"nse_symbol": self.mu.index, "mu": self.mu.values,
                             "hist_mean": self.hist_mean.values, "prior": self.prior.reindex(self.mu.index).values,
                             "beta": self.beta.reindex(self.mu.index).values, "volatility": vol,
                             "sharpe_est": (self.mu.values - self.rf_annual) / vol})


def synchronised_window(rets: pd.DataFrame, min_obs: int) -> (pd.DataFrame, dict):
    """Largest set of tickers with a common complete window of at least min_obs rows. Tickers
    with the shortest history are dropped one at a time (reported) - rows are never filled."""
    dropped = {}
    r = rets.copy()
    while r.shape[1] > 1:
        c = r.dropna()
        if len(c) >= min_obs:
            return c, dropped
        counts = r.notna().sum()
        worst = counts.idxmin()
        dropped[worst] = f"history too short for a synchronised {min_obs}-day window ({int(counts[worst])} obs)"
        r = r.drop(columns=worst)
    return r.dropna(), dropped


def estimate(rets: pd.DataFrame, mkt: pd.Series, rf_daily: pd.Series, cfg: ModelConfig,
             lam: Optional[float] = None, mrp: Optional[float] = None,
             factor_prior: Optional[pd.Series] = None) -> Inputs:
    D = cfg.days_per_year
    lam = cfg.shrinkage_lambda if lam is None else lam
    mrp = cfg.mrp_annual_assumption if mrp is None else mrp
    R, dropped = synchronised_window(rets, cfg.min_history_days)
    rf = rf_daily.reindex(R.index)
    rf_ann = float((1 + rf.mean()) ** D - 1)
    hist = R.mean() * D
    m = mkt.reindex(R.index)
    mx = (m - rf).values
    beta = {}
    ok = ~np.isnan(mx)
    for t in R.columns:
        y = (R[t] - rf).values
        k = ok & ~np.isnan(y)
        v = np.var(mx[k], ddof=1)
        beta[t] = np.cov(y[k], mx[k], ddof=1)[0, 1] / v if v > 0 else np.nan
    beta = pd.Series(beta)
    capm_prior = rf_ann + beta * mrp
    priors = [capm_prior]
    if factor_prior is not None and len(factor_prior):
        priors.append(factor_prior.reindex(R.columns))
    prior = pd.concat(priors, axis=1).mean(axis=1, skipna=True)
    mu = (1 - lam) * hist + lam * prior.fillna(hist)
    lw = LedoitWolf().fit(R.values)
    cov = pd.DataFrame(lw.covariance_ * D, index=R.columns, columns=R.columns)
    sd = np.sqrt(np.diag(cov.values))
    corr = pd.DataFrame(cov.values / np.outer(sd, sd), index=R.columns, columns=R.columns)
    return Inputs(mu=mu, cov=cov, corr=corr, hist_mean=hist, prior=prior, beta=beta, rf_annual=rf_ann,
                  window_start=R.index.min(), window_end=R.index.max(), n_obs=len(R),
                  lw_shrinkage=float(lw.shrinkage_), dropped=dropped)

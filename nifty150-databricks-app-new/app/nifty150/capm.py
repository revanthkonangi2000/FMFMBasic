"""CAPM and the Security Market Line (PRD section 5).

R(i) - R(f) = alpha(i) + beta(i) [R(m) - R(f)] + e(i), estimated on daily excess returns with
Newey-West (HAC) standard errors. Alpha is annualised x252.

Two expected returns are reported:
* capm_er_sample   = rf + beta * realised market excess return  -> the SAMPLE SML; a stock above
                     it has a positive historical Jensen alpha relative to the CAPM fit.
* capm_er_assumed  = rf + beta * assumed MRP (config)           -> the model-implied prior used
                     by the pre-declared expected-return estimator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import ModelConfig


def ols_hac(y: pd.Series, X: pd.DataFrame, lags: int):
    Xc = sm.add_constant(X, has_constant="add")
    return sm.OLS(y, Xc, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def run_capm(stock_rets: pd.DataFrame, mkt: pd.Series, rf_daily: pd.Series, cfg: ModelConfig,
             market_label: str, rf_label: str) -> pd.DataFrame:
    D = cfg.days_per_year
    mx = (mkt - rf_daily).rename("MKT_RF")
    rf_ann = (1 + rf_daily.mean()) ** D - 1
    mrp_realised = mx.mean() * D
    rows = []
    for t in stock_rets.columns:
        y = (stock_rets[t] - rf_daily).rename("y")
        df = pd.concat([y, mx], axis=1).dropna()
        if len(df) < 60:
            continue
        m = ols_hac(df["y"], df[["MKT_RF"]], lags=5)
        ci = m.conf_int(alpha=0.05)
        beta = m.params["MKT_RF"]
        realised = stock_rets[t].loc[df.index].mean() * D
        rows.append({
            "nse_symbol": t, "n_obs": int(m.nobs),
            "beta": beta, "beta_se": m.bse["MKT_RF"], "beta_p": m.pvalues["MKT_RF"],
            "beta_ci_low": ci.loc["MKT_RF", 0], "beta_ci_high": ci.loc["MKT_RF", 1],
            "alpha_ann": m.params["const"] * D, "alpha_t": m.tvalues["const"], "alpha_p": m.pvalues["const"],
            "alpha_ci_low_ann": ci.loc["const", 0] * D, "alpha_ci_high_ann": ci.loc["const", 1] * D,
            "r_squared": m.rsquared,
            "realised_mean_return_ann": realised,
            "capm_er_sample": rf_ann + beta * mrp_realised,
            "capm_er_assumed": rf_ann + beta * cfg.mrp_annual_assumption,
            "above_sample_sml": realised > rf_ann + beta * mrp_realised,
            "market_proxy": market_label, "rf_source": rf_label,
            "rf_annual": rf_ann, "mrp_realised_ann": mrp_realised, "mrp_assumed_ann": cfg.mrp_annual_assumption,
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["beta_band"] = pd.cut(out.beta, [-np.inf, 0, 0.9, 1.1, np.inf],
                                  labels=["negative", "below 1", "about 1", "above 1"]).astype(str)
    return out


def sml_line(capm: pd.DataFrame) -> pd.DataFrame:
    if not len(capm):
        return pd.DataFrame(columns=["beta", "sml_sample", "sml_assumed"])
    rf, mrp_s, mrp_a = capm.rf_annual.iloc[0], capm.mrp_realised_ann.iloc[0], capm.mrp_assumed_ann.iloc[0]
    b = np.linspace(min(0, capm.beta.min()) - 0.1, capm.beta.max() + 0.1, 30)
    return pd.DataFrame({"beta": b, "sml_sample": rf + b * mrp_s, "sml_assumed": rf + b * mrp_a})


def beta_alpha(port_rets: pd.Series, mkt: pd.Series, rf_daily: pd.Series, cfg: ModelConfig) -> dict:
    df = pd.concat([(port_rets - rf_daily).rename("y"), (mkt - rf_daily).rename("x")], axis=1).dropna()
    if len(df) < 30:
        return {"beta": np.nan, "jensen_alpha_ann": np.nan, "alpha_p": np.nan}
    m = ols_hac(df["y"], df[["x"]], lags=5)
    return {"beta": m.params["x"], "jensen_alpha_ann": m.params["const"] * cfg.days_per_year,
            "alpha_p": m.pvalues["const"]}

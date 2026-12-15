"""Time-series lab (PRD 4.1, 4.4, 7.3): returns, risk, stationarity, correlation, clusters."""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from .config import ModelConfig
from .quality import simple_returns


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1))


def monthly_returns(prices: pd.DataFrame, drop_partial_last: bool = True) -> pd.DataFrame:
    """Month-end simple returns from the last real close in each calendar month. The final
    month is dropped when the window ends before that month's last business day."""
    me = prices.groupby(prices.index.to_period("M")).last()
    out = me / me.shift(1) - 1.0
    if drop_partial_last and len(prices):
        last = prices.index.max()
        month_end_bday = (last + pd.offsets.BMonthEnd(0)).normalize()
        if last.normalize() < month_end_bday:
            out = out.iloc[:-1]
    return out


def drawdown(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1.0


def summary_stats(rets: pd.DataFrame, cfg: ModelConfig) -> pd.DataFrame:
    rows = []
    for t in rets.columns:
        r = rets[t].dropna()
        if len(r) < 20:
            continue
        nav = (1 + r).cumprod()
        rows.append({
            "nse_symbol": t, "n_returns": len(r),
            "ann_mean_return": r.mean() * cfg.days_per_year,
            "ann_volatility": r.std() * np.sqrt(cfg.days_per_year),
            "cumulative_return": nav.iloc[-1] - 1,
            "max_drawdown": drawdown(nav).min(),
            "skewness": r.skew(), "excess_kurtosis": r.kurt(),
            "worst_day": r.min(), "best_day": r.max(),
        })
    return pd.DataFrame(rows)


def stationarity_tests(prices: pd.DataFrame, rets: pd.DataFrame) -> pd.DataFrame:
    """ADF / KPSS on log price and returns; Ljung-Box on returns; ARCH-LM on returns."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from statsmodels.tsa.stattools import adfuller, kpss

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in prices.columns:
            lp = np.log(prices[t].dropna())
            r = rets[t].dropna()
            if len(r) < 100:
                continue
            row = {"nse_symbol": t}
            try:
                row["adf_p_logprice"] = adfuller(lp, autolag="AIC")[1]
                row["adf_p_returns"] = adfuller(r, autolag="AIC")[1]
                row["kpss_p_logprice"] = kpss(lp, regression="c", nlags="auto")[1]
                row["kpss_p_returns"] = kpss(r, regression="c", nlags="auto")[1]
                row["ljungbox_p_returns_lag10"] = float(acorr_ljungbox(r, lags=[10])["lb_pvalue"].iloc[0])
                row["ljungbox_p_sq_returns_lag10"] = float(acorr_ljungbox(r ** 2, lags=[10])["lb_pvalue"].iloc[0])
                row["arch_lm_p"] = het_arch(r - r.mean(), nlags=5)[1]
            except Exception as e:  # pragma: no cover - reported, not hidden
                row["error"] = str(e)[:200]
            row["price_unit_root_not_rejected"] = row.get("adf_p_logprice", 0) > 0.05
            row["returns_stationary_adf"] = row.get("adf_p_returns", 1) < 0.05
            row["volatility_clustering"] = row.get("arch_lm_p", 1) < 0.05
            rows.append(row)
    return pd.DataFrame(rows)


def rolling_volatility(rets: pd.DataFrame, cfg: ModelConfig, window: int = 63) -> pd.DataFrame:
    return rets.rolling(window, min_periods=window).std() * np.sqrt(cfg.days_per_year)


def correlation(rets: pd.DataFrame, min_periods: int = 252) -> pd.DataFrame:
    """Pearson correlation on exact-date aligned daily returns (pairwise complete obs)."""
    return rets.corr(method="pearson", min_periods=min_periods)


def clusters(corr: pd.DataFrame, cfg: ModelConfig) -> Tuple[pd.DataFrame, List[str]]:
    """Average-linkage hierarchical clustering on distance 1 - rho; cut where the average
    within-cluster correlation is about cfg.cluster_corr_level."""
    c = corr.dropna(how="all").dropna(axis=1, how="all")
    c = c.loc[c.index.intersection(c.columns), c.index.intersection(c.columns)].fillna(0.0)
    if len(c) < 2:
        return pd.DataFrame({"nse_symbol": list(c.index), "cluster_id": 1, "order": range(len(c))}), list(c.index)
    d = (1 - c.values).clip(min=0)
    np.fill_diagonal(d, 0)
    Z = linkage(squareform(d, checks=False), method="average")
    lab = fcluster(Z, t=1 - cfg.cluster_corr_level, criterion="distance")
    order = [c.index[i] for i in leaves_list(Z)]
    df = pd.DataFrame({"nse_symbol": c.index, "cluster_id": lab})
    df["order"] = df["nse_symbol"].map({t: i for i, t in enumerate(order)})
    df["cluster_size"] = df.groupby("cluster_id")["nse_symbol"].transform("size")
    return df.sort_values("order"), order


def corr_long(corr: pd.DataFrame) -> pd.DataFrame:
    c = corr.copy()
    c.index.name, c.columns.name = "sym_a", "sym_b"
    out = c.stack().rename("rho").reset_index()
    return out


def high_pairs(corr: pd.DataFrame, threshold: float) -> pd.DataFrame:
    cl = corr_long(corr)
    cl = cl[(cl.sym_a < cl.sym_b) & (cl.rho.abs() >= threshold)]
    return cl.sort_values("rho", ascending=False).reset_index(drop=True)


def top_pairs(corr: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    cl = corr_long(corr)
    cl = cl[cl.sym_a < cl.sym_b]
    return cl.reindex(cl.rho.abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)


def rolling_pair_corr(rets: pd.DataFrame, pairs: pd.DataFrame, windows) -> pd.DataFrame:
    out = []
    for p in pairs.itertuples():
        for w in windows:
            s = rets[p.sym_a].rolling(w, min_periods=w).corr(rets[p.sym_b]).dropna()
            out.append(pd.DataFrame({"trade_date": s.index, "pair": f"{p.sym_a} / {p.sym_b}",
                                     "window": w, "rho": s.values}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["trade_date", "pair", "window", "rho"])


def run_lab(prices: pd.DataFrame, cfg: ModelConfig) -> Dict[str, pd.DataFrame]:
    rets = simple_returns(prices)
    corr = correlation(rets)
    cl, order = clusters(corr, cfg)
    hp = high_pairs(corr, cfg.corr_threshold)
    pairs = pd.concat([hp, top_pairs(corr, 10)]).drop_duplicates(["sym_a", "sym_b"]).head(25)
    nav = (1 + rets.fillna(0)).cumprod()
    nav = nav.where(prices.notna())
    roll = rolling_volatility(rets, cfg)
    dd = nav.apply(lambda s: drawdown(s.dropna())).reindex(nav.index)

    def long(df, name):
        d = df.copy()
        d.index.name, d.columns.name = "trade_date", "nse_symbol"
        return d.stack().dropna().rename(name).reset_index()

    daily = long(rets, "simple_return")
    daily = daily.merge(long(log_returns(prices), "log_return"), on=["trade_date", "nse_symbol"], how="left")
    ts = long(nav, "cumulative_index").merge(long(roll, "rolling_vol_63d"), on=["trade_date", "nse_symbol"], how="left") \
        .merge(long(dd, "drawdown"), on=["trade_date", "nse_symbol"], how="left")
    cmat = corr_long(corr)
    return {
        "returns_daily": daily,
        "ts_paths": ts,
        "ts_stats": summary_stats(rets, cfg),
        "stationarity_tests": stationarity_tests(prices, rets),
        "corr_matrix": cmat,
        "corr_high_pairs": hp,
        "clusters": cl,
        "rolling_corr": rolling_pair_corr(rets, pairs, cfg.rolling_corr_windows),
    }

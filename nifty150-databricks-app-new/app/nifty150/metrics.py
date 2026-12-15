"""Performance metrics (PRD 9.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def perf(nav: pd.Series, rf_daily: pd.Series, D: int = 252) -> dict:
    nav = nav.dropna()
    if len(nav) < 3:
        return {}
    r = nav / nav.shift(1) - 1
    r = r.dropna()
    rf = rf_daily.reindex(r.index).fillna(0)
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(D)
    ex = r - rf
    sharpe = ex.mean() * D / vol if vol > 0 else np.nan
    dn = ex.clip(upper=0)
    dd_dev = np.sqrt((dn ** 2).mean()) * np.sqrt(D)
    sortino = ex.mean() * D / dd_dev if dd_dev > 0 else np.nan
    dd = nav / nav.cummax() - 1
    mdd = dd.min()
    trough = dd.idxmin()
    peak = nav.loc[:trough].idxmax()
    rec = nav.loc[trough:]
    recovered = rec[rec >= nav.loc[peak]]
    return {"start": nav.index[0], "end": nav.index[-1], "years": years,
            "total_return": nav.iloc[-1] / nav.iloc[0] - 1, "cagr": cagr, "ann_volatility": vol,
            "sharpe": sharpe, "sortino": sortino, "max_drawdown": mdd,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "drawdown_peak": peak, "drawdown_trough": trough,
            "drawdown_recovery": recovered.index[0] if len(recovered) else pd.NaT,
            "drawdown_days": ((recovered.index[0] if len(recovered) else nav.index[-1]) - peak).days}

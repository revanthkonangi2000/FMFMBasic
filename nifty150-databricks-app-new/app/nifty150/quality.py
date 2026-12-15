"""Per-ticker data-quality audit (PRD 4.3, A.1, A.3).

Diagnostics only: nothing here shifts, fills or re-dates a series.

* coverage        - observation count, first/last valid date, leading / trailing / internal gaps
* listing check   - observations before the official first-trading date (needs universe master)
* row-paste flag  - series that start on the first common date, have no internal gaps but stop
                    before the last session: the signature of arrays pasted by row position
* lead/lag check  - rolling correlation with a robust cross-sectional reference at lags -k..+k;
                    a series whose returns line up better with the reference shifted by one or
                    more sessions is flagged LAG_SHIFT_DETECTED
* jumps           - |daily return| above threshold with no verified corporate action
* forecast audit  - non-positive prices, jump at the observed/forecast boundary, volatility ratio
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import ModelConfig


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """r(t) = P(t)/P(t-1) - 1 using only consecutive real observations (no filling)."""
    return prices / prices.shift(1) - 1.0


def ticker_audit(obs: pd.DataFrame, cfg: ModelConfig, master: Optional[pd.DataFrame] = None,
                 corporate_actions: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    dates = obs.index
    first_date, last_date = dates.min(), dates.max()
    rets = simple_returns(obs)
    ca_dates: Dict[str, set] = {}
    if corporate_actions is not None and len(corporate_actions):
        for sym, g in corporate_actions.groupby("nse_symbol"):
            ca_dates[sym] = set(pd.to_datetime(g["ex_date"]).dt.normalize())
    listing = {}
    if master is not None and len(master) and "first_trading_date" in master:
        listing = master.set_index("nse_symbol")["first_trading_date"].dropna().to_dict()

    rows = []
    for t in obs.columns:
        s = obs[t]
        valid = s.dropna()
        n = int(valid.size)
        fv = valid.index.min() if n else pd.NaT
        lv = valid.index.max() if n else pd.NaT
        lead_miss = int(s.loc[:fv].isna().sum()) if n else len(s)
        trail_miss = int(s.loc[lv:].isna().sum()) if n else 0
        internal = int(s.loc[fv:lv].isna().sum()) if n else 0
        r = rets[t]
        jumps = r[r.abs() > cfg.jump_threshold].dropna()
        unexplained = [d for d in jumps.index if d.normalize() not in ca_dates.get(t, set())]
        lst = pd.Timestamp(listing[t]) if t in listing else pd.NaT
        pre_listing = int(valid.loc[:lst - pd.Timedelta(days=1)].size) if pd.notna(lst) else None
        row_paste = bool(n and fv == first_date and lv < last_date and internal == 0)
        rows.append({
            "nse_symbol": t,
            "n_obs": n,
            "n_calendar": int(len(s)),
            "first_valid_date": fv,
            "last_valid_date": lv,
            "leading_missing": lead_miss,
            "trailing_missing": trail_miss,
            "internal_missing": internal,
            "value_on_first_date": float(s.iloc[0]) if pd.notna(s.iloc[0]) else np.nan,
            "has_price_on_last_date": bool(pd.notna(s.iloc[-1])),
            "nonpositive_prices": int((valid <= 0).sum()),
            "max_abs_daily_return": float(r.abs().max()) if r.notna().any() else np.nan,
            "n_jumps": int(len(jumps)),
            "n_unexplained_jumps": int(len(unexplained)),
            "jump_dates": ", ".join(str(d.date()) for d in unexplained[:5]),
            "first_trading_date": lst,
            "pre_listing_obs": pre_listing,
            "row_position_paste_suspected": row_paste,
        })
    return pd.DataFrame(rows)


def lag_diagnostic(obs: pd.DataFrame, cfg: ModelConfig) -> pd.DataFrame:
    """Rolling lead/lag alignment diagnostic against a robust reference.

    Reference = cross-sectional median daily return of all series that are complete over the
    observed window (median is robust to a minority of shifted series). For each ticker and
    each rolling window of its *own* valid observations, the correlation with the reference at
    lag 0 is compared with lags -k..+k. The worst window is reported.
    """
    rets = simple_returns(obs)
    complete = [c for c in obs.columns if obs[c].notna().all()]
    ref = rets[complete].median(axis=1) if complete else rets.median(axis=1)
    lags = [k for k in range(-cfg.lag_max, cfg.lag_max + 1) if k != 0]
    shifted = {k: ref.shift(k) for k in lags}
    rows = []
    for t in obs.columns:
        r = rets[t].dropna()
        worst = dict(best_lag=0, corr_lag0=np.nan, corr_best=np.nan, improvement=0.0,
                     window_start=pd.NaT, window_end=pd.NaT)
        full_c0 = r.corr(ref.loc[r.index]) if len(r) > 20 else np.nan
        n_windows = n_flag = 0
        if len(r) >= cfg.lag_window:
            for st in range(0, len(r) - cfg.lag_window + 1, cfg.lag_step):
                idx = r.index[st:st + cfg.lag_window]
                rv = r.loc[idx]
                c0 = rv.corr(ref.loc[idx])
                cs = {k: rv.corr(shifted[k].loc[idx]) for k in lags}
                k_best = max(cs, key=lambda k: -9 if np.isnan(cs[k]) else cs[k])
                imp = (cs[k_best] - c0) if not np.isnan(c0) else np.nan
                n_windows += 1
                if not np.isnan(imp) and imp > cfg.lag_improvement_threshold:
                    n_flag += 1
                if not np.isnan(imp) and imp > worst["improvement"]:
                    worst = dict(best_lag=k_best, corr_lag0=c0, corr_best=cs[k_best], improvement=imp,
                                 window_start=idx[0], window_end=idx[-1])
        rows.append({"nse_symbol": t, "full_sample_corr_lag0": full_c0, "n_windows": n_windows,
                     "n_windows_flagged": n_flag, **{f"worst_{k}": v for k, v in worst.items()},
                     "lag_shift_detected": n_flag > 0})
    out = pd.DataFrame(rows)
    out["reference"] = f"median of {len(complete)} complete series"
    return out


def forecast_audit(obs: pd.DataFrame, fc: pd.DataFrame, cfg: ModelConfig) -> pd.DataFrame:
    rows = []
    hist_r = simple_returns(obs)
    fc_r = simple_returns(fc)
    for t in fc.columns:
        f = fc[t].dropna()
        o = obs[t].dropna() if t in obs else pd.Series(dtype=float)
        last_obs = float(o.iloc[-1]) if len(o) else np.nan
        last_obs_date = o.index[-1] if len(o) else pd.NaT
        first_fc = float(f.iloc[0]) if len(f) else np.nan
        jump = first_fc / last_obs - 1 if last_obs and not np.isnan(last_obs) and len(f) else np.nan
        hv = hist_r[t].std() * np.sqrt(cfg.days_per_year) if t in hist_r else np.nan
        fv = fc_r[t].std() * np.sqrt(cfg.days_per_year)
        nonpos = int((f <= 0).sum())
        flags = []
        if nonpos:
            flags.append("NONPOSITIVE_FORECAST_PRICE")
        if not np.isnan(jump) and abs(jump) > cfg.forecast_boundary_jump_threshold:
            flags.append("BOUNDARY_JUMP")
        if hv and not np.isnan(hv) and fv / hv < 0.25:
            flags.append("SMOOTHED_PATH_LOW_VOL")
        if len(f) < len(fc):
            flags.append("FORECAST_GAPS")
        rows.append({"nse_symbol": t, "n_forecast": int(len(f)), "last_observed_close": last_obs,
                     "last_observed_date": last_obs_date, "first_forecast_close": first_fc,
                     "boundary_jump": jump, "forecast_6m_return": (f.iloc[-1] / f.iloc[0] - 1) if len(f) > 1 and f.iloc[0] > 0 else np.nan,
                     "ann_vol_hist": hv, "ann_vol_forecast": fv,
                     "vol_ratio": fv / hv if hv else np.nan, "nonpositive_forecast": nonpos,
                     "forecast_flags": ",".join(flags), "forecast_usable": nonpos == 0 and len(f) == len(fc)})
    return pd.DataFrame(rows)


def exclusion_table(audit: pd.DataFrame, lag: pd.DataFrame, cfg: ModelConfig,
                    master: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Combine checks into per-ticker reasons. research_eligible = no reason at all."""
    a = audit.merge(lag[["nse_symbol", "lag_shift_detected", "worst_best_lag", "worst_improvement"]],
                    on="nse_symbol", how="left")
    mapped = set(master["nse_symbol"]) if master is not None and len(master) else set()
    reasons_col: List[str] = []
    for r in a.itertuples():
        reasons = []
        if r.row_position_paste_suspected:
            reasons.append("ROW_POSITION_PASTE_SUSPECTED")
        if r.trailing_missing > 0 and not r.row_position_paste_suspected:
            reasons.append("TRAILING_GAP_SHIFT_SUSPECTED")
        if r.internal_missing > 0:
            reasons.append("INTERNAL_GAPS")
        if r.pre_listing_obs is not None and not pd.isna(r.pre_listing_obs) and r.pre_listing_obs > 0:
            reasons.append("PRE_LISTING_VALUES")
        if bool(r.lag_shift_detected):
            reasons.append("LAG_SHIFT_DETECTED")
        if r.n_unexplained_jumps > 0:
            reasons.append("UNEXPLAINED_JUMP")
        if r.nonpositive_prices > 0:
            reasons.append("NONPOSITIVE_PRICE")
        if r.n_obs < cfg.min_history_days:
            reasons.append("INSUFFICIENT_HISTORY")
        if not r.has_price_on_last_date:
            reasons.append("NO_PRICE_ON_AS_OF_DATE")
        if mapped and r.nse_symbol not in mapped:
            reasons.append("NOT_IN_UNIVERSE_MASTER")
        reasons_col.append(",".join(reasons))
    a["exclusion_reasons"] = reasons_col
    a["research_eligible"] = a["exclusion_reasons"].eq("")
    return a

"""Walk-forward backtest (PRD 9.1) and the forecast-period hold-out test.

Walk-forward
    * 36-month warm-up, then an EXPANDING estimation window
    * signal on the last observed session of each calendar quarter; only data <= signal date
    * same eligibility -> correlation-aware selection (<= 20) -> single max-Sharpe weights
    * execution at the NEXT session's close (never at the signal close)
    * whole shares from the portfolio capital base (NAV incl. cash), costs in bps of traded value
    * hold to the next rebalance; cash accrues rf
Universe caveat: today's constituents and full-sample quality screens are applied to the past
-> survivorship / look-ahead bias, labelled in every output.

Forecast test
    The final portfolio decided at the as-of date is bought at the first forecast session and
    held through the 6-month forecast block. Forecast prices are model output, not realised
    prices; volatility on a smoothed path is not a risk estimate.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import capm as capm_mod
from .config import ModelConfig
from .metrics import perf
from .portfolio import build_portfolio
from .quality import simple_returns
from .timeseries import clusters, correlation

BIAS_NOTE = ("Universe = current constituents passing full-sample data checks: survivorship and "
             "look-ahead bias are present. Price-return only unless corporate actions were supplied.")


def rebalance_dates(idx: pd.DatetimeIndex, warmup_months: int):
    start = idx.min() + pd.DateOffset(months=warmup_months)
    q = pd.Series(idx, index=idx).groupby(idx.to_period("Q")).max()
    sig = [d for d in q.values if pd.Timestamp(d) >= start - pd.Timedelta(days=1)]
    out = []
    for d in sig:
        pos = idx.get_loc(pd.Timestamp(d))
        if pos + 1 < len(idx):
            out.append((pd.Timestamp(d), idx[pos + 1]))
    return out


def _cost_bps(sym, master, cfg):
    if master is None:
        return cfg.cost_bps.get("UNMAPPED", 25.0)
    seg = master.set_index("nse_symbol")["segment"].get(sym)
    return cfg.cost_bps.get(seg or "UNMAPPED", cfg.cost_bps.get("UNMAPPED", 25.0))


def walk_forward(prices: pd.DataFrame, mkt: pd.Series, rf_daily: pd.Series, cfg: ModelConfig,
                 master: Optional[pd.DataFrame] = None, data_status: str = "") -> Dict[str, pd.DataFrame]:
    idx = prices.index
    rets = simple_returns(prices)
    capital = cfg.backtest_capital_inr
    shares = pd.Series(0, index=prices.columns, dtype=float)
    cash = capital
    nav_rows, reb_rows, hold_rows = [], [], []
    schedule = rebalance_dates(idx, cfg.warmup_months)
    if not schedule:
        return {"backtest_nav": pd.DataFrame(), "backtest_rebalances": pd.DataFrame(),
                "backtest_holdings": pd.DataFrame()}
    exec_map = {e: s for s, e in schedule}
    first_exec = schedule[0][1]
    last_px = prices.iloc[0].copy()
    for d in idx[idx >= first_exec]:
        px_today = prices.loc[d]
        last_px = px_today.combine_first(last_px)      # valuation only: mark-to-last for gaps
        if cfg.cash_earns_rf:
            cash *= 1 + float(rf_daily.get(d, 0.0))
        if d in exec_map:
            sig = exec_map[d]
            hist_p = prices.loc[:sig]
            elig = [c for c in hist_p.columns if hist_p[c].notna().sum() >= cfg.min_history_days
                    and pd.notna(hist_p[c].iloc[-1]) and pd.notna(px_today[c])]
            r_hist = rets.loc[:sig, elig]
            corr = correlation(r_hist)
            cl, _ = clusters(corr, cfg)
            nav_before = float((shares * last_px).sum() + cash)
            run = build_portfolio(r_hist, hist_p[elig].iloc[-1], mkt.loc[:sig], rf_daily.loc[:sig], cfg,
                                  dict(zip(cl.nse_symbol, cl.cluster_id)), master, amount=nav_before,
                                  with_frontier=False, with_sensitivity=False)
            if run.status != "OPTIMAL":
                reb_rows.append({"signal_date": sig, "exec_date": d, "status": run.status,
                                 "note": "; ".join(run.messages)[:500], "n_eligible": len(elig)})
            else:
                w = run.opt.weights[run.opt.weights > 0]
                tgt = np.floor(nav_before * w / px_today[w.index]).reindex(prices.columns).fillna(0)
                trade = tgt - shares
                traded_val = (trade.abs() * last_px).fillna(0)
                cost = float(sum(traded_val[s] * _cost_bps(s, master, cfg) / 1e4 for s in traded_val.index if traded_val[s] > 0))
                cash = cash - float((trade * last_px).fillna(0).sum()) - cost
                # keep cash non-negative after costs by trimming the largest position if needed
                while cash < 0:
                    big = (tgt * last_px).idxmax()
                    tgt[big] -= 1; cash += float(last_px[big]) * (1 - _cost_bps(big, master, cfg) / 1e4)
                shares = tgt
                reb_rows.append({"signal_date": sig, "exec_date": d, "status": "OPTIMAL", "n_eligible": len(elig),
                                 "n_holdings": int((shares > 0).sum()), "turnover_one_way": float(traded_val.sum() / 2 / nav_before),
                                 "cost_inr": cost, "nav_before": nav_before, "est_sharpe": run.opt.sharpe,
                                 "holdings": ",".join(w.index), "note": "; ".join(run.messages)[:500]})
                for s in w.index:
                    hold_rows.append({"signal_date": sig, "exec_date": d, "nse_symbol": s, "target_weight": float(w[s]),
                                      "shares": float(shares[s]), "exec_price": float(px_today[s])})
        nav = float((shares * last_px).sum() + cash)
        nav_rows.append({"trade_date": d, "nav": nav, "cash": cash, "n_positions": int((shares > 0).sum())})
    nav = pd.DataFrame(nav_rows)
    nav["data_status"] = data_status
    nav["bias_note"] = BIAS_NOTE
    return {"backtest_nav": nav, "backtest_rebalances": pd.DataFrame(reb_rows), "backtest_holdings": pd.DataFrame(hold_rows)}


def compare(nav: pd.DataFrame, bench: pd.DataFrame, proxy_nav: pd.Series, mkt: pd.Series,
            rf_daily: pd.Series, cfg: ModelConfig, rebal: pd.DataFrame, holdings: pd.DataFrame,
            master: Optional[pd.DataFrame], return_type: str) -> pd.DataFrame:
    rows = []
    if not len(nav):
        return pd.DataFrame()
    p = nav.set_index("trade_date")["nav"]
    series = {"Portfolio (walk-forward)": p}
    for c in bench.columns:
        s = bench[c].reindex(p.index).dropna()
        if len(s) > 10:
            series[c] = s
    series["PROXY equal-weight eligible universe (price return)"] = proxy_nav.reindex(p.index)
    for name, s in series.items():
        m = perf(s, rf_daily, cfg.days_per_year)
        r = s / s.shift(1) - 1
        m.update(capm_mod.beta_alpha(r, mkt, rf_daily, cfg))
        m["series"] = name
        m["return_type"] = return_type if name.startswith("Portfolio") or name.startswith("PROXY") else name.split()[-1]
        rows.append(m)
    out = pd.DataFrame(rows)
    ok = rebal[rebal.status == "OPTIMAL"] if len(rebal) else rebal
    if len(ok):
        yrs = max(out.loc[0, "years"], 1e-9)
        out.loc[0, "avg_turnover_per_rebalance"] = ok.turnover_one_way.mean()
        out.loc[0, "annual_turnover"] = ok.turnover_one_way.sum() / yrs
        out.loc[0, "total_costs_inr"] = ok.cost_inr.sum()
        out.loc[0, "avg_holdings"] = ok.n_holdings.mean()
    if len(holdings):
        out.loc[0, "avg_top_weight"] = holdings.groupby("signal_date").target_weight.max().mean()
        if master is not None:
            h = holdings.merge(master[["nse_symbol", "sector", "segment"]], on="nse_symbol", how="left")
            out.loc[0, "avg_max_sector_weight"] = h.groupby(["signal_date", "sector"]).target_weight.sum() \
                .groupby("signal_date").max().mean()
    return out


def equal_weight_proxy(prices: pd.DataFrame, start) -> pd.Series:
    r = simple_returns(prices).loc[start:]
    ew = r.mean(axis=1, skipna=True).fillna(0)
    ew.iloc[0] = 0
    return (1 + ew).cumprod()


def forecast_test(holdings: pd.DataFrame, amount: float, fc: pd.DataFrame, fq: pd.DataFrame,
                  rf_daily_fc: pd.Series, cfg: ModelConfig, master=None) -> Dict[str, pd.DataFrame]:
    if fc is None or not len(fc) or holdings is None or not len(holdings):
        return {"forecast_nav": pd.DataFrame(), "forecast_metrics": pd.DataFrame()}
    syms = holdings.nse_symbol.tolist()
    bad = fq[fq.nse_symbol.isin(syms) & ~fq.forecast_usable].nse_symbol.tolist() if len(fq) else []
    w = holdings.set_index("nse_symbol")["target_weight"]
    exec_px = fc.iloc[0][syms]
    sh = np.floor(amount * w / exec_px)
    cost = float(sum(sh[s] * exec_px[s] * _cost_bps(s, master, cfg) / 1e4 for s in syms))
    cash0 = amount - float((sh * exec_px).sum()) - cost
    val = (fc[syms] * sh).sum(axis=1) + cash0
    # equal-weight forecast universe for context (usable forecast series only)
    usable = fq.loc[fq.forecast_usable, "nse_symbol"].tolist() if len(fq) else list(fc.columns)
    ew = equal_weight_proxy(fc[usable], fc.index[0]) * amount
    nav = pd.DataFrame({"trade_date": fc.index, "portfolio_value": val.values, "ew_forecast_universe": ew.values})
    m = perf(val, rf_daily_fc, cfg.days_per_year)
    m2 = perf(ew, rf_daily_fc, cfg.days_per_year)
    status = "INVALID" if bad else "OK"
    note = ("Forecast prices are model output, not realised prices. Volatility/Sharpe on a smoothed path "
            "understate risk." + (f" Holdings with unusable forecasts: {bad}." if bad else ""))
    mets = pd.DataFrame([{**m, "series": "Final portfolio on forecast path", "status": status, "note": note,
                          "exec_date": fc.index[0], "costs_inr": cost},
                         {**m2, "series": "Equal-weight forecast universe", "status": "OK", "note": note}])
    return {"forecast_nav": nav, "forecast_metrics": mets}

"""Stage functions shared by the Databricks notebooks/Job, the local runner and the App.

Each stage takes DataFrames (as read from Delta) and returns {table_name: DataFrame}.
"""

from __future__ import annotations

import json
import platform
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional

import pandas as pd

from . import __version__, alignment, backtest, capm, companion, factors as factors_mod, timeseries
from .config import ModelConfig
from .ingest import IngestResult, ingest_wide_csv, wide
from .portfolio import build_portfolio
from .quality import simple_returns

Tables = Dict[str, pd.DataFrame]


# ----------------------------------------------------------------------------- stage 1
def stage_ingest(raw_csv, cfg: ModelConfig) -> (IngestResult, Tables):
    ing = ingest_wide_csv(raw_csv, observed_end=cfg.observed_end)
    return ing, {"raw_import_report": ing.report, "raw_prices_long": ing.prices_long,
                 "raw_quarantine": ing.quarantine}


# ----------------------------------------------------------------------------- stage 2
def stage_companion(frames: Dict[str, Optional[pd.DataFrame]], tickers, cfg: ModelConfig):
    master, i1 = companion.load_universe_master(frames.get("universe_master"), tickers)
    bench, i2 = companion.load_benchmarks(frames.get("benchmarks"))
    rf, i3 = companion.load_risk_free(frames.get("risk_free"))
    fac, i4 = companion.load_factors(frames.get("factors_monthly"), cfg.factor_units)
    ca, i5 = companion.load_corporate_actions(frames.get("corporate_actions"))
    issues = []
    for name, lst, df in [("universe_master", i1, master), ("benchmarks", i2, bench), ("risk_free", i3, rf),
                          ("factors_monthly", i4, fac), ("corporate_actions", i5, ca)]:
        issues.append({"dataset": name, "supplied": df is not None, "rows": 0 if df is None else len(df),
                       "issues": " | ".join(lst)})
    comp = {"universe_master": master, "benchmarks": bench, "risk_free": rf, "factors_monthly": fac,
            "corporate_actions": ca}
    out = {"companion_status": pd.DataFrame(issues)}
    for k, v in comp.items():
        if v is not None:
            vv = v.copy()
            if "month" in vv:
                vv["month"] = vv["month"].astype(str)
            out[k] = vv
    return comp, out


# ----------------------------------------------------------------------------- stage 3
def stage_gate(ing: IngestResult, cfg: ModelConfig, comp: dict, corrected: Optional[pd.DataFrame] = None):
    st = alignment.resolve(ing, cfg, comp.get("universe_master"), corrected, comp.get("corporate_actions"))
    adj, rtype = companion.adjust_for_corporate_actions(st.prices_obs, comp.get("corporate_actions"))
    st.prices_obs = adj
    status = st.status_frame(cfg, ing)
    status["return_type"] = rtype
    status["config_json"] = cfg.to_json()
    long_obs = _long(st.prices_obs, "close")
    long_obs["data_status"] = st.status
    long_fc = _long(st.prices_fc, "close")
    tq = st.tables["ticker_quality"].copy()
    if comp.get("universe_master") is not None:
        tq = tq.drop(columns=["first_trading_date"], errors="ignore").merge(
            comp["universe_master"][["nse_symbol", "company_name", "segment", "sector", "isin", "first_trading_date"]],
            on="nse_symbol", how="left")
    tq["analysis_eligible"] = tq.nse_symbol.isin(st.eligible)
    return st, {"dataset_status": status, "ticker_quality": tq, "lag_diagnostics": st.tables["lag_diagnostics"],
                "forecast_quality": st.tables["forecast_quality"], "prices_observed": long_obs,
                "prices_forecast": long_fc}


def _long(w: pd.DataFrame, name: str) -> pd.DataFrame:
    if w is None or w.shape[1] == 0:
        return pd.DataFrame(columns=["trade_date", "nse_symbol", name])
    d = w.copy()
    d.index.name, d.columns.name = "trade_date", "nse_symbol"
    return d.stack().dropna().rename(name).reset_index()


# ----------------------------------------------------------------------------- context
class Context:
    """Everything the model stages need, rebuilt from stored tables."""

    def __init__(self, status: pd.DataFrame, prices_observed: pd.DataFrame, prices_forecast: pd.DataFrame,
                 comp: dict, cfg: ModelConfig, forecast_quality: Optional[pd.DataFrame] = None,
                 clusters_tbl: Optional[pd.DataFrame] = None):
        self.cfg = cfg
        self.status_row = status.iloc[0].to_dict()
        self.data_status = self.status_row["status"]
        self.analysis_enabled = bool(self.status_row["analysis_enabled"])
        self.return_type = self.status_row.get("return_type", "PRICE")
        self.prices = wide(prices_observed.assign(block="OBSERVED")) if len(prices_observed) else pd.DataFrame()
        self.fc = wide(prices_forecast.assign(block="FORECAST")) if len(prices_forecast) else pd.DataFrame()
        self.comp = comp
        self.master = comp.get("universe_master")
        self.fq = forecast_quality if forecast_quality is not None else pd.DataFrame()
        if self.analysis_enabled and len(self.prices):
            self.rets = simple_returns(self.prices)
            self.rf_daily, self.rf_label = companion.risk_free_daily(comp.get("risk_free"), self.prices.index, cfg)
            self.mkt, self.mkt_label = companion.market_returns(comp.get("benchmarks"), self.rets, cfg, self.return_type)
            self.as_of = self.prices.index.max()
            self.cluster_map = dict(zip(clusters_tbl.nse_symbol, clusters_tbl.cluster_id)) if clusters_tbl is not None and len(clusters_tbl) else None

    def require(self):
        if not self.analysis_enabled:
            raise RuntimeError(f"Analysis disabled: dataset status {self.data_status}. {self.status_row.get('banner', '')}")


def context_from_tables(t: Tables, cfg: ModelConfig) -> Context:
    comp = {}
    for k in ("universe_master", "benchmarks", "risk_free", "factors_monthly", "corporate_actions"):
        df = t.get(k)
        if df is not None and len(df):
            df = df.copy()
            if k == "factors_monthly":
                df["month"] = pd.PeriodIndex(df["month"].astype(str), freq="M")
            for c in ("first_trading_date", "trade_date", "obs_date", "ex_date"):
                if c in df:
                    df[c] = pd.to_datetime(df[c])
            comp[k] = df
    return Context(t["dataset_status"], t["prices_observed"], t.get("prices_forecast", pd.DataFrame()), comp, cfg,
                   t.get("forecast_quality"), t.get("clusters"))


# ----------------------------------------------------------------------------- stage 4
def stage_timeseries(ctx: Context) -> Tables:
    ctx.require()
    out = timeseries.run_lab(ctx.prices, ctx.cfg)
    ctx.cluster_map = dict(zip(out["clusters"].nse_symbol, out["clusters"].cluster_id))
    for k in out:
        out[k]["data_status"] = ctx.data_status
    return out


# ----------------------------------------------------------------------------- stage 5
def stage_models(ctx: Context) -> Tables:
    ctx.require()
    cp = capm.run_capm(ctx.rets, ctx.mkt, ctx.rf_daily, ctx.cfg, ctx.mkt_label, ctx.rf_label)
    sml = capm.sml_line(cp)
    fr, note = factors_mod.run_factor_models(ctx.prices, ctx.comp.get("factors_monthly"), ctx.rf_daily, ctx.cfg)
    fstat = pd.DataFrame([{"note": note, "n_rows": len(fr)}])
    for d in (cp, sml, fr, fstat):
        d["data_status"] = ctx.data_status
    return {"capm_results": cp, "sml_line": sml, "factor_results": fr, "factor_status": fstat}


def factor_prior(ctx: Context, factor_results: Optional[pd.DataFrame]) -> Optional[pd.Series]:
    fac = ctx.comp.get("factors_monthly")
    if fac is None or factor_results is None or not len(factor_results) or "coef" not in factor_results:
        return None
    rf_ann = float((1 + ctx.rf_daily.mean()) ** ctx.cfg.days_per_year - 1)
    return factors_mod.factor_implied_returns(factor_results, fac, rf_ann, ctx.cfg)


# ----------------------------------------------------------------------------- stage 6
def stage_portfolio(ctx: Context, amount: Optional[float] = None, run_id: Optional[str] = None,
                    factor_results: Optional[pd.DataFrame] = None, source: str = "job") -> (Tables, object):
    ctx.require()
    cfg = ctx.cfg
    amount = float(cfg.investment_amount_inr if amount is None else amount)
    run_id = run_id or uuid.uuid4().hex[:12]
    if ctx.cluster_map is None:
        cl, _ = timeseries.clusters(timeseries.correlation(ctx.rets), cfg)
        ctx.cluster_map = dict(zip(cl.nse_symbol, cl.cluster_id))
    prices_asof = ctx.prices.iloc[-1]
    run = build_portfolio(ctx.rets, prices_asof, ctx.mkt, ctx.rf_daily, cfg, ctx.cluster_map, ctx.master,
                          factor_prior(ctx, factor_results), amount)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    o = run.opt
    summ = run.allocation_summary or {}
    run_row = {
        "run_id": run_id, "created_utc": now, "source": source, "status": run.status,
        "data_status": ctx.data_status, "return_type": ctx.return_type,
        "investment_amount_inr": amount, "as_of_price_date": ctx.as_of,
        "estimation_window_start": run.inputs.window_start if run.inputs else None,
        "estimation_window_end": run.inputs.window_end if run.inputs else None,
        "estimation_obs": run.inputs.n_obs if run.inputs else None,
        "covariance_estimator": f"Ledoit-Wolf (shrinkage {run.inputs.lw_shrinkage:.3f}), daily simple returns x{cfg.days_per_year}" if run.inputs else None,
        "expected_return_method": f"(1-{cfg.shrinkage_lambda})*historical + {cfg.shrinkage_lambda}*model prior (CAPM MRP {cfg.mrp_annual_assumption:.1%}{' + factor model' if factor_results is not None and len(factor_results) and 'coef' in factor_results else ''})",
        "market_proxy": ctx.mkt_label, "rf_source": ctx.rf_label,
        "rf_annual": run.inputs.rf_annual if run.inputs else None,
        "n_eligible": ctx.prices.shape[1], "n_selected": len(run.selected),
        "n_holdings": int(len(run.holdings)),
        "exp_return": o.exp_return if o else None, "volatility": o.volatility if o else None,
        "sharpe_est": o.sharpe if o else None, "solver_status": o.status if o else None,
        "solver_message": o.message if o else None,
        "constraint_residuals": json.dumps(o.residuals) if o else None,
        "estimated_spend_inr": summ.get("estimated_spend_inr"), "residual_cash_inr": summ.get("residual_cash_inr"),
        "min_budget_all_selected_inr": run.min_budget_for_all_names,
        "messages": " | ".join(run.messages), "config_json": cfg.to_json(), "config_hash": cfg.config_hash(),
        "engine_version": __version__, "python": platform.python_version(),
        "raw_file_sha256": ctx.status_row.get("raw_file_sha256"),
    }
    tables = {"portfolio_runs": pd.DataFrame([run_row])}
    for name, df in [("portfolio_holdings", run.holdings), ("selection_trace", run.selection_trace),
                     ("budget_trace", run.budget_trace), ("efficient_frontier", run.frontier),
                     ("sensitivity", run.sensitivity)]:
        d = df.copy() if df is not None else pd.DataFrame()
        d.insert(0, "run_id", run_id)
        tables[name] = d
    if o is not None and len(o.starts):
        st = o.starts.copy(); st.insert(0, "run_id", run_id); tables["solver_starts"] = st
    if run.inputs is not None:
        est = run.inputs.table(); est.insert(0, "run_id", run_id); tables["estimation_inputs"] = est
    return tables, run


# ----------------------------------------------------------------------------- stage 7
def stage_backtest(ctx: Context) -> Tables:
    ctx.require()
    cfg = ctx.cfg
    from .companion import benchmark_panel
    bt = backtest.walk_forward(ctx.prices, ctx.mkt, ctx.rf_daily, cfg, ctx.master, ctx.data_status)
    nav = bt["backtest_nav"]
    if not len(nav):
        return {**bt, "backtest_metrics": pd.DataFrame(), "backtest_benchmarks": pd.DataFrame()}
    start = nav.trade_date.min()
    bench, notes = benchmark_panel(ctx.comp.get("benchmarks"), ctx.prices.index, ctx.return_type)
    bench = bench.loc[start:]
    bench = bench / bench.iloc[0] * cfg.backtest_capital_inr if len(bench.columns) else bench
    proxy = backtest.equal_weight_proxy(ctx.prices, start) * cfg.backtest_capital_inr
    mets = backtest.compare(nav, bench, proxy, ctx.mkt, ctx.rf_daily, cfg, bt["backtest_rebalances"],
                            bt["backtest_holdings"], ctx.master, ctx.return_type)
    mets["data_status"] = ctx.data_status
    mets["benchmark_notes"] = " | ".join(notes)
    mets["bias_note"] = backtest.BIAS_NOTE
    bl = bench.copy(); bl["PROXY equal-weight eligible universe (price return)"] = proxy
    bl.index.name = "trade_date"
    bl = bl.reset_index().melt(id_vars="trade_date", var_name="series", value_name="value").dropna()
    # factor regression for the walk-forward portfolio (PRD 11.3: tables for portfolios)
    out = {**bt, "backtest_metrics": mets, "backtest_benchmarks": bl}
    fac = ctx.comp.get("factors_monthly")
    if fac is not None:
        p = nav.set_index("trade_date")["nav"]
        pm = p.groupby(p.index.to_period("M")).last().pct_change().dropna()
        fr, note = factors_mod.run_factor_models(ctx.prices.iloc[:, :0], fac, ctx.rf_daily, cfg,
                                                 extra_series={"PORTFOLIO_WALK_FORWARD": pm})
        out["portfolio_factor_results"] = fr
    return out


def stage_forecast_test(ctx: Context, holdings: pd.DataFrame, amount: float, run_id: str) -> Tables:
    if not len(ctx.fc) or holdings is None or not len(holdings):
        return {}
    rf_fc, _ = companion.risk_free_daily(ctx.comp.get("risk_free"), ctx.fc.index, ctx.cfg)
    out = backtest.forecast_test(holdings, amount, ctx.fc, ctx.fq, rf_fc, ctx.cfg, ctx.master)
    for k in out:
        out[k].insert(0, "run_id", run_id)
        out[k]["data_status"] = ctx.data_status
    return out


# ----------------------------------------------------------------------------- full run (local / single job)
def run_all(raw_csv, cfg: ModelConfig, companion_frames: Optional[dict] = None,
            corrected: Optional[pd.DataFrame] = None, log=print) -> Tables:
    cfg.validate()
    T: Tables = {}
    ing, t = stage_ingest(raw_csv, cfg); T.update(t)
    log(f"ingest: {len(ing.tickers)} tickers, observed {ing.observed_first} -> {ing.observed_last}, "
        f"forecast {ing.forecast_first} -> {ing.forecast_last}")
    comp, t = stage_companion(companion_frames or {}, ing.tickers, cfg); T.update(t)
    st, t = stage_gate(ing, cfg, comp, corrected); T.update(t)
    log(f"gate: {st.status} (analysis_enabled={st.analysis_enabled}, eligible={len(st.eligible)})")
    T["templates_universe_master"] = companion.templates(ing.tickers)["universe_master_template.csv"]
    if not st.analysis_enabled:
        return T
    ctx = context_from_tables(T, cfg)
    T.update(stage_timeseries(ctx)); log("timeseries: done")
    T.update(stage_models(ctx)); log("capm/factors: done")
    pt, run = stage_portfolio(ctx, factor_results=T.get("factor_results")); T.update(pt)
    log(f"portfolio: {run.status}, holdings={len(run.holdings)}")
    if run.status == "OPTIMAL":
        T.update(stage_forecast_test(ctx, run.holdings, cfg.investment_amount_inr, pt["portfolio_runs"].run_id.iloc[0]))
    T.update(stage_backtest(ctx)); log("backtest: done")
    return T

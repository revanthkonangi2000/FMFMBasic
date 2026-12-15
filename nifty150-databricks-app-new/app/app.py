"""NIFTY 150 universe - Databricks App (Streamlit).

Pages follow PRD v1.3 section 10: Dashboard, Universe, Data quality, Time-series lab, CAPM / SML,
Factor regression, Optimisation studio, Final portfolio, Backtesting, Reports.

Backends: NIFTY_STORE=sql (Databricks: Unity Catalog via the app's SQL warehouse) or
NIFTY_STORE=local (Parquet folder written by run_local.py).
"""

from __future__ import annotations

import io
import json
import os
import uuid

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nifty150 import ACADEMIC_DISCLAIMER, __version__, pipeline
from nifty150.config import ModelConfig
from nifty150.store import store_from_env

st.set_page_config(page_title="NIFTY 150 Portfolio Lab", layout="wide", page_icon="📈")

# --------------------------------------------------------------------------- palette (dataviz reference)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
STATUS = {"PASS": ("#0aac23", "✅"), "RESEARCH_OVERRIDE": ("#fbb315", "⚠️"), "BLOCKED": ("#dc3c3d", "⛔")}
DIVERGING = [[0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f59a9a"], [1, "#c5221f"]]

RUN_TABLES = ["portfolio_runs", "portfolio_holdings", "selection_trace", "budget_trace", "efficient_frontier",
              "sensitivity", "solver_starts", "estimation_inputs", "forecast_nav", "forecast_metrics"]


def style(fig: go.Figure, height=380, legend=True) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(size=12, color="#191919"), hovermode="closest", showlegend=legend,
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, title_text=""))
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10 if not legend else 60))
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.for_each_xaxis(lambda a: a.update(title_text="") if a.title.text in ("trade_date",) else None)
    fig.for_each_yaxis(lambda a: a.update(title_text="₹") if a.title.text in ("value",) else None)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def _wide_kw():
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 46) else {"use_container_width": True}


WIDE = _wide_kw()


def show_df(data, **kw):
    st.dataframe(data, hide_index=kw.pop("hide_index", True), **WIDE, **kw)


def show_chart(fig):
    st.plotly_chart(fig, **WIDE)


def fmt_inr(x) -> str:
    """Indian digit grouping: 12,34,567.89"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    neg = x < 0
    s = f"{abs(float(x)):.2f}"
    whole, frac = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return f"{'-' if neg else ''}₹{whole}.{frac}"


def inr_short(x) -> str:
    """Compact Indian units for metric tiles: ₹12.35 L (lakh), ₹1.20 Cr (crore)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    a = abs(float(x))
    if a >= 1e7:
        return f"₹{x / 1e7:,.2f} Cr"
    if a >= 1e5:
        return f"₹{x / 1e5:,.2f} L"
    return f"₹{x:,.0f}"


def pct(x, d=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


# --------------------------------------------------------------------------- data access
@st.cache_resource
def store():
    return store_from_env()


@st.cache_data(ttl=120, show_spinner=False)
def T(name: str) -> pd.DataFrame:
    try:
        return store().read(name)
    except Exception as e:  # table missing / permission
        st.session_state.setdefault("_read_errors", {})[name] = str(e)[:300]
        return pd.DataFrame()


def refresh():
    T.clear()
    context.clear()


def status_row() -> dict:
    s = T("dataset_status")
    return s.iloc[0].to_dict() if len(s) else {}


def base_config() -> ModelConfig:
    s = status_row()
    try:
        return ModelConfig.from_json(s["config_json"]) if s.get("config_json") else ModelConfig()
    except Exception:
        return ModelConfig()


@st.cache_resource(show_spinner="Loading prices and companion data…")
def context(cfg_json: str, stamp: str):
    cfg = ModelConfig.from_json(cfg_json)
    names = ["dataset_status", "prices_observed", "prices_forecast", "forecast_quality", "clusters",
             "universe_master", "benchmarks", "risk_free", "factors_monthly", "corporate_actions"]
    return pipeline.context_from_tables({n: T(n) for n in names}, cfg)


def banner():
    s = status_row()
    if not s:
        cat, sch = os.environ.get("NIFTY_CATALOG", "main"), os.environ.get("NIFTY_SCHEMA", "nifty150")
        st.error(f"No pipeline output found in `{cat}`.`{sch}`.")
        with st.expander("Connection check", expanded=True):
            st.markdown(f"- Store: `{os.environ.get('NIFTY_STORE', 'sql')}` · catalog `{cat}` · schema `{sch}` · "
                        f"warehouse `{os.environ.get('DATABRICKS_WAREHOUSE_ID', '(not set)')}`")
            try:
                s_ = store()
                ok = s_.exists("dataset_status")
                st.markdown(f"- Table `{cat}.{sch}.dataset_status` visible to the app: **{ok}**")
                if not ok:
                    st.markdown("- If the notebooks used a different catalog, set `NIFTY_CATALOG` in `app.yaml` and "
                                "**redeploy**. If the catalog is right, grant the app's service principal USE CATALOG, "
                                "USE SCHEMA and SELECT (see README).")
            except Exception as e:
                st.markdown("- The app could not query the catalog. Error:")
                st.code(str(e)[:1500])
        return False
    color, icon = STATUS.get(s["status"], ("#666", "ℹ️"))
    msg = f"{icon} **{s['status']}** - {s.get('banner', '')}"
    if s["status"] == "PASS":
        st.success(msg)
    elif s["status"] == "RESEARCH_OVERRIDE":
        st.warning(msg)
    else:
        st.error(msg)
    return bool(s.get("analysis_enabled"))


def need_analysis() -> bool:
    ok = banner()
    if not ok:
        st.info("This page is disabled until the date-alignment gate passes (PRD A.3). See **Data quality** for "
                "the evidence and **Dashboard → Data inputs** to upload a corrected long-format file.")
    return ok


def amount_input(key="amount"):
    default = float(st.session_state.get("amount_inr", base_config().investment_amount_inr))
    v = st.number_input("Investment amount (₹)", min_value=1.0, value=default, step=10000.0, format="%.2f", key=key,
                        help="Positive amount in Indian rupees. Stored with every model run.")
    st.session_state["amount_inr"] = v
    return v


def runs() -> pd.DataFrame:
    r = T("portfolio_runs")
    if len(r):
        r = r.sort_values("created_utc", ascending=False)
    return r


def pick_run(label="Model run"):
    r = runs()
    if not len(r):
        return None
    ids = r.run_id.tolist()
    default = st.session_state.get("latest_run_id")
    idx = ids.index(default) if default in ids else 0
    lab = {row.run_id: f"{row.run_id} · {row.source} · {str(row.created_utc)[:16]} · {fmt_inr(row.investment_amount_inr)} · {row.status}"
           for row in r.itertuples()}
    return st.selectbox(label, ids, index=idx, format_func=lambda i: lab[i])


def of_run(name, run_id):
    d = T(name)
    return d[d.run_id == run_id] if len(d) and "run_id" in d else pd.DataFrame()


# --------------------------------------------------------------------------- inputs / jobs
def upload_inputs():
    vol_root = f"/Volumes/{os.environ.get('NIFTY_CATALOG', 'main')}/{os.environ.get('NIFTY_SCHEMA', 'nifty150')}/{os.environ.get('NIFTY_VOLUME', 'raw')}"
    local = os.environ.get("NIFTY_STORE", "sql") == "local"
    in_dir = os.environ.get("NIFTY_LOCAL_INPUT", "./local_inputs")
    targets = {
        "Raw wide CSV (kept unchanged)": "Nifty50-50-50_Past5years - Sheet2.csv",
        "Universe master": "companion/universe_master.csv",
        "Benchmarks (TRI or PRICE)": "companion/benchmarks.csv",
        "Risk-free (% p.a.)": "companion/risk_free.csv",
        "Monthly factors": "companion/factors_monthly.csv",
        "Corporate actions": "companion/corporate_actions.csv",
        "Corrected long prices (trade_date, nse_symbol, close, source)": "corrected/corrected_prices_long.csv",
    }
    kind = st.selectbox("File type", list(targets))
    f = st.file_uploader("CSV file", type=["csv"], key="upl")
    if f is not None and st.button("Upload", type="secondary"):
        rel = targets[kind]
        data = f.getvalue()
        if local:
            p = os.path.join(in_dir, rel); os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            open(p, "wb").write(data)
            st.success(f"Saved to {p}")
        else:
            from databricks.sdk import WorkspaceClient
            WorkspaceClient().files.upload(f"{vol_root}/{rel}", io.BytesIO(data), overwrite=True)
            st.success(f"Uploaded to {vol_root}/{rel}")


def run_pipeline_controls():
    c1, c2, c3 = st.columns(3)
    policy = c1.selectbox("Alignment policy", ["strict", "research_override"],
                          index=0 if base_config().alignment_policy == "strict" else 1,
                          help="strict = PRD default: the raw wide CSV is blocked. research_override = explicit "
                               "opt-in; only series with no detected problem are analysed and every output is labelled UNVERIFIED.")
    fmkt = c2.selectbox("Factor MKT column is", ["unknown", "raw", "excess"],
                        help="Data-dictionary check (PRD 6.4): regressions stay blocked until declared")
    obs_end = c3.text_input("Last observed session", base_config().observed_end or "2026-12-02")
    if policy == "research_override":
        st.warning("Research override bypasses the PRD's hard block for the supplied matrix. Results are for exploration only.")
    if st.button("Run full pipeline", type="primary"):
        amt = st.session_state.get("amount_inr", 1_000_000.0)
        if os.environ.get("NIFTY_STORE", "sql") == "local":
            in_dir = os.environ.get("NIFTY_LOCAL_INPUT", "./local_inputs")
            raw = os.path.join(in_dir, "Nifty50-50-50_Past5years - Sheet2.csv")
            if not os.path.exists(raw):
                st.error(f"Raw CSV not found at {raw}"); return
            frames = {}
            for n in ("universe_master", "benchmarks", "risk_free", "factors_monthly", "corporate_actions"):
                p = os.path.join(in_dir, "companion", f"{n}.csv")
                if os.path.exists(p):
                    frames[n] = pd.read_csv(p)
            cp = os.path.join(in_dir, "corrected", "corrected_prices_long.csv")
            cfg = ModelConfig(alignment_policy=policy, factor_mkt_definition=fmkt, observed_end=obs_end or None,
                              investment_amount_inr=amt)
            with st.spinner("Running pipeline (about a minute)…"):
                tabs = pipeline.run_all(raw, cfg, frames, pd.read_csv(cp) if os.path.exists(cp) else None, log=lambda *_: None)
                s = store()
                for k, v in tabs.items():
                    s.write(k, v, "append" if k in RUN_TABLES else "overwrite")
            refresh(); st.success("Pipeline finished."); st.rerun()
        elif not os.environ.get("NIFTY_JOB_ID"):
            st.info("No pipeline Job is linked to this app. Run notebooks 01 to 05 in the workspace, then click "
                    "Refresh data. To enable this button, add a Job resource with key 'pipeline-job'.")
        else:
            from databricks.sdk import WorkspaceClient
            w = WorkspaceClient()
            r = w.jobs.run_now(job_id=int(os.environ["NIFTY_JOB_ID"]), job_parameters={
                "alignment_policy": policy, "factor_mkt_definition": fmkt, "observed_end": obs_end,
                "investment_amount_inr": str(amt)})
            st.success(f"Job run {r.run_id} started. Refresh this page when it finishes.")
    if st.button("Refresh data"):
        refresh(); st.rerun()


# =========================================================================== pages
def page_dashboard():
    st.title("NIFTY 150 universe · single optimised portfolio")
    st.caption("150-stock universe comprising NIFTY 50, NIFTY Midcap 50 and NIFTY Smallcap 50 constituents. " + ACADEMIC_DISCLAIMER)
    ok = banner()
    s = status_row()
    amount = amount_input("amount_dash")
    if s:
        po = T("raw_prices_long")
        n_obs = po[po.block == "OBSERVED"].trade_date.nunique() if len(po) else 0
        n_fc = po[po.block == "FORECAST"].trade_date.nunique() if len(po) else 0
        c = st.columns(4)
        c[0].metric("Observed sessions", f"{n_obs:,}")
        c[1].metric("Forecast sessions (hold-out)", f"{n_fc:,}")
        c[2].metric("Analysis-eligible series", f"{s['n_eligible']} / {s['n_tickers']}")
        c[3].metric("Return type", s.get("return_type", "PRICE"))
        st.caption(f"Observed {str(s['observed_first'])[:10]} → {str(s['observed_last'])[:10]} · forecast "
                   f"{str(s['forecast_first'])[:10]} → {str(s['forecast_last'])[:10]} · source: {s.get('source')}")
    r = runs()
    st.subheader("Latest portfolio run")
    if len(r):
        x = r.iloc[0]
        c = st.columns(6)
        c[0].metric("Run status", x.status)
        c[1].metric("Holdings", int(x.n_holdings) if pd.notna(x.n_holdings) else 0)
        c[2].metric("Expected return (est.)", pct(x.exp_return))
        c[3].metric("Volatility (est.)", pct(x.volatility))
        c[4].metric("Estimated spend", inr_short(x.estimated_spend_inr))
        c[5].metric("Residual cash", inr_short(x.residual_cash_inr))
        st.caption(f"Run {x.run_id} · amount {fmt_inr(x.investment_amount_inr)} · prices as of {str(x.as_of_price_date)[:10]} · "
                   f"data {x.data_status}. Entered amount for the next run: {fmt_inr(amount)}.")
    else:
        st.info("No portfolio run yet." + ("" if ok else " Runs are disabled while the dataset is blocked."))
    with st.expander("Data inputs and pipeline", expanded=not bool(s)):
        upload_inputs()
        st.divider()
        run_pipeline_controls()
    if s:
        with st.expander("Why is the dataset in this state?"):
            for reason in str(s.get("reasons", "")).split(" | "):
                st.markdown(f"- {reason}")


def page_universe():
    st.title("Universe")
    banner()
    tq = T("ticker_quality")
    um = T("universe_master")
    s = status_row()
    if not len(tq):
        st.info("Run the pipeline first."); return
    if not len(um):
        st.warning("Universe master not supplied: index membership, segment, sector, ISIN and listing dates are unknown. "
                   "The CSV's ticker column order is **not** used as a segment assignment (PRD 2.1).")
        tmpl = T("templates_universe_master")
        if len(tmpl):
            st.download_button("Download universe-master template (150 symbols)", tmpl.to_csv(index=False),
                               "universe_master.csv", "text/csv")
    cols = [c for c in ["nse_symbol", "company_name", "segment", "sector", "isin", "first_trading_date", "n_obs",
                        "first_valid_date", "last_valid_date", "analysis_eligible", "exclusion_reasons"] if c in tq]
    seg = st.multiselect("Segment", sorted(tq["segment"].dropna().unique()) if "segment" in tq else [])
    view = tq[cols]
    if seg:
        view = view[view.segment.isin(seg)]
    st.caption(f"As of {str(s.get('observed_last'))[:10]} · {len(view)} symbols")
    show_df(view)
    if "segment" in tq and tq["segment"].notna().any():
        g = tq.groupby(["segment", "analysis_eligible"]).size().reset_index(name="n")
        show_chart(style(px.bar(g, x="segment", y="n", color="analysis_eligible",
                                color_discrete_sequence=[ORANGE, BLUE], barmode="group",
                                title="Symbols by segment and eligibility"), 300))


def page_quality():
    st.title("Data quality")
    banner()
    rep, tq, lag, fq, q = T("raw_import_report"), T("ticker_quality"), T("lag_diagnostics"), T("forecast_quality"), T("raw_quarantine")
    comp = T("companion_status")
    if not len(rep):
        st.info("Run the pipeline first."); return
    t1, t2, t3, t4, t5 = st.tabs(["Import report", "Per-ticker audit", "Alignment diagnostic", "Forecast block", "Series inspector"])
    with t1:
        show_df(rep)
        st.markdown("**Quarantined rows** (never assigned a date)")
        show_df(q if len(q) else pd.DataFrame({"note": ["none"]}), hide_index=True)
        st.markdown("**Companion datasets**")
        show_df(comp)
    with t2:
        c = st.columns(4)
        c[0].metric("Series with gaps", int((tq.leading_missing + tq.trailing_missing + tq.internal_missing > 0).sum()))
        c[1].metric("Row-paste signature", int(tq.row_position_paste_suspected.sum()))
        c[2].metric("Lead/lag shift detected", int(tq.lag_shift_detected.sum()))
        c[3].metric("Unexplained jumps", int((tq.n_unexplained_jumps > 0).sum()))
        reasons = tq.exclusion_reasons.fillna("").str.split(",").explode().replace("", "NONE").value_counts().reset_index()
        reasons.columns = ["reason", "tickers"]
        fig = px.bar(reasons, x="tickers", y="reason", orientation="h", title="Exclusion reasons (a ticker can have several)",
                     color_discrete_sequence=[BLUE])
        show_chart(style(fig, 320, False))
        show_df(tq)
    with t3:
        st.markdown("Rolling correlation of each series with a robust market reference at lag 0 versus lags ±1…±5. "
                    "A series whose returns line up better with the reference **shifted by whole sessions** was very "
                    "likely pasted by row position. This is a diagnostic only: nothing is shifted or repaired.")
        if len(lag):
            fig = px.scatter(lag, x="worst_corr_lag0", y="worst_corr_best", color="lag_shift_detected",
                             hover_data=["nse_symbol", "worst_best_lag", "worst_window_start", "worst_window_end"],
                             color_discrete_map={True: RED, False: BLUE},
                             labels={"worst_corr_lag0": "corr at lag 0 (worst window)", "worst_corr_best": "corr at best lag"},
                             title="Worst rolling window per ticker")
            fig.add_shape(type="line", x0=-0.3, y0=-0.3, x1=0.8, y1=0.8, line=dict(color="#999", dash="dot", width=1))
            fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
            show_chart(style(fig, 420))
            show_df(lag.sort_values("worst_improvement", ascending=False))
    with t4:
        if len(fq):
            st.markdown("The 6-month forecast block is model output used as the hold-out test set. Checks: positive prices, "
                        "continuity with the last observed close, and whether the path is smoothed (volatility ratio).")
            c = st.columns(3)
            c[0].metric("Unusable forecasts", int((~fq.forecast_usable).sum()))
            c[1].metric("Boundary jumps", int(fq.forecast_flags.str.contains("BOUNDARY").sum()))
            c[2].metric("Median vol ratio (forecast/hist)", f"{fq.vol_ratio.median():.2f}")
            fig = px.histogram(fq, x="boundary_jump", nbins=40, title="Jump from last observed close to first forecast",
                               color_discrete_sequence=[BLUE])
            show_chart(style(fig, 300, False))
            show_df(fq)
    with t5:
        raw = T("raw_prices_long")
        if len(raw):
            syms = sorted(raw.nse_symbol.unique())
            pick = st.multiselect("Tickers", syms, default=[s for s in ["SWIGGY", "RELIANCE"] if s in syms])
            d = raw[raw.nse_symbol.isin(pick)]
            fig = px.line(d, x="trade_date", y="close", color="nse_symbol", line_dash="block",
                          color_discrete_sequence=SERIES, title="Raw close as imported (dashed = forecast block)")
            fig.update_traces(line=dict(width=2))
            s = status_row()
            if s.get("forecast_first") is not None:
                fig.add_vline(x=pd.Timestamp(s["forecast_first"]), line=dict(color="#999", dash="dot", width=1))
            show_chart(style(fig, 420))
            if len(tq):
                show_df(tq[tq.nse_symbol.isin(pick)])


def page_timeseries():
    st.title("Time-series lab")
    if not need_analysis():
        return
    stats, paths, tests, cm, cl, hp, rc = (T(n) for n in ["ts_stats", "ts_paths", "stationarity_tests", "corr_matrix",
                                                         "clusters", "corr_high_pairs", "rolling_corr"])
    t1, t2, t3, t4 = st.tabs(["Paths", "Statistics & tests", "Correlation & clusters", "Rolling correlation"])
    syms = sorted(stats.nse_symbol) if len(stats) else []
    with t1:
        pick = st.multiselect("Tickers", syms, default=syms[:3])
        d = paths[paths.nse_symbol.isin(pick)]
        for col, title in [("cumulative_index", "Growth of ₹1"), ("rolling_vol_63d", "Rolling 63-day volatility (annualised)"),
                           ("drawdown", "Drawdown from previous peak")]:
            fig = px.line(d, x="trade_date", y=col, color="nse_symbol", color_discrete_sequence=SERIES, title=title)
            fig.update_traces(line=dict(width=2))
            fig.update_layout(hovermode="x unified")
            show_chart(style(fig, 300))
    with t2:
        show_df(stats)
        st.markdown("**ADF / KPSS / Ljung-Box / ARCH-LM** - prices are usually non-stationary; returns are the modelled series.")
        show_df(tests)
    with t3:
        if len(cm):
            order = cl.sort_values("order").nse_symbol.tolist() if len(cl) else sorted(cm.sym_a.unique())
            mat = cm.pivot(index="sym_a", columns="sym_b", values="rho").reindex(index=order, columns=order)
            fig = go.Figure(go.Heatmap(z=mat.values, x=order, y=order, zmin=-1, zmax=1, colorscale=DIVERGING,
                                       colorbar=dict(title="ρ"), hovertemplate="%{y} / %{x}: ρ=%{z:.2f}<extra></extra>"))
            fig.update_layout(title="Pearson correlation of daily returns (cluster order)")
            show_chart(style(fig, 720, False))
        st.markdown(f"**Pairs with |ρ| ≥ threshold** (review flag, not a sell rule): {len(hp)}")
        show_df(hp)
        show_df(cl.sort_values(["cluster_size", "cluster_id"], ascending=[False, True]))
    with t4:
        if len(rc):
            pair = st.selectbox("Pair", sorted(rc.pair.unique()))
            d = rc[rc.pair == pair].assign(window=lambda x: x.window.astype(str) + "-day")
            fig = px.line(d, x="trade_date", y="rho", color="window", color_discrete_sequence=[BLUE, ORANGE],
                          title=f"Rolling correlation · {pair}")
            fig.update_traces(line=dict(width=2)); fig.update_layout(hovermode="x unified")
            show_chart(style(fig, 360))


def page_capm():
    st.title("CAPM / Security Market Line")
    if not need_analysis():
        return
    cp, sml = T("capm_results"), T("sml_line")
    if not len(cp):
        st.info("No CAPM results."); return
    st.caption(f"Market proxy: **{cp.market_proxy.iloc[0]}** · risk-free: **{cp.rf_source.iloc[0]}** · "
               f"realised market excess return {pct(cp.mrp_realised_ann.iloc[0])} p.a. · assumed MRP {pct(cp.mrp_assumed_ann.iloc[0])}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sml.beta, y=sml.sml_sample, name="Sample SML (realised premium)", mode="lines",
                             line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=sml.beta, y=sml.sml_assumed, name="SML with assumed MRP", mode="lines",
                             line=dict(color="#999999", width=2, dash="dot")))
    for above, name, colr in [(True, "Above sample SML (α > 0)", AQUA), (False, "Below sample SML (α < 0)", ORANGE)]:
        d = cp[cp.above_sample_sml == above]
        fig.add_trace(go.Scatter(x=d.beta, y=d.realised_mean_return_ann, mode="markers", name=name,
                                 marker=dict(size=9, color=colr, line=dict(width=1, color="white")),
                                 text=d.nse_symbol, customdata=np.c_[d.alpha_ann, d.alpha_p],
                                 hovertemplate="%{text}<br>β=%{x:.2f}<br>realised %{y:.1%}<br>α=%{customdata[0]:.1%} (p=%{customdata[1]:.2f})<extra></extra>"))
    fig.update_layout(title="Beta vs annual return · above the line = positive historical Jensen alpha (not proof of mispricing)",
                      xaxis_title="Beta", yaxis_title="Annual return", yaxis_tickformat=".0%")
    show_chart(style(fig, 480))
    st.markdown("Alphas may reflect chance, omitted factors, estimation error "
                "or regime - see confidence intervals and p-values.")
    show_df(cp.drop(columns=["data_status"], errors="ignore").sort_values("beta"))


def page_factors():
    st.title("Factor regression")
    if not need_analysis():
        return
    fr, fs, pf = T("factor_results"), T("factor_status"), T("portfolio_factor_results")
    note = fs.note.iloc[0] if len(fs) else "Not run"
    if not len(fr):
        st.warning(f"Factor regressions unavailable: {note}")
        st.markdown("Run notebook **`00c_fetch_factors`**: it downloads the IIM Ahmedabad monthly factors (MKT−RF, SMB, HML, "
                    "WML, RF) and declares the market column. Then re-run notebooks `01`, `03`, `04` and `05`. "
                    "Alternatively upload `factors_monthly.csv` (month, MKT, SMB, HML, RMW, CMA, WML, RF) to `raw/companion/`. "
                    "Percent values are converted to decimals once. ≥36 aligned months required, ≥48 preferred.")
        return
    st.caption(note)
    if "Carhart" in " ".join(fr.model.unique()):
        st.info("The factor file has no profitability (RMW) or investment (CMA) factor, so FF5 is not estimable. "
                "Shown instead: FF3 and FF3+WML (Carhart four-factor). Upload a file with RMW and CMA to run FF5.")
    model = st.radio("Model", sorted(fr.model.unique()), horizontal=True)
    d = fr[(fr.model == model) & (fr.term != "ALL")]
    piv = d.pivot_table(index="entity", columns="term", values="coef")
    pv = d.pivot_table(index="entity", columns="term", values="p_value")
    st.markdown("Coefficients (alpha monthly). Cells with p < 0.05 are significant under HAC errors.")
    show_df(piv.style.format("{:.3f}").apply(lambda c: [("font-weight:700" if p < 0.05 else "") for p in pv[c.name]], axis=0))
    show_df(d)
    bad = fr[fr.term == "ALL"]
    if len(bad):
        st.warning(f"{len(bad)} regressions not estimated (too few aligned months)")
    if len(pf):
        st.subheader("Walk-forward portfolio")
        show_df(pf)


def page_studio():
    st.title("Optimisation studio")
    if not need_analysis():
        return
    cfg0 = base_config()
    has_master = len(T("universe_master")) > 0
    with st.form("studio"):
        c1, c2, c3 = st.columns(3)
        with c1:
            amount = st.number_input("Investment amount (₹)", min_value=1.0,
                                     value=float(st.session_state.get("amount_inr", cfg0.investment_amount_inr)), step=10000.0)
            max_h = st.slider("Maximum holdings", 1, 20, cfg0.max_holdings)
            stock_cap = st.slider("Per-stock cap", 0.02, 0.50, cfg0.stock_cap, 0.01, format="%.2f")
        with c2:
            sector_cap = st.slider("Sector cap", 0.05, 1.0, cfg0.sector_cap, 0.01, format="%.2f", disabled=not has_master)
            corr_th = st.slider("Redundancy threshold |ρ|", 0.5, 0.99, cfg0.corr_threshold, 0.01)
            per_cluster = st.slider("Max names per correlation cluster", 1, 10, cfg0.max_names_per_cluster)
        with c3:
            lam = st.slider("Shrinkage λ toward model prior (pre-declared)", 0.0, 1.0, cfg0.shrinkage_lambda, 0.05)
            mrp = st.slider("Assumed market risk premium", 0.0, 0.12, cfg0.mrp_annual_assumption, 0.005, format="%.3f")
            bands = None
            if has_master and st.checkbox("Segment exposure bands"):
                b1, b2, b3 = st.columns(3)
                bands = {"LARGE": b1.slider("Large", 0.0, 1.0, (0.3, 0.8)), "MID": b2.slider("Mid", 0.0, 1.0, (0.1, 0.5)),
                         "SMALL": b3.slider("Small", 0.0, 1.0, (0.0, 0.3))}
        go_btn = st.form_submit_button("Optimise one portfolio", type="primary")
    if not has_master:
        st.caption("Sector caps and segment bands are inactive without a universe master; this is stated on every run.")
    if go_btn:
        st.session_state["amount_inr"] = amount
        d = cfg0.to_dict()
        d.update(dict(max_holdings=max_h, stock_cap=stock_cap, sector_cap=sector_cap, corr_threshold=corr_th,
                      max_names_per_cluster=per_cluster, shrinkage_lambda=lam, mrp_annual_assumption=mrp,
                      segment_bands=bands, investment_amount_inr=amount))
        cfg = ModelConfig.from_dict(d)
        cfg.validate()
        ctx = context(cfg.to_json(), str(status_row().get("raw_file_sha256")))
        with st.spinner("Selecting, optimising, allocating…"):
            run_id = uuid.uuid4().hex[:12]
            tabs, run = pipeline.stage_portfolio(ctx, amount=amount, run_id=run_id, factor_results=T("factor_results"),
                                                 source="app")
            if run.status == "OPTIMAL":
                tabs.update(pipeline.stage_forecast_test(ctx, run.holdings, amount, run_id))
            s = store()
            for k, v in tabs.items():
                if len(v):
                    s.write(k, v, "append")
        st.session_state["latest_run_id"] = run_id
        T.clear()
        (st.success if run.status == "OPTIMAL" else st.error)(f"Run {run_id}: {run.status}")
        for m in run.messages:
            st.markdown(f"- {m}")
    rid = pick_run("Inspect run")
    if not rid:
        return
    r = runs().set_index("run_id").loc[rid]
    c = st.columns(5)
    c[0].metric("Solver status", r.solver_status or r.status)
    c[1].metric("Selected / eligible", f"{int(r.n_selected)} / {int(r.n_eligible)}")
    c[2].metric("Holdings", int(r.n_holdings))
    c[3].metric("Est. Sharpe", "-" if pd.isna(r.sharpe_est) else f"{r.sharpe_est:.2f}")
    c[4].metric("Amount", inr_short(r.investment_amount_inr))
    st.caption(f"{r.solver_message or ''}  \nExpected returns: {r.expected_return_method}  \nCovariance: {r.covariance_estimator} · "
               f"window {str(r.estimation_window_start)[:10]} → {str(r.estimation_window_end)[:10]} ({r.estimation_obs} obs)")
    if r.messages:
        st.info(r.messages.replace(" | ", "  \n"))
    t1, t2, t3, t4 = st.tabs(["Selection trace", "Solver", "Budget feasibility", "Sensitivity (diagnostic)"])
    with t1:
        tr = of_run("selection_trace", rid)
        st.markdown("Deterministic forward selection: each step adds the admissible name with the highest "
                    "correlation-adjusted score `score × (1 − max|ρ| with selected)`. Rejections record the binding reason.")
        show_df(tr.drop(columns=["run_id"]))
    with t2:
        st.json(json.loads(r.constraint_residuals) if isinstance(r.constraint_residuals, str) else {})
        show_df(of_run("solver_starts", rid).drop(columns=["run_id"], errors="ignore"), hide_index=True)
        show_df(of_run("estimation_inputs", rid).drop(columns=["run_id"], errors="ignore"))
    with t3:
        bt = of_run("budget_trace", rid)
        st.markdown(f"Minimum amount for every originally selected holding to receive ≥1 share: **{fmt_inr(r.min_budget_all_selected_inr)}**")
        show_df(bt.drop(columns=["run_id"]) if len(bt) else pd.DataFrame({"note": ["No names removed"]}), hide_index=True)
    with t4:
        st.markdown("The same selected set re-solved under alternative λ / MRP values. These are **not** alternative "
                    "portfolios; they show how sensitive the single output is to the estimator.")
        show_df(of_run("sensitivity", rid).drop(columns=["run_id"], errors="ignore"))


def page_portfolio():
    st.title("Final portfolio")
    if not need_analysis():
        return
    rid = pick_run()
    if not rid:
        st.info("No run yet - use the Optimisation studio."); return
    r = runs().set_index("run_id").loc[rid]
    h = of_run("portfolio_holdings", rid)
    if r.status != "OPTIMAL" or not len(h):
        st.error(f"Run {rid} status {r.status}: {r.messages}"); return
    c = st.columns(7)
    c[0].metric("Amount", inr_short(r.investment_amount_inr))
    c[1].metric("Est. spend", inr_short(r.estimated_spend_inr))
    c[2].metric("Residual cash", inr_short(r.residual_cash_inr))
    c[3].metric("Holdings", int(r.n_holdings))
    c[4].metric("Exp. return (est.)", pct(r.exp_return))
    c[5].metric("Volatility (est.)", pct(r.volatility))
    c[6].metric("Sharpe (est.)", f"{r.sharpe_est:.2f}")
    st.caption(f"Amount {fmt_inr(r.investment_amount_inr)} · spend {fmt_inr(r.estimated_spend_inr)} · residual cash "
               f"{fmt_inr(r.residual_cash_inr)}.  \nLatest validated prices as of **{str(r.as_of_price_date)[:10]}** · data status {r.data_status} · "
               f"{r.return_type} returns · brokerage, taxes, stamp duty, slippage and impact excluded.")
    show = h.drop(columns=["run_id"]).copy()
    for col in ("target_inr", "latest_price", "estimated_spend_inr"):
        show[col] = show[col].map(fmt_inr)
    for col in ("target_weight", "realised_weight", "rounding_drift", "exp_return", "volatility"):
        if col in show:
            show[col] = show[col].map(lambda v: pct(v, 2))
    show_df(show)
    st.download_button("Download holdings CSV", h.to_csv(index=False), f"portfolio_{rid}.csv", "text/csv")
    c1, c2 = st.columns(2)
    with c1:
        d = h.sort_values("target_weight")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=d.nse_symbol, x=d.target_weight, orientation="h", name="Target weight", marker_color=BLUE))
        fig.add_trace(go.Bar(y=d.nse_symbol, x=d.realised_weight, orientation="h", name="After whole-share rounding", marker_color=ORANGE))
        fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, title="Weights", xaxis_tickformat=".0%")
        show_chart(style(fig, 520))
    with c2:
        fr = of_run("efficient_frontier", rid)
        est = of_run("estimation_inputs", rid)
        fig = go.Figure()
        if len(fr):
            fig.add_trace(go.Scatter(x=fr.volatility, y=fr.exp_return, mode="lines", name="Diagnostic frontier (selected set)",
                                     line=dict(color="#999999", width=2)))
        sel = est[est.nse_symbol.isin(h.nse_symbol)] if len(est) else est
        if len(sel):
            fig.add_trace(go.Scatter(x=sel.volatility, y=sel.mu, mode="markers", name="Holdings (estimates)", text=sel.nse_symbol,
                                     marker=dict(size=8, color=AQUA, line=dict(width=1, color="white")),
                                     hovertemplate="%{text}: μ=%{y:.1%}, σ=%{x:.1%}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[r.volatility], y=[r.exp_return], mode="markers+text", name="The maximum-Sharpe portfolio",
                                 text=["  max Sharpe"], textposition="middle right",
                                 marker=dict(size=14, color=BLUE, symbol="star", line=dict(width=2, color="white"))))
        fig.update_layout(title="Efficient Frontier (diagnostic only, not a menu)", xaxis_title="Volatility (annual, est.)",
                          yaxis_title="Expected return (annual, est.)", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        show_chart(style(fig, 520))
    if "sector" in h and h["sector"].notna().any():
        g = h.groupby(["segment", "sector"], dropna=False).realised_weight.sum().reset_index()
        show_chart(style(px.bar(g, x="sector", y="realised_weight", color="segment", color_discrete_sequence=SERIES,
                                title="Sector / segment exposure (after rounding)"), 320))
    bt = of_run("budget_trace", rid)
    if len(bt):
        st.subheader("Budget feasibility steps"); show_df(bt.drop(columns=["run_id"]), hide_index=True)
    fm, fn = of_run("forecast_metrics", rid), of_run("forecast_nav", rid)
    if len(fn):
        st.subheader("Hold-out: this portfolio on the 6-month forecast path")
        st.warning(fm.note.iloc[0])
        d = fn.rename(columns={"portfolio_value": "This portfolio (forecast prices)",
                               "ew_forecast_universe": "Equal-weight forecast universe"}).melt(
            id_vars=["trade_date"], value_vars=["This portfolio (forecast prices)", "Equal-weight forecast universe"],
            var_name="series")
        fig = px.line(d, x="trade_date", y="value", color="series", color_discrete_sequence=[BLUE, ORANGE])
        fig.update_traces(line=dict(width=2)); fig.update_layout(hovermode="x unified", yaxis_title="₹")
        show_chart(style(fig, 320))
        show_df(fm[["series", "total_return", "cagr", "max_drawdown", "status"]], hide_index=True)


def page_backtest():
    st.title("Backtesting (walk-forward)")
    if not need_analysis():
        return
    nav, bm, met, reb, hold = T("backtest_nav"), T("backtest_benchmarks"), T("backtest_metrics"), T("backtest_rebalances"), T("backtest_holdings")
    if not len(nav):
        st.info("No backtest yet - run the pipeline."); return
    st.warning(nav.bias_note.iloc[0])
    if len(met) and isinstance(met.benchmark_notes.iloc[0], str) and met.benchmark_notes.iloc[0]:
        st.caption("Benchmarks: " + met.benchmark_notes.iloc[0])
    d = pd.concat([nav[["trade_date", "nav"]].rename(columns={"nav": "value"}).assign(series="Portfolio (walk-forward)"),
                   bm[["trade_date", "series", "value"]]])
    order = ["Portfolio (walk-forward)"] + [s for s in d.series.unique() if s != "Portfolio (walk-forward)"]
    fig = px.line(d, x="trade_date", y="value", color="series", category_orders={"series": order},
                  color_discrete_sequence=SERIES, title="Portfolio value vs matching benchmarks (rebased, ₹)")
    fig.update_traces(line=dict(width=2)); fig.update_layout(hovermode="x unified")
    for x in reb.exec_date if len(reb) else []:
        fig.add_vline(x=pd.Timestamp(x), line=dict(color="#dddddd", width=1))
    show_chart(style(fig, 420))
    dd = d.copy(); dd["drawdown"] = dd.groupby("series").value.transform(lambda s: s / s.cummax() - 1)
    fig = px.line(dd, x="trade_date", y="drawdown", color="series", category_orders={"series": order},
                  color_discrete_sequence=SERIES, title="Drawdown")
    fig.update_traces(line=dict(width=2)); fig.update_layout(hovermode="x unified", yaxis_tickformat=".0%")
    show_chart(style(fig, 300))
    cols = [c for c in ["series", "return_type", "start", "end", "cagr", "ann_volatility", "sharpe", "sortino", "max_drawdown",
                        "calmar", "beta", "jensen_alpha_ann", "annual_turnover", "total_costs_inr", "avg_holdings",
                        "avg_top_weight", "avg_max_sector_weight"] if c in met]
    show_df(met[cols])
    c = base_config()
    st.caption(f"Warm-up {c.warmup_months} months, expanding window, quarterly signals, next-session execution, costs (bps) {c.cost_bps}, "
               f"cash earns rf: {c.cash_earns_rf}, capital {fmt_inr(c.backtest_capital_inr)}.")
    st.subheader("Rebalance ledger"); show_df(reb)
    with st.expander("Holdings at each rebalance"):
        show_df(hold)


def page_reports():
    st.title("Reports & reproducibility")
    banner()
    rid = pick_run()
    s = status_row()
    if s:
        st.subheader("Dataset")
        st.json({k: str(v) for k, v in s.items() if k not in ("config_json",)})
    if rid:
        r = runs().set_index("run_id").loc[rid]
        st.subheader(f"Run {rid}")
        manifest = {k: (str(v) if not isinstance(v, (int, float, str, bool)) or (isinstance(v, float) and np.isnan(v)) else v)
                    for k, v in r.to_dict().items() if k != "config_json"}
        manifest["run_id"] = rid
        st.json(manifest)
        cfg = json.loads(r.config_json) if isinstance(r.config_json, str) else {}
        st.markdown("**Exact configuration** (re-run with the Job parameter `config_overrides_json`)")
        st.code(json.dumps(cfg, indent=2), language="json")
        st.code("databricks bundle run nifty150_pipeline --params "
                f"alignment_policy={cfg.get('alignment_policy')},investment_amount_inr={r.investment_amount_inr},"
                f"config_overrides_json='{json.dumps(cfg)}'", language="bash")
        files = {n: of_run(n, rid) for n in ("portfolio_holdings", "selection_trace", "budget_trace", "efficient_frontier",
                                            "sensitivity", "forecast_metrics")}
        cols = st.columns(len(files))
        for c, (n, df) in zip(cols, files.items()):
            c.download_button(n, df.to_csv(index=False), f"{n}_{rid}.csv", "text/csv", disabled=not len(df))
        st.download_button("Run manifest (JSON)", json.dumps({**manifest, "config": cfg}, indent=2, default=str),
                           f"manifest_{rid}.json", "application/json")
    st.subheader("Limitations")
    for t in [
        "Current constituent lists applied to the full five-year sample create survivorship / look-ahead bias.",
        "The supplied wide CSV uses one shared Date column: later-listed stocks carry 2-Dec-2021 values and gappy series "
        "drift by row; it must be rebuilt from each ticker's own Date / Close pairs joined on exact dates.",
        "The supplied field is Close, not adjusted close or total return; corporate actions must be verified separately.",
        "No segment, sector, ISIN, benchmark, risk-free or factor fields are in the CSV; companion files are required.",
        "Expected returns, covariances and correlations are estimates; correlation is not constant.",
        "Small-cap costs, liquidity and impact may exceed a flat bps model; small amounts can make 20 whole-share holdings infeasible.",
        "The 6-month forecast block is model output, not realised prices.",
        "Backtest results do not imply that a portfolio will repeat its historical performance.",
    ]:
        st.markdown(f"- {t}")
    st.caption(f"Engine {__version__}. {ACADEMIC_DISCLAIMER}")


_START = os.environ.get("NIFTY_START_PAGE", "dashboard")
PAGES = [
    st.Page(page_dashboard, title="Dashboard", icon="🏠", url_path="dashboard", default=_START == "dashboard"),
    st.Page(page_universe, title="Universe", icon="🗂️", url_path="universe", default=_START == "universe"),
    st.Page(page_quality, title="Data quality", icon="🧪", url_path="quality", default=_START == "quality"),
    st.Page(page_timeseries, title="Time-series lab", icon="📉", url_path="timeseries", default=_START == "timeseries"),
    st.Page(page_capm, title="CAPM / SML", icon="📐", url_path="capm", default=_START == "capm"),
    st.Page(page_factors, title="Factor regression", icon="🧮", url_path="factors", default=_START == "factors"),
    st.Page(page_studio, title="Optimisation studio", icon="⚙️", url_path="studio", default=_START == "studio"),
    st.Page(page_portfolio, title="Final portfolio", icon="💼", url_path="portfolio", default=_START == "portfolio"),
    st.Page(page_backtest, title="Backtesting", icon="⏱️", url_path="backtest", default=_START == "backtest"),
    st.Page(page_reports, title="Reports", icon="📄", url_path="reports", default=_START == "reports"),
]

st.navigation(PAGES).run()

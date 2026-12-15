"""Engine tests. Synthetic fixtures (clearly fake tickers SYN000...) exercise the paths the supplied
CSV cannot reach on its own: corrected long file -> PASS, universe master, sector caps, segment
bands, benchmarks and factor regressions. Set NIFTY_CSV to also test the supplied file.

    pytest -q tests
"""

import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from nifty150 import alignment, optimiser, pipeline  # noqa: E402
from nifty150.config import ModelConfig  # noqa: E402
from nifty150.ingest import ingest_wide_csv, resolve_dates  # noqa: E402
from nifty150.portfolio import allocate  # noqa: E402

N, DAYS = 40, 1100


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2021-12-02", periods=DAYS)
    fc_dates = pd.bdate_range(dates[-1] + pd.offsets.BDay(), periods=60)
    tick = [f"SYN{i:03d}" for i in range(N)]
    mkt = rng.normal(0.0004, 0.01, DAYS)
    beta = rng.uniform(0.6, 1.4, N)
    rets = mkt[:, None] * beta + rng.normal(0.0003, 0.012, (DAYS, N))
    px = 100 * np.cumprod(1 + rets, axis=0)
    late = tick[-1]                                    # listed 600 sessions in
    prices = pd.DataFrame(px, index=dates, columns=tick)
    prices.loc[dates[:600], late] = np.nan
    fc = pd.DataFrame(px[-1] * np.cumprod(1 + rng.normal(0.0003, 0.003, (60, N)), axis=0), index=fc_dates, columns=tick)
    # wide CSV in the supplied layout: unnamed date col, metadata row, US dates then D-M-Y forecast
    lines = ["," + ",".join(tick), "Date," + ",".join(["Close"] * N)]
    # simulate the row-position paste for the late ticker (top-aligned) in the RAW file
    raw = prices.copy()
    raw[late] = list(prices[late].dropna().values) + [np.nan] * 600
    for d, row in raw.iterrows():
        lines.append(f"{d.month}/{d.day}/{d.year}," + ",".join("" if np.isnan(v) else f"{v:.2f}" for v in row))
    for d, row in fc.iterrows():
        lines.append(f"{d.day:02d}-{d.month:02d}-{d.year}," + ",".join(f"{v:.2f}" for v in row))
    csv = "\n".join(lines).encode()
    sectors = ["BANKS", "IT", "PHARMA", "AUTO", "ENERGY", "FMCG", "METALS", "INFRA"]
    master = pd.DataFrame({"nse_symbol": tick, "company_name": [f"Synthetic {t}" for t in tick],
                           "segment": (["LARGE"] * 14 + ["MID"] * 13 + ["SMALL"] * 13),
                           "sector": [sectors[i % 8] for i in range(N)], "isin": [f"INSYN{i:07d}" for i in range(N)],
                           "first_trading_date": ["2000-01-01"] * (N - 1) + [str(dates[600].date())]})
    corrected = prices.stack().dropna().rename("close").reset_index()
    corrected.columns = ["trade_date", "nse_symbol", "close"]
    corrected["trade_date"] = corrected.trade_date.dt.strftime("%Y-%m-%d")
    corrected["source"] = "synthetic"
    bench = pd.DataFrame({"trade_date": dates, "index_name": "NIFTY 500", "return_type": "PRICE",
                          "value": 1000 * np.cumprod(1 + mkt)})
    months = pd.period_range(dates[0], dates[-1], freq="M")
    fac = pd.DataFrame({"month": months.astype(str), **{c: rng.normal(0.5, 3, len(months)) for c in
                                                         ["MKT", "SMB", "HML", "RMW", "CMA", "WML"]},
                        "RF": 0.5})
    return dict(csv=csv, master=master, corrected=corrected, bench=bench, fac=fac, tick=tick, late=late,
                last_obs=str(dates[-1].date()))


def test_date_resolution_mixed_formats():
    a = resolve_dates(["12-02-2021", "12-03-2021", "12-06-2021", "12/13/2021"])
    assert [str(d) for d, f, s in a] == ["2021-12-02", "2021-12-03", "2021-12-06", "2021-12-13"]
    b = resolve_dates(["11/30/2026", "12-01-2026", "12-02-2026", "03-12-2026", "04-12-2026", "07-12-2026"])
    assert [str(d) for d, f, s in b] == ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"]
    assert [f for d, f, s in b][3:] == ["DMY", "DMY", "DMY"]
    c = resolve_dates(["04-05-2027", "05-05-2027", "06-05-2027"])
    assert c[1][1] == "EITHER" and str(c[2][0]) == "2027-05-06"


def test_strict_blocks_raw_wide(synth):
    cfg = ModelConfig(observed_end=synth["last_obs"])
    T = pipeline.run_all(io.BytesIO(synth["csv"]), cfg, {}, None, log=lambda *_: None)
    st = T["dataset_status"].iloc[0]
    assert st.status == "BLOCKED" and not st.analysis_enabled
    tq = T["ticker_quality"].set_index("nse_symbol")
    assert tq.loc[synth["late"], "row_position_paste_suspected"]
    assert "portfolio_runs" not in T


def test_pass_with_corrected_and_master(synth):
    cfg = ModelConfig(observed_end=synth["last_obs"], factor_mkt_definition="raw", min_history_days=252,
                      sector_cap=0.25, segment_bands={"LARGE": (0.3, 0.8), "MID": (0.1, 0.5), "SMALL": (0.0, 0.4)})
    frames = {"universe_master": synth["master"], "benchmarks": synth["bench"], "factors_monthly": synth["fac"]}
    T = pipeline.run_all(io.BytesIO(synth["csv"]), cfg, frames, synth["corrected"], log=lambda *_: None)
    st = T["dataset_status"].iloc[0]
    assert st.status == "PASS", st.reasons
    run = T["portfolio_runs"].iloc[0]
    assert run.status == "OPTIMAL", run.messages
    h = T["portfolio_holdings"]
    assert len(h) <= 20
    assert h.target_weight.sum() == pytest.approx(1.0, abs=1e-6)
    assert (h.target_weight <= cfg.stock_cap + 1e-6).all()
    assert (h.groupby("sector").target_weight.sum() <= cfg.sector_cap + 1e-6).all()
    seg = h.groupby("segment").target_weight.sum()
    for s, (lo, hi) in cfg.segment_bands.items():
        assert lo - 1e-6 <= seg.get(s, 0) <= hi + 1e-6
    assert run.estimated_spend_inr <= run.investment_amount_inr
    assert run.market_proxy.startswith("NIFTY 500")
    fr = T["factor_results"]
    assert {"FF5", "FF5+WML (momentum-augmented six-factor)"} <= set(fr.model)
    assert len(T["backtest_nav"]) > 0 and len(T["forecast_metrics"]) == 2
    # late listing honoured: no prices before its first trading date
    po = T["prices_observed"]
    first = pd.Timestamp(synth["master"].set_index("nse_symbol").loc[synth["late"], "first_trading_date"])
    assert po[po.nse_symbol == synth["late"]].trade_date.min() >= first


def test_corrected_file_rejects_prelisting(synth):
    bad = synth["corrected"].copy()
    bad.loc[len(bad)] = ["2021-12-02", synth["late"], 50.0, "bad"]
    _, issues, ok = alignment.validate_corrected_long(bad, synth["tick"], synth["master"].assign(
        first_trading_date=pd.to_datetime(synth["master"].first_trading_date)), None)
    assert not ok and any("first-trading" in i or "duplicate" in i for i in issues)


def test_infeasible_explained_not_relaxed():
    cfg = ModelConfig(stock_cap=0.10)
    mu = pd.Series([0.2, 0.15, 0.1], index=list("ABC"))
    cov = pd.DataFrame(np.diag([0.04, 0.03, 0.02]), index=mu.index, columns=mu.index)
    r = optimiser.max_sharpe(mu, cov, 0.06, cfg)
    assert r.status == "INFEASIBLE" and "3 names x 10%" in r.explanations[0]


def test_allocation_never_overspends():
    w = pd.Series([0.5, 0.3, 0.2], index=list("ABC"))
    p = pd.Series([999.0, 1234.5, 77.7], index=list("ABC"))
    df, s = allocate(w, p, 10_000)
    assert s["estimated_spend_inr"] <= 10_000 and s["residual_cash_inr"] >= 0
    assert (df.estimated_shares == np.floor(10_000 * w.values / p.values)).all()


def test_factor_mkt_definition_required(synth):
    cfg = ModelConfig(observed_end=synth["last_obs"], min_history_days=252)
    frames = {"universe_master": synth["master"], "factors_monthly": synth["fac"]}
    T = pipeline.run_all(io.BytesIO(synth["csv"]), cfg, frames, synth["corrected"], log=lambda *_: None)
    assert len(T["factor_results"]) == 0
    assert T["factor_status"].note.iloc[0].startswith("BLOCKED")


@pytest.mark.skipif(not os.environ.get("NIFTY_CSV"), reason="set NIFTY_CSV to the supplied file")
def test_supplied_csv_audit_matches_explainer():
    ing = ingest_wide_csv(os.environ["NIFTY_CSV"], "2026-12-02")
    rep = ing.report.set_index("check")
    assert len(ing.tickers) == 150
    obs = ing.prices_long[ing.prices_long.block == "OBSERVED"]
    assert obs.trade_date.nunique() == 1233
    assert str(ing.observed_first.date()) == "2021-12-02" and str(ing.observed_last.date()) == "2026-12-02"
    assert rep.loc["observed_missing_cells", "value"] == "8826"
    st = alignment.resolve(ing, ModelConfig())
    assert st.status == "BLOCKED"

"""Companion datasets that the stock CSV does not contain (PRD 3.4, A.4).

Each loader validates a schema and returns (clean DataFrame, issues). A missing file is
reported, never invented. Templates with the exact expected headers can be generated.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

SEGMENTS = ("LARGE", "MID", "SMALL")
SEGMENT_FROM_INDEX = {"NIFTY 50": "LARGE", "NIFTY MIDCAP 50": "MID", "NIFTY SMALLCAP 50": "SMALL"}

SCHEMAS = {
    "universe_master": ["nse_symbol", "company_name", "source_index", "segment", "sector", "isin",
                        "first_trading_date", "as_of_date", "source"],
    "benchmarks": ["trade_date", "index_name", "return_type", "value"],
    "risk_free": ["obs_date", "rate_annual_pct", "tenor", "source"],
    "factors_monthly": ["month", "MKT", "SMB", "HML", "RMW", "CMA", "WML", "RF"],
    "corporate_actions": ["nse_symbol", "ex_date", "action_type", "price_adjustment_factor",
                          "cash_dividend", "verified", "source"],
    "corrected_prices_long": ["trade_date", "nse_symbol", "close", "source", "import_timestamp"],
}

# Only facts cited in the explainer are pre-filled [S9, S10]; everything else must be verified.
CITED_LISTING_DATES = {"SWIGGY": "2024-11-13", "VMM": "2024-12-18"}

Issues = List[str]


def _require(df: pd.DataFrame, cols: Iterable[str], name: str) -> Issues:
    missing = [c for c in cols if c not in df.columns]
    return [f"{name}: missing required column(s) {missing}"] if missing else []


def load_universe_master(df: Optional[pd.DataFrame], tickers: List[str]) -> Tuple[Optional[pd.DataFrame], Issues]:
    if df is None:
        return None, ["universe_master: not supplied - segment, sector, ISIN and listing dates unknown; "
                      "ticker column order is NOT used as a segment assignment"]
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    issues = _require(df, ["nse_symbol"], "universe_master")
    if issues:
        return None, issues
    df["nse_symbol"] = df["nse_symbol"].astype(str).str.strip()
    for c in SCHEMAS["universe_master"]:
        if c not in df:
            df[c] = np.nan
    if df["segment"].isna().all() and df["source_index"].notna().any():
        df["segment"] = df["source_index"].astype(str).str.upper().str.strip().map(SEGMENT_FROM_INDEX)
    df["segment"] = df["segment"].astype(object).where(df["segment"].notna(), None)
    df["segment"] = df["segment"].map(lambda s: str(s).upper().strip() if s else None)
    bad_seg = df[df["segment"].notna() & ~df["segment"].isin(SEGMENTS)]
    if len(bad_seg):
        issues.append(f"universe_master: unknown segment labels {sorted(bad_seg.segment.unique())}")
    df["first_trading_date"] = pd.to_datetime(df["first_trading_date"], errors="coerce")
    dup = df[df.nse_symbol.duplicated()].nse_symbol.tolist()
    if dup:
        issues.append(f"universe_master: duplicate symbols {dup}")
    missing = sorted(set(tickers) - set(df.nse_symbol))
    extra = sorted(set(df.nse_symbol) - set(tickers))
    if missing:
        issues.append(f"universe_master: {len(missing)} price tickers not mapped: {missing[:20]}")
    if extra:
        issues.append(f"universe_master: {len(extra)} symbols with no price series (reported, not replaced): {extra[:20]}")
    for col in ("segment", "sector", "first_trading_date", "isin"):
        n = int(df[col].isna().sum())
        if n:
            issues.append(f"universe_master: {n} rows without {col}")
    df["sector"] = df["sector"].fillna("UNMAPPED")
    return df.drop_duplicates("nse_symbol"), issues


def load_benchmarks(df: Optional[pd.DataFrame]) -> Tuple[Optional[pd.DataFrame], Issues]:
    if df is None:
        return None, ["benchmarks: not supplied - NIFTY 50 / Midcap 50 / Smallcap 50 / 500 comparisons "
                      "unavailable; an equal-weight universe PROXY is used and labelled"]
    issues = _require(df, SCHEMAS["benchmarks"], "benchmarks")
    if issues:
        return None, issues
    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df["index_name"] = df["index_name"].astype(str).str.upper().str.strip()
    df["return_type"] = df["return_type"].astype(str).str.upper().str.strip()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    bad = df["trade_date"].isna() | df["value"].isna() | (df["value"] <= 0)
    if bad.any():
        issues.append(f"benchmarks: {int(bad.sum())} invalid rows dropped")
    df = df[~bad]
    wrong = sorted(set(df.return_type) - {"TRI", "PRICE"})
    if wrong:
        issues.append(f"benchmarks: unknown return_type {wrong} (use TRI or PRICE)")
    return df.sort_values(["index_name", "trade_date"]), issues


def load_risk_free(df: Optional[pd.DataFrame]) -> Tuple[Optional[pd.DataFrame], Issues]:
    if df is None:
        return None, ["risk_free: not supplied - a constant ASSUMPTION (config rf_annual_assumption) is used"]
    issues = _require(df, ["obs_date", "rate_annual_pct"], "risk_free")
    if issues:
        return None, issues
    df = df.copy()
    df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce")
    df["rate_annual_pct"] = pd.to_numeric(df["rate_annual_pct"], errors="coerce")
    df = df.dropna(subset=["obs_date", "rate_annual_pct"]).sort_values("obs_date")
    if (df["rate_annual_pct"].abs() < 1).mean() > 0.5:
        issues.append("risk_free: values look like decimals; column must be in PERCENT per annum")
    return df, issues


def detect_percent(values: pd.DataFrame) -> bool:
    return bool(np.nanmax(np.abs(values.values)) > 1.0)


def load_factors(df: Optional[pd.DataFrame], units: str = "auto") -> Tuple[Optional[pd.DataFrame], Issues]:
    if df is None:
        return None, ["factors_monthly: not supplied - FF5 / FF5+WML regressions unavailable"]
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    issues = _require(df, ["month", "MKT", "SMB", "HML"], "factors_monthly")
    if issues:
        return None, issues
    df["month"] = pd.to_datetime(df["month"].astype(str), errors="coerce").dt.to_period("M")
    fcols = [c for c in ["MKT", "SMB", "HML", "RMW", "CMA", "WML", "RF"] if c in df]
    for c in fcols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["month"]).drop_duplicates("month").sort_values("month")
    is_pct = detect_percent(df[fcols]) if units == "auto" else units == "percent"
    if is_pct:
        df[fcols] = df[fcols] / 100.0   # converted ONCE
    issues.append(f"factors_monthly: units {'percent -> converted to decimal once' if is_pct else 'decimal (no conversion)'}"
                  f" ({'auto-detected' if units == 'auto' else 'configured'})")
    if "WML" not in df:
        issues.append("factors_monthly: WML absent - momentum-augmented model unavailable")
    if not {"RMW", "CMA"} <= set(df.columns):
        issues.append("factors_monthly: RMW / CMA absent - FF5 not estimable; FF3 and FF3+WML (Carhart) are run instead")
    if "RF" not in df:
        issues.append("factors_monthly: RF absent - monthly risk-free taken from risk_free file / assumption")
    issues.append(f"factors_monthly: {df.month.min()} to {df.month.max()} ({len(df)} months)")
    return df.reset_index(drop=True), issues


def load_corporate_actions(df: Optional[pd.DataFrame]) -> Tuple[Optional[pd.DataFrame], Issues]:
    if df is None:
        return None, ["corporate_actions: not supplied - results are PRICE-RETURN ONLY; compare with "
                      "price-return benchmarks, not TRI"]
    issues = _require(df, ["nse_symbol", "ex_date", "action_type"], "corporate_actions")
    if issues:
        return None, issues
    df = df.copy()
    df["ex_date"] = pd.to_datetime(df["ex_date"], errors="coerce")
    if "verified" in df:
        unv = df[~df["verified"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])]
        if len(unv):
            issues.append(f"corporate_actions: {len(unv)} unverified events flagged and NOT applied")
        df = df.drop(unv.index)
    return df, issues


def adjust_for_corporate_actions(obs: pd.DataFrame, ca: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, str]:
    """Back-adjust prices with verified events. price_adjustment_factor multiplies prices
    BEFORE the ex-date (e.g. 0.5 for a 1:1 bonus / 2-for-1 split). Cash dividends are added to
    a total-return index only when supplied for every event; otherwise price-return only."""
    if ca is None or not len(ca):
        return obs, "PRICE"
    adj = obs.copy()
    for r in ca.itertuples():
        if r.nse_symbol in adj and pd.notna(getattr(r, "price_adjustment_factor", np.nan)):
            f = float(r.price_adjustment_factor)
            adj.loc[adj.index < r.ex_date, r.nse_symbol] *= f
    has_div = "cash_dividend" in ca and ca["cash_dividend"].notna().any()
    if has_div:
        tr = adj.copy()
        for r in ca[ca["cash_dividend"].notna()].itertuples():
            if r.nse_symbol in tr:
                pre = adj.loc[adj.index < r.ex_date, r.nse_symbol].dropna()
                if len(pre):
                    f = 1 + float(r.cash_dividend) / pre.iloc[-1]
                    tr.loc[tr.index >= r.ex_date, r.nse_symbol] *= f
        return tr, "TOTAL_RETURN"
    return adj, "PRICE"


def risk_free_daily(rf: Optional[pd.DataFrame], dates: pd.DatetimeIndex, cfg) -> Tuple[pd.Series, str]:
    """Daily rf aligned to trading dates. Last published rate carried forward (a rate
    observation convention, not a price fill)."""
    if rf is None:
        r = (1 + cfg.rf_annual_assumption) ** (1 / cfg.days_per_year) - 1
        return pd.Series(r, index=dates, name="rf"), f"ASSUMPTION {cfg.rf_annual_assumption:.2%} p.a."
    s = rf.set_index("obs_date")["rate_annual_pct"] / 100.0
    s = s[~s.index.duplicated()].reindex(s.index.union(dates)).sort_index().ffill().reindex(dates)
    s = s.bfill()
    return ((1 + s) ** (1 / cfg.days_per_year) - 1).rename("rf"), "risk_free file"


def market_returns(benchmarks: Optional[pd.DataFrame], stock_rets: pd.DataFrame, cfg,
                   return_type: str) -> Tuple[pd.Series, str]:
    """Market proxy daily returns: NIFTY 500 of the MATCHING return type, else an
    equal-weight universe proxy (labelled)."""
    if benchmarks is not None:
        b = benchmarks[(benchmarks.index_name == cfg.market_proxy_index.upper()) &
                       (benchmarks.return_type == ("TRI" if return_type == "TOTAL_RETURN" else "PRICE"))]
        if len(b) > 50:
            s = b.set_index("trade_date")["value"].sort_index()
            r = (s / s.shift(1) - 1).reindex(stock_rets.index)
            return r.rename("mkt"), f"{cfg.market_proxy_index} {b.return_type.iloc[0]}"
    ew = stock_rets.mean(axis=1, skipna=True)
    return ew.rename("mkt"), "PROXY: equal-weight eligible universe (price return) - not an official index"


def benchmark_panel(benchmarks: Optional[pd.DataFrame], dates: pd.DatetimeIndex, return_type: str) -> Tuple[pd.DataFrame, List[str]]:
    """Official benchmarks whose return type matches the portfolio (fair comparison rule)."""
    notes = []
    if benchmarks is None:
        return pd.DataFrame(index=dates), ["No official benchmark series supplied"]
    want = "TRI" if return_type == "TOTAL_RETURN" else "PRICE"
    out = {}
    for (name, rt), g in benchmarks.groupby(["index_name", "return_type"]):
        if rt != want:
            notes.append(f"{name} {rt} not compared: portfolio is {return_type} (like-with-like rule)")
            continue
        s = g.set_index("trade_date")["value"].sort_index()
        out[f"{name} {rt}"] = s.reindex(dates)
    return pd.DataFrame(out, index=dates), notes


def templates(tickers: List[str]) -> dict:
    """Header-correct templates. Universe master is pre-filled with symbols only (plus the two
    listing dates cited in the explainer); every other field must be verified by the user."""
    um = pd.DataFrame({"nse_symbol": tickers})
    for c in SCHEMAS["universe_master"][1:]:
        um[c] = ""
    um["first_trading_date"] = um["nse_symbol"].map(CITED_LISTING_DATES).fillna("")
    um.loc[um.nse_symbol.isin(CITED_LISTING_DATES), "source"] = "NSE archives [S9]/[S10] - verify"
    out = {"universe_master_template.csv": um}
    for name in ("benchmarks", "risk_free", "factors_monthly", "corporate_actions", "corrected_prices_long"):
        out[f"{name}_template.csv"] = pd.DataFrame(columns=SCHEMAS[name])
    return out

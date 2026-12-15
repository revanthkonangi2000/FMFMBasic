"""Date-alignment gate (PRD 3.2 steps 5-8, A.2, A.3).

Status values
-------------
PASS               corrected long-format file (trade_date, nse_symbol, close, source) joined by
                   exact date, validated against the universe master. Analysis enabled.
BLOCKED            strict policy and no passing corrected file. Returns, correlation, regressions,
                   optimisation and backtesting are disabled.
RESEARCH_OVERRIDE  user explicitly opted in. Only series with no detected alignment, gap, jump
                   or history problem are analysed; every output is labelled UNVERIFIED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from . import quality
from .config import ModelConfig
from .ingest import IngestResult, wide


@dataclass
class DatasetState:
    status: str
    analysis_enabled: bool
    source: str
    banner: str
    reasons: List[str]
    eligible: List[str]
    prices_obs: pd.DataFrame          # eligible series only, date x ticker, exact-date aligned
    prices_fc: pd.DataFrame           # forecast block (all tickers), date x ticker
    as_of_date: Optional[pd.Timestamp]
    tables: dict = field(default_factory=dict)

    def status_frame(self, cfg: ModelConfig, ingest: IngestResult) -> pd.DataFrame:
        return pd.DataFrame([{
            "status": self.status, "analysis_enabled": self.analysis_enabled, "source": self.source,
            "alignment_policy": cfg.alignment_policy, "banner": self.banner,
            "reasons": " | ".join(self.reasons), "n_eligible": len(self.eligible),
            "n_tickers": len(ingest.tickers), "as_of_date": self.as_of_date,
            "observed_first": ingest.observed_first, "observed_last": ingest.observed_last,
            "forecast_first": ingest.forecast_first, "forecast_last": ingest.forecast_last,
            "raw_file_sha256": ingest.file_sha256,
        }])


def validate_corrected_long(df: pd.DataFrame, tickers: List[str], master: Optional[pd.DataFrame],
                            observed_end: Optional[pd.Timestamp]) -> (pd.DataFrame, List[str], bool):
    issues: List[str] = []
    need = ["trade_date", "nse_symbol", "close"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        return df, [f"corrected file missing columns {miss}"], False
    d = df.copy()
    d["trade_date"] = pd.to_datetime(d["trade_date"], format="%Y-%m-%d", errors="coerce")
    d["nse_symbol"] = d["nse_symbol"].astype(str).str.strip()
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    ok = True
    n_bad_date = int(d.trade_date.isna().sum())
    if n_bad_date:
        issues.append(f"{n_bad_date} rows with non-ISO (YYYY-MM-DD) trade_date"); ok = False
    n_bad_px = int((d.close.isna() | (d.close <= 0)).sum())
    if n_bad_px:
        issues.append(f"{n_bad_px} rows with missing / non-positive close"); ok = False
    dup = int(d.duplicated(["trade_date", "nse_symbol"]).sum())
    if dup:
        issues.append(f"{dup} duplicate (trade_date, nse_symbol) rows"); ok = False
    if observed_end is not None:
        d = d[d.trade_date <= observed_end]
    unknown = sorted(set(d.nse_symbol) - set(tickers))
    if unknown:
        issues.append(f"symbols not in raw header: {unknown[:20]}")
    missing = sorted(set(tickers) - set(d.nse_symbol))
    if missing:
        issues.append(f"{len(missing)} tickers absent from corrected file (reported, not replaced): {missing[:20]}")
    if master is None:
        issues.append("universe master required to verify first-trading dates"); ok = False
    else:
        lst = master.set_index("nse_symbol")["first_trading_date"]
        m = d.join(lst, on="nse_symbol")
        pre = m[m.first_trading_date.notna() & (m.trade_date < m.first_trading_date)]
        if len(pre):
            issues.append(f"{len(pre)} prices dated before official first-trading date "
                          f"({sorted(pre.nse_symbol.unique())[:10]})"); ok = False
        nolist = int(lst.reindex(d.nse_symbol.unique()).isna().sum())
        if nolist:
            issues.append(f"{nolist} tickers without a first_trading_date in the universe master"); ok = False
    return d, issues, ok


def resolve(ingest: IngestResult, cfg: ModelConfig, master: Optional[pd.DataFrame] = None,
            corrected: Optional[pd.DataFrame] = None, corporate_actions: Optional[pd.DataFrame] = None
            ) -> DatasetState:
    obs_raw = wide(ingest.prices_long, "OBSERVED")
    obs_raw = obs_raw.reindex(columns=ingest.tickers)
    fc = wide(ingest.prices_long, "FORECAST").reindex(columns=ingest.tickers)

    reasons: List[str] = []
    source = "raw wide CSV (shared Date column)"
    status = "BLOCKED"
    obs = obs_raw
    corrected_ok = False
    if corrected is not None:
        d, issues, corrected_ok = validate_corrected_long(corrected, ingest.tickers, master, ingest.observed_last)
        reasons += [f"corrected file: {i}" for i in issues]
        if corrected_ok:
            obs = wide(d.assign(block="OBSERVED"))
            source = "corrected long file joined on exact trade_date"
    else:
        reasons.append("No corrected per-ticker Date/Close long file supplied; the wide matrix assigns "
                       "values by row position under one shared Date column (PRD A.1)")

    audit = quality.ticker_audit(obs, cfg, master, corporate_actions)
    lag = quality.lag_diagnostic(obs, cfg)
    excl = quality.exclusion_table(audit, lag, cfg, master)
    fca = quality.forecast_audit(obs, fc, cfg) if len(fc) else pd.DataFrame()

    paste = int(excl.row_position_paste_suspected.sum())
    shifted = int(excl.lag_shift_detected.sum())
    if not corrected_ok:
        reasons.append(f"{paste} series start on the first common date but stop early (row-position paste "
                       f"signature); {shifted} series show a lead/lag shift vs the market reference")
        sw = excl[excl.nse_symbol.isin(["SWIGGY", "VMM"])]
        for r in sw.itertuples():
            reasons.append(f"{r.nse_symbol} has a value ({r.value_on_first_date:,.2f}) on "
                           f"{obs.index.min().date()} although it listed later")
    if master is None:
        reasons.append("Universe master missing: segment / sector / ISIN / listing dates unknown")

    if corrected_ok and master is not None:
        status = "PASS"
        # with verified dates, lag flags are informational; gaps/history/listing checks still bind
        eligible = excl.loc[~excl.exclusion_reasons.str.contains(
            "INSUFFICIENT_HISTORY|NONPOSITIVE|UNEXPLAINED_JUMP|NO_PRICE_ON_AS_OF_DATE|PRE_LISTING|NOT_IN_UNIVERSE"),
            "nse_symbol"].tolist()
        banner = "Date alignment verified: corrected long file joined on exact dates."
        analysis = True
    elif cfg.alignment_policy == "research_override":
        status = "RESEARCH_OVERRIDE"
        eligible = excl.loc[excl.research_eligible, "nse_symbol"].tolist()
        banner = ("UNVERIFIED DATA - RESEARCH OVERRIDE. Date alignment of the supplied matrix is not "
                  f"verified. Only {len(eligible)} series with no detected gap, shift, jump or history problem "
                  "are analysed. Do not rely on these results.")
        analysis = len(eligible) >= 2
    else:
        status = "BLOCKED"
        eligible = []
        banner = ("DATE ALIGNMENT FAILED / UNVERIFIED. Returns, correlation, regressions, optimisation and "
                  "backtesting are disabled until each ticker's own Date/Close series is joined on exact dates.")
        analysis = False

    as_of = obs.index.max() if len(obs) else None
    state = DatasetState(status=status, analysis_enabled=analysis, source=source, banner=banner,
                         reasons=reasons, eligible=eligible,
                         prices_obs=obs[eligible] if eligible else obs.iloc[:, :0],
                         prices_fc=fc, as_of_date=as_of)
    state.tables = {"ticker_quality": excl, "lag_diagnostics": lag, "forecast_quality": fca}
    return state

"""Rebuild the price data the way PRD A.2 asks: every ticker's OWN Date/Close pairs, joined on
exact dates - never by row position.

Source: Yahoo Finance through `yfinance` (symbol + ".NS"). Yahoo's `Close` is split-adjusted but
NOT dividend-adjusted, so results stay price-return. Segment / sector / ISIN come from the official
NSE index constituent files (NIFTY 50, NIFTY Midcap 50, NIFTY Smallcap 50).

Nothing is filled or shifted: a ticker Yahoo cannot supply is reported as missing.
"""

from __future__ import annotations

import io
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

INDEX_FILES = {
    "LARGE": ("NIFTY 50", "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"),
    "MID": ("NIFTY MIDCAP 50", "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap50list.csv"),
    "SMALL": ("NIFTY SMALLCAP 50", "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap50list.csv"),
}
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36", "Accept": "text/csv,*/*"}
PRICE_SOURCE = "Yahoo Finance via yfinance: Close (split-adjusted, not dividend-adjusted)"


def yahoo_symbol(sym: str, overrides: Optional[Dict[str, str]] = None) -> str:
    return (overrides or {}).get(sym, f"{sym}.NS")


def _close_from(data: pd.DataFrame, ysym: str) -> Optional[pd.Series]:
    """Extract one ticker's Close from any yfinance download layout."""
    if data is None or data.empty:
        return None
    cols = data.columns
    if isinstance(cols, pd.MultiIndex):
        for lvl in range(cols.nlevels):
            if ysym in cols.get_level_values(lvl):
                sub = data.xs(ysym, axis=1, level=lvl)
                if isinstance(sub, pd.DataFrame) and "Close" in sub.columns:
                    return sub["Close"]
        return None
    return data["Close"] if "Close" in cols else None


def _to_long(close: pd.Series, sym: str) -> pd.DataFrame:
    c = close.dropna()
    c = c[c > 0]
    idx = pd.DatetimeIndex(c.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = pd.DataFrame({"trade_date": idx.normalize(), "nse_symbol": sym, "close": c.values.astype(float)})
    return df.drop_duplicates("trade_date", keep="last")


def download_prices(tickers: List[str], start: str, end_inclusive: str, yf_download: Callable,
                    overrides: Optional[Dict[str, str]] = None, batch: int = 20, pause: float = 2.0,
                    retries: int = 3, log=print) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (long prices, per-ticker fetch report)."""
    end_excl = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    got: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    def run(syms):
        ys = [yahoo_symbol(s, overrides) for s in syms]
        data = yf_download(ys, start=start, end=end_excl, auto_adjust=False, actions=False,
                           group_by="ticker", progress=False, threads=True)
        for s, y in zip(syms, ys):
            c = _close_from(data, y)
            if c is not None and c.dropna().size:
                got[s] = _to_long(c, s)

    for i in range(0, len(tickers), batch):
        part = tickers[i:i + batch]
        try:
            run(part)
        except Exception as e:  # rate limit / network: retried one by one below
            log(f"batch {i // batch + 1} failed: {str(e)[:120]}")
        log(f"batch {i // batch + 1}: {sum(s in got for s in part)}/{len(part)} tickers")
        time.sleep(pause)
    for s in [t for t in tickers if t not in got]:
        for attempt in range(retries):
            try:
                run([s])
                if s in got:
                    break
            except Exception as e:
                errors[s] = str(e)[:200]
            time.sleep(pause * (attempt + 2))
    prices = pd.concat(got.values(), ignore_index=True) if got else pd.DataFrame(
        columns=["trade_date", "nse_symbol", "close"])
    rep = []
    for s in tickers:
        g = got.get(s)
        rep.append({"nse_symbol": s, "yahoo_symbol": yahoo_symbol(s, overrides),
                    "fetched": g is not None, "n_prices": 0 if g is None else len(g),
                    "first_date": None if g is None else g.trade_date.min(),
                    "last_date": None if g is None else g.trade_date.max(),
                    "error": errors.get(s, "" if g is not None else "no data returned - check symbol / add override")})
    return prices, pd.DataFrame(rep)


def first_trading_dates(tickers: List[str], yf_download: Callable, overrides=None, batch: int = 25,
                        pause: float = 2.0, log=print) -> pd.Series:
    """Earliest date in Yahoo's full history per ticker (used as first_trading_date; verify against
    NSE listing circulars for names listed inside the window)."""
    out = {}
    for i in range(0, len(tickers), batch):
        part = tickers[i:i + batch]
        ys = [yahoo_symbol(s, overrides) for s in part]
        try:
            data = yf_download(ys, period="max", interval="1mo", auto_adjust=False, actions=False,
                               group_by="ticker", progress=False, threads=True)
            for s, y in zip(part, ys):
                c = _close_from(data, y)
                if c is not None and c.dropna().size:
                    ts = pd.Timestamp(c.dropna().index.min())
                    out[s] = ts.tz_localize(None) if ts.tzinfo else ts
        except Exception as e:
            log(f"history batch {i // batch + 1} failed: {str(e)[:120]}")
        time.sleep(pause)
    return pd.Series(out, dtype="datetime64[ns]")


def listing_dates(prices: pd.DataFrame, start: str, history_first: Callable[[List[str]], pd.Series],
                  tolerance_days: int = 7) -> pd.Series:
    """Stocks whose daily history starts inside the window: first daily close = first trading date.
    Stocks already trading at the window start: earliest date of Yahoo's full (monthly) history."""
    first = prices.groupby("nse_symbol")["trade_date"].min()
    late = first[first > pd.Timestamp(start) + pd.Timedelta(days=tolerance_days)]
    early = [s for s in first.index if s not in late.index]
    hist = history_first(early) if early else pd.Series(dtype="datetime64[ns]")
    # if full history is unavailable, record the window start as an upper bound (still before any price used)
    hist = hist.reindex(early).fillna(pd.Timestamp(start))
    return pd.concat([late, hist])


def read_index_list(content: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(content))
    cols = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=cols)
    pick = lambda *names: next((c for c in df.columns if any(n in c for n in names)), None)
    return pd.DataFrame({"nse_symbol": df[pick("symbol")].astype(str).str.strip(),
                         "company_name": df[pick("company")].astype(str).str.strip() if pick("company") else None,
                         "sector": df[pick("industry", "sector")].astype(str).str.strip() if pick("industry", "sector") else None,
                         "isin": df[pick("isin")].astype(str).str.strip() if pick("isin") else None})


def fetch_index_lists(get: Callable[[str], bytes], local: Dict[str, Optional[bytes]] = None, log=print) -> Dict[str, pd.DataFrame]:
    """get(url) -> bytes. `local` holds already-uploaded copies (used first)."""
    out = {}
    for seg, (name, url) in INDEX_FILES.items():
        raw = (local or {}).get(seg)
        src = "uploaded file"
        if raw is None:
            try:
                raw = get(url)
                src = url
            except Exception as e:
                log(f"{name}: download failed ({str(e)[:100]}). Download it from niftyindices.com and upload it.")
                continue
        try:
            df = read_index_list(raw)
            df["segment"], df["source_index"], df["list_source"] = seg, name, src
            out[seg] = df
            log(f"{name}: {len(df)} constituents ({src})")
        except Exception as e:
            log(f"{name}: could not parse ({str(e)[:100]})")
    return out


def build_universe_master(tickers: List[str], lists: Dict[str, pd.DataFrame], first_dates: pd.Series,
                          as_of: str) -> pd.DataFrame:
    idx = pd.concat(lists.values(), ignore_index=True) if lists else pd.DataFrame(
        columns=["nse_symbol", "company_name", "sector", "isin", "segment", "source_index", "list_source"])
    idx = idx.drop_duplicates("nse_symbol")
    um = pd.DataFrame({"nse_symbol": tickers}).merge(idx, on="nse_symbol", how="left")
    um["first_trading_date"] = um.nse_symbol.map(first_dates)
    um["first_trading_date"] = pd.to_datetime(um["first_trading_date"]).dt.strftime("%Y-%m-%d")
    um["as_of_date"] = as_of
    um["source"] = um.apply(lambda r: f"{r.list_source if isinstance(r.list_source, str) else 'not in index files'}; "
                                      f"first_trading_date = earliest Yahoo Finance date", axis=1)
    return um[["nse_symbol", "company_name", "source_index", "segment", "sector", "isin", "first_trading_date",
               "as_of_date", "source"]]


def corrected_file(prices: pd.DataFrame) -> pd.DataFrame:
    d = prices.copy()
    d["trade_date"] = pd.to_datetime(d.trade_date).dt.strftime("%Y-%m-%d")
    d["source"] = PRICE_SOURCE
    d["import_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return d.sort_values(["nse_symbol", "trade_date"])[["trade_date", "nse_symbol", "close", "source", "import_timestamp"]]


def compare_with_raw(report: pd.DataFrame, raw_counts: pd.Series, raw_first: pd.Series) -> pd.DataFrame:
    """How the re-downloaded series relate to the supplied file (diagnostic)."""
    r = report.copy()
    r["n_prices_in_supplied_csv"] = r.nse_symbol.map(raw_counts)
    r["supplied_csv_first_date"] = r.nse_symbol.map(raw_first)
    r["count_difference"] = r.n_prices - r.n_prices_in_supplied_csv
    return r


# ----------------------------------------------------------------------------- factors (IIMA)
IIMA_PAGE = "https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/"
IIMA_DATA = "https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/DATA/"
IIMA_FILE = "{release}_FourFactors_and_Market_Returns_Monthly_SurvivorshipBiasAdjusted.csv"
IIMA_META = {"mkt_definition": "excess",
             "note": "IIMA column MF is the market premium (Rm - Rf); checked against the library's "
                     "'Market premium' table. RF = 91-day T-bill. Values are percent per month.",
             "source": "Agarwalla, Jacob & Varma, Fama French and Momentum Factors: Data Library for Indian "
                       "Market, IIM Ahmedabad (survivorship-bias adjusted, monthly)"}


def iima_candidate_urls(page_html: Optional[str], today: Optional[pd.Timestamp] = None, months_back: int = 24) -> List[str]:
    """Links to the monthly survivorship-bias-adjusted file: those found on the page first, then
    guesses for recent release months (newest first)."""
    import re
    urls = []
    if page_html:
        for m in re.findall(r'["\']([^"\']*FourFactors_and_Market_Returns_Monthly_SurvivorshipBiasAdjusted\.csv)', page_html):
            u = m if m.startswith("http") else IIMA_DATA + m.rsplit("/", 1)[-1]
            if u not in urls:
                urls.append(u)
    t = (today or pd.Timestamp.today()).to_period("M")
    for k in range(months_back):
        u = IIMA_DATA + IIMA_FILE.format(release=str(t - k))
        if u not in urls:
            urls.append(u)
    # newest release first (file names start with YYYY-MM)
    return sorted(urls, key=lambda u: u.rsplit("/", 1)[-1][:7], reverse=True)


def iima_to_factors(content: bytes) -> pd.DataFrame:
    """IIMA monthly file (Date, SMB, HML, WML, MF, RF in percent) -> factors_monthly.csv layout."""
    df = pd.read_csv(io.BytesIO(content), na_values=["NA", ""])
    df.columns = [c.strip() for c in df.columns]
    need = {"Date", "SMB", "HML", "MF"}
    if not need <= set(df.columns):
        raise ValueError(f"unexpected IIMA columns {list(df.columns)}")
    out = pd.DataFrame({"month": pd.to_datetime(df["Date"].astype(str)).dt.strftime("%Y-%m"),
                        "MKT": df["MF"], "SMB": df["SMB"], "HML": df["HML"]})
    for c in ("WML", "RF"):
        if c in df:
            out[c] = df[c]
    return out.dropna(subset=["MKT", "SMB", "HML"]).reset_index(drop=True)

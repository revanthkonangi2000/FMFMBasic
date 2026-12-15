"""Raw import of the supplied wide CSV (PRD 3.2, Appendix A.3).

The file is a single wide matrix: an unnamed Date column, 150 NSE ticker headers, a
repeated "Date"/"Close" metadata row, then one row per date. The date labels mix
formats (MM-DD-YYYY, M/D/YYYY for the observed block; DD-MM-YYYY for the 6-month
forecast block), so dates are resolved sequentially: of the valid readings of a label,
the one that keeps the calendar strictly ascending with the smallest gap is chosen.
A label that cannot be placed is quarantined - never guessed.

Nothing here repairs alignment. The import only parses, labels and reports.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Union

import numpy as np
import pandas as pd

_DATE_RE = re.compile(r"^\s*(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})\s*$")


@dataclass
class IngestResult:
    tickers: List[str]
    prices_long: pd.DataFrame          # row_number, raw_date, trade_date, date_format, block, nse_symbol, close
    quarantine: pd.DataFrame           # row_number, raw_date, reason, n_numeric_values
    report: pd.DataFrame               # check, value, status, detail
    file_sha256: str
    observed_first: Optional[pd.Timestamp] = None
    observed_last: Optional[pd.Timestamp] = None
    forecast_first: Optional[pd.Timestamp] = None
    forecast_last: Optional[pd.Timestamp] = None
    notes: List[str] = field(default_factory=list)


def _candidates(label: str):
    """All valid calendar readings of a date label as (date, format)."""
    m = _DATE_RE.match(label or "")
    if not m:
        # last resort: ISO with time / textual month
        try:
            ts = pd.Timestamp(label)
            return [(ts.date(), "ISO")]
        except Exception:
            return []
    a, b, c = m.group(1), m.group(3), m.group(4)
    out = []
    if len(a) == 4:  # YYYY-MM-DD
        try:
            out.append((date(int(a), int(b), int(c)), "YMD"))
        except ValueError:
            pass
        return out
    if len(c) == 2:
        c = "20" + c
    y = int(c)
    if a == b:  # day == month: both readings are the same calendar date
        try:
            return [(date(y, int(a), int(b)), "EITHER")]
        except ValueError:
            return []
    try:
        out.append((date(y, int(a), int(b)), "MDY"))
    except ValueError:
        pass
    try:
        out.append((date(y, int(b), int(a)), "DMY"))
    except ValueError:
        pass
    return out


def resolve_dates(labels: List[str], max_gap_days: int = 10):
    """Sequential disambiguation. Returns list of (date|None, format|None, status)."""
    n = len(labels)
    cands = [_candidates(x) for x in labels]
    # anchor the first label with the format of the first unambiguous label nearby
    lead_fmt = None
    for cs in cands[:60]:
        if len(cs) == 1 and cs[0][1] in ("MDY", "DMY", "YMD"):
            lead_fmt = cs[0][1]
            break
    out = []
    prev: Optional[date] = None
    for i in range(n):
        cs = cands[i]
        if not cs:
            out.append((None, None, "UNPARSEABLE" if labels[i] else "EMPTY"))
            continue
        if prev is None:
            pick = next((c for c in cs if c[1] == lead_fmt), cs[0])
            out.append((pick[0], pick[1], "OK"))
            prev = pick[0]
            continue
        forward = [(d, f) for d, f in cs if d > prev]
        if not forward:
            out.append((None, None, "NON_MONOTONIC_OR_DUPLICATE"))
            continue
        d, f = min(forward, key=lambda t: (t[0] - prev).days)
        status = "OK" if (d - prev).days <= max_gap_days else "LARGE_GAP"
        out.append((d, f, status))
        prev = d
    return out


def _read_text(source: Union[str, bytes, io.IOBase]) -> bytes:
    if isinstance(source, bytes):
        return source
    if hasattr(source, "read"):
        data = source.read()
        return data.encode() if isinstance(data, str) else data
    with open(source, "rb") as fh:
        return fh.read()


def ingest_wide_csv(source, observed_end: Optional[str] = None) -> IngestResult:
    raw = _read_text(source)
    sha = hashlib.sha256(raw).hexdigest()
    df = pd.read_csv(io.BytesIO(raw), header=None, dtype=object, keep_default_na=False)
    report: List[dict] = []

    def rep(check, value, status="INFO", detail=""):
        report.append({"check": check, "value": str(value), "status": status, "detail": detail})

    header = [str(x).strip() for x in df.iloc[0].tolist()]
    date_header = header[0]
    tickers = header[1:]
    rep("raw_shape_excluding_header", f"{df.shape[0] - 1} rows x {df.shape[1]} columns")
    rep("date_column_header", date_header or "(unnamed)",
        "WARN" if not date_header else "INFO",
        "Unnamed first column treated as the Date column" if not date_header else "")
    rep("ticker_columns", len(tickers))
    dups = sorted({t for t in tickers if tickers.count(t) > 1})
    rep("duplicate_tickers", len(dups), "FAIL" if dups else "PASS", ", ".join(dups))
    blanks = [i for i, t in enumerate(tickers) if not t]
    rep("blank_ticker_headers", len(blanks), "FAIL" if blanks else "PASS")

    body = df.iloc[1:].reset_index(drop=True)
    body.index = body.index + 2  # 1-based file line numbers (line 1 = header)

    # ---------------------------------------------------------------- metadata rows
    meta_mask = body[0].astype(str).str.strip().str.lower().eq("date") & body.iloc[:, 1:].apply(
        lambda r: r.astype(str).str.strip().str.lower().isin(["close", ""]).all(), axis=1)
    rep("metadata_rows_removed", int(meta_mask.sum()), "INFO",
        "Repeated 'Date' / 'Close' label row(s) - metadata, not observations")
    body = body[~meta_mask]

    values = body.iloc[:, 1:].apply(lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").str.strip()
                                                             .replace("", np.nan), errors="coerce"))
    values.columns = tickers
    nonblank_text = body.iloc[:, 1:].apply(lambda s: s.astype(str).str.strip().ne(""))
    nonblank_text.columns = tickers
    non_numeric = (nonblank_text & values.isna())
    rep("non_numeric_cells", int(non_numeric.values.sum()),
        "FAIL" if non_numeric.values.sum() else "PASS")
    n_numeric = values.notna().sum(axis=1)

    labels = body[0].astype(str).str.strip().tolist()
    resolved = resolve_dates(labels)
    q_rows = []
    keep_idx, keep_dates, keep_fmt = [], [], []
    for (line, lab, nnum), (d, fmt, status) in zip(zip(body.index, labels, n_numeric), resolved):
        if d is None:
            if nnum == 0 and status == "EMPTY":
                q_rows.append({"row_number": int(line), "raw_date": lab, "reason": "EMPTY_ROW",
                               "n_numeric_values": 0})
            else:
                reason = "UNDATED_ROW_WITH_PRICES" if status == "EMPTY" else status
                q_rows.append({"row_number": int(line), "raw_date": lab, "reason": reason,
                               "n_numeric_values": int(nnum)})
            continue
        if status == "LARGE_GAP":
            rep("large_calendar_gap", f"line {line}: {lab}", "WARN", "More than 10 days since previous label")
        keep_idx.append(line)
        keep_dates.append(pd.Timestamp(d))
        keep_fmt.append(fmt)
    quarantine = pd.DataFrame(q_rows, columns=["row_number", "raw_date", "reason", "n_numeric_values"])
    undated = quarantine[quarantine.reason == "UNDATED_ROW_WITH_PRICES"]
    rep("undated_rows_with_prices_quarantined", len(undated),
        "WARN" if len(undated) else "PASS",
        "; ".join(f"line {r.row_number}: {r.n_numeric_values} numeric prices" for r in undated.itertuples())
        or "No undated price rows")
    other_q = quarantine[~quarantine.reason.isin(["UNDATED_ROW_WITH_PRICES", "EMPTY_ROW"])]
    rep("unplaceable_date_rows_quarantined", len(other_q), "FAIL" if len(other_q) else "PASS")

    dated = values.loc[keep_idx].copy()
    dated.index = pd.DatetimeIndex(keep_dates, name="trade_date")
    fmt_s = pd.Series(keep_fmt, index=dated.index)
    raw_lab = pd.Series([labels[body.index.get_loc(i)] for i in keep_idx], index=dated.index)
    line_s = pd.Series(keep_idx, index=dated.index)

    # ---------------------------------------------------------------- observed / forecast split
    if observed_end:
        cut = pd.Timestamp(observed_end)
        rule = f"configured observed_end = {cut.date()}"
    else:
        # trailing run of D-M-Y labels marks the forecast block
        fm = fmt_s.tolist()
        j = len(fm)
        while j > 0 and fm[j - 1] in ("DMY", "EITHER"):
            j -= 1
        while j < len(fm) and fm[j] == "EITHER":   # an EITHER label at the seam stays observed
            j += 1
        cut = dated.index[j - 1] if j > 0 else dated.index[-1]
        rule = "auto-detected from the trailing D-M-Y date-format regime"
    block = np.where(dated.index <= cut, "OBSERVED", "FORECAST")
    block_s = pd.Series(block, index=dated.index)
    obs_idx = dated.index[block_s == "OBSERVED"]
    fc_idx = dated.index[block_s == "FORECAST"]
    rep("observed_forecast_split_rule", rule)
    rep("format_mix", ", ".join(f"{k}:{v}" for k, v in fmt_s.value_counts().items()), "INFO",
        "Mixed date-label formats resolved sequentially")
    if len(obs_idx):
        rep("observed_dates", len(obs_idx), "INFO",
            f"{obs_idx.min().date()} to {obs_idx.max().date()}, unique & ascending")
        fmts_obs = set(fmt_s[obs_idx])
        rep("observed_block_formats", ",".join(sorted(fmts_obs)))
    if len(fc_idx):
        rep("forecast_dates", len(fc_idx), "INFO", f"{fc_idx.min().date()} to {fc_idx.max().date()}")
        wk = (fc_idx.dayofweek >= 5).sum()
        rep("forecast_weekend_dates", int(wk), "WARN" if wk else "PASS")
        rep("forecast_calendar_note", "weekday calendar", "INFO",
            "Forecast dates follow a weekday calendar and may include NSE holidays (e.g. 25-Dec)")
    total_cells = dated.loc[obs_idx].size
    miss = int(dated.loc[obs_idx].isna().values.sum())
    rep("observed_missing_cells", miss, "WARN" if miss else "PASS",
        f"{miss / total_cells:.2%} of {total_cells} observed cells" if total_cells else "")
    if len(fc_idx):
        rep("forecast_missing_cells", int(dated.loc[fc_idx].isna().values.sum()))

    dated.columns.name = "nse_symbol"
    long = dated.stack().dropna().rename("close").reset_index()
    long.columns = ["trade_date", "nse_symbol", "close"]
    long["block"] = long["trade_date"].map(block_s)
    long["date_format"] = long["trade_date"].map(fmt_s)
    long["raw_date"] = long["trade_date"].map(raw_lab)
    long["row_number"] = long["trade_date"].map(line_s).astype(int)
    long = long[["row_number", "raw_date", "trade_date", "date_format", "block", "nse_symbol", "close"]]

    # quarantined undated-row values kept for audit in long form (no date assigned)
    if len(undated):
        qv = values.loc[undated.row_number.tolist()]
        rep("undated_row_tickers", ", ".join(qv.columns[qv.notna().any()].tolist()[:60]), "INFO",
            "Tickers with values in the quarantined undated row(s); no date is ever assigned")

    res = IngestResult(
        tickers=tickers, prices_long=long, quarantine=quarantine,
        report=pd.DataFrame(report, columns=["check", "value", "status", "detail"]),
        file_sha256=sha,
        observed_first=obs_idx.min() if len(obs_idx) else None,
        observed_last=obs_idx.max() if len(obs_idx) else None,
        forecast_first=fc_idx.min() if len(fc_idx) else None,
        forecast_last=fc_idx.max() if len(fc_idx) else None,
    )
    return res


def wide(prices_long: pd.DataFrame, block: Optional[str] = None) -> pd.DataFrame:
    """Pivot long prices to a date x ticker matrix by EXACT trade_date (never by row)."""
    df = prices_long if block is None else prices_long[prices_long["block"] == block]
    w = df.pivot_table(index="trade_date", columns="nse_symbol", values="close", aggfunc="first")
    w.index = pd.DatetimeIndex(w.index)
    return w.sort_index()

# NIFTY 150 universe · single optimised portfolio (Databricks)

Implements the *NIFTY150 Model Explainer v1.3 (Databricks)*: data audit and date-alignment gate →
time-series lab → CAPM / SML → FF5 and FF5+WML → correlation-aware selection (≤ 20 names) → **one**
long-only maximum-Sharpe portfolio → INR budget to whole shares → walk-forward backtest → hold-out test on
the 6-month forecast block. Runs as Databricks notebooks/Job over Unity Catalog Delta tables, tracked with
MLflow, plus a 10-page Databricks App.

> Research and education tool, not an investment recommendation system.

## What the supplied CSV does in this app

| Finding (matches explainer Appendix A) | Value |
|---|---|
| Observed block | 1,233 dates, 2-Dec-2021 → 2-Dec-2026 (M-D-Y labels) |
| Forecast block | 131 dates, 3-Dec-2026 → 3-Jun-2027 (D-M-Y labels), used as the hold-out test |
| Missing observed cells | 8,826 (4.77%); 104 complete series, 46 with gaps |
| Row-paste signature | 46 series start on 2-Dec-2021 and stop early (e.g. SWIGGY ₹456.00, VMM ₹111.93 on 2-Dec-2021) |
| Lead/lag diagnostic | 82 series line up better with the market shifted by ≥ 1 session in some window |
| Forecast block | SWIGGY non-positive for 64 sessions; 13 boundary jumps > 15%; forecast vol ≈ 1/7 of historical |

* **`strict` (default, as the PRD requires):** status **BLOCKED**. Data-quality pages work; returns,
  correlation, regressions, optimisation and backtesting are disabled.
* **`research_override` (explicit opt-in):** only the 65 series with no detected gap, shift, jump or history
  problem are analysed. Every page and table is labelled UNVERIFIED.
* **PASS:** run `notebooks/00b_fetch_corrected_prices` (re-downloads each ticker's own dated closes from
  Yahoo Finance plus the official NSE index lists and writes both files below), or upload `corrected/corrected_prices_long.csv` (each ticker's own Date/Close joined on exact
  dates) **and** a universe master with first-trading dates.

Nothing is ever shifted, filled or re-dated.

## Layout

```
databricks.yml               bundle: Job (6 tasks with an alignment-gate condition) + App
requirements-pipeline.txt    %pip requirements for the notebooks
notebooks/                   00_setup, 01_ingest_audit, 02_timeseries_lab, 03_capm_factors, 04_optimise, 05_backtest
app/                         Databricks App (Streamlit): app.py, app.yaml, requirements.txt
app/nifty150/                engine shared by notebooks, Job and App
data_templates/              header-correct companion templates (universe master pre-filled with the 150 symbols)
run_local.py                 full pipeline without Spark -> Parquet tables
tests/test_engine.py         pytest (synthetic fixtures + optional check on the supplied CSV)
```

## Deploy on Databricks

1. `databricks bundle deploy -t dev --var="warehouse_id=<sql-warehouse-id>"`
   (optionally `--var catalog=... --var schema=...`; a blank catalog means the workspace default). Set `NIFTY_CATALOG` in `app/app.yaml` to the catalog the notebooks print as "Using catalog".
2. Run `notebooks/00_setup` once to create the schema, volume and templates.
3. Upload the CSV to `/Volumes/<catalog>/<schema>/raw/Nifty50-50-50_Past5years - Sheet2.csv`. Add
   companion files under `raw/companion/` and a corrected file under `raw/corrected/` when available.
   You can also upload these from the App's Dashboard.
4. Run `notebooks/00b_fetch_corrected_prices` once to fix the dates, then
   `databricks bundle run nifty150_pipeline -t dev`
   (for research mode: `--params alignment_policy=research_override`).
5. `databricks bundle run nifty150_app -t dev`, then rerun `00_setup` with the widget
   `app_service_principal` set to the app's service-principal application ID, which grants UC access.

The App reads tables through the SQL warehouse. Optimisation-studio runs execute in the App and are
appended to `portfolio_runs` and related tables. **Run full pipeline** triggers the Job.

## Run locally

```bash
pip install -r app/requirements.txt
python run_local.py --csv "Nifty50-50-50_Past5years - Sheet2.csv" --out local_tables --policy research_override
cd app && NIFTY_STORE=local NIFTY_LOCAL_DIR=../local_tables streamlit run app.py
NIFTY_CSV="Nifty50-50-50_Past5years - Sheet2.csv" pytest -q tests
```

## Model choices (all in `nifty150/config.py`, saved with every run)

* Expected returns (pre-declared): μ = 0.5 × historical mean + 0.5 × model prior. The prior is CAPM
  (rf + β × 6% MRP), averaged with FF5-implied returns when factor data pass checks.
  Covariance: Ledoit-Wolf on synchronised daily returns × 252.
* Selection: forward selection by `score × (1 − max|ρ| with selected)`, with REDUNDANT
  (|ρ| ≥ 0.85), CLUSTER_FULL (3 per cluster) and SECTOR_FULL (5 per sector) screens; segment-coverage
  seeding when the master exists. Every decision goes to `selection_trace`.
* Optimiser: SciPy SLSQP max-Sharpe with 8 deterministic starts; long-only, Σw = 1, 10% stock cap, 25% sector
  cap and optional segment bands. Infeasibility is explained, never relaxed. No global-optimum claim.
* Budget: `floor(A·wᵢ / Pᵢ)`; names that cannot buy one share are removed one at a time and the weights
  re-optimised; never overspends; reports the residual cash and the minimum budget.
* Backtest: 36-month warm-up, expanding window, quarterly signals, next-session execution, 10/20/30/25 bps by
  segment, cash earns rf; benchmarks compared like-for-like (TRI vs TRI, price vs price).
* Assumptions to replace with real files: rf 6% p.a. (no risk-free file), an equal-weight universe market proxy
  (no NIFTY 500 file), and price-return only (no corporate-action file). Each is labelled wherever it is used.

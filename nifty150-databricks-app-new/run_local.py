"""Run the whole pipeline locally (no Spark) and write Parquet tables the App can read with
NIFTY_STORE=local.

    python run_local.py --csv "Nifty50-50-50_Past5years - Sheet2.csv" --out local_tables \
        --policy research_override --amount 1000000 [--companion-dir data/companion]

Companion files (optional) are read from --companion-dir by name:
    universe_master.csv, benchmarks.csv, risk_free.csv, factors_monthly.csv,
    corporate_actions.csv, corrected_prices_long.csv
"""

import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))

from nifty150.config import ModelConfig  # noqa: E402
from nifty150.pipeline import run_all  # noqa: E402
from nifty150.store import LocalStore  # noqa: E402

NAMES = ["universe_master", "benchmarks", "risk_free", "factors_monthly", "corporate_actions"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="local_tables")
    ap.add_argument("--policy", default="strict", choices=["strict", "research_override"])
    ap.add_argument("--amount", type=float, default=1_000_000)
    ap.add_argument("--companion-dir", default=None)
    ap.add_argument("--factor-mkt", default="unknown", choices=["raw", "excess", "unknown"])
    a = ap.parse_args()
    cfg = ModelConfig(alignment_policy=a.policy, investment_amount_inr=a.amount, factor_mkt_definition=a.factor_mkt)
    frames, corrected = {}, None
    if a.companion_dir:
        for n in NAMES:
            p = os.path.join(a.companion_dir, f"{n}.csv")
            if os.path.exists(p):
                frames[n] = pd.read_csv(p)
        p = os.path.join(a.companion_dir, "corrected_prices_long.csv")
        if os.path.exists(p):
            corrected = pd.read_csv(p)
    t0 = time.time()
    tables = run_all(a.csv, cfg, frames, corrected)
    LocalStore(a.out).write_all(tables)
    print(f"wrote {len(tables)} tables to {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

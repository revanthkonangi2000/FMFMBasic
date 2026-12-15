"""Model configuration. Every default below is a documented, configurable control
(PRD v1.3 sections 6-9), not a universal truth. The full config is saved with every run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

ALIGNMENT_POLICIES = ("strict", "research_override")


@dataclass
class ModelConfig:
    # ---------------------------------------------------------------- data window
    # Last observed (real) session. None = auto-detect from the date-format regime switch
    # between the observed block (US M/D/Y) and the forecast block (D-M-Y).
    observed_end: Optional[str] = "2026-12-02"
    # strict            : PRD A.3 - raw wide matrix is BLOCKED until a corrected long file passes.
    # research_override : explicit opt-in; analyse only series with no detected alignment
    #                     problem; every output is labelled UNVERIFIED.
    alignment_policy: str = "strict"

    # ---------------------------------------------------------------- data quality
    min_history_days: int = 504            # minimum real observations for eligibility (~2 years)
    lag_window: int = 126                  # rolling window for the lead/lag alignment diagnostic
    lag_step: int = 21
    lag_max: int = 5
    lag_improvement_threshold: float = 0.25  # corr(best lag) - corr(lag 0) that flags a shift
    jump_threshold: float = 0.30           # |daily return| treated as unexplained corporate action
    forecast_boundary_jump_threshold: float = 0.15

    # ---------------------------------------------------------------- units
    days_per_year: int = 252
    months_per_year: int = 12

    # ---------------------------------------------------------------- market / risk-free
    market_proxy_index: str = "NIFTY 500"
    rf_annual_assumption: float = 0.06     # used ONLY when no risk-free file is supplied (labelled)
    mrp_annual_assumption: float = 0.06    # market risk premium assumption for the CAPM prior

    # ---------------------------------------------------------------- expected returns (pre-declared)
    shrinkage_lambda: float = 0.5          # mu = (1-l)*historical + l*model-implied prior
    sensitivity_lambdas: Tuple[float, ...] = (0.25, 0.75)
    sensitivity_mrps: Tuple[float, ...] = (0.04, 0.08)

    # ---------------------------------------------------------------- correlation / selection
    corr_threshold: float = 0.85
    cluster_corr_level: float = 0.60       # names in one cluster correlate >= ~0.6 (average linkage)
    max_names_per_cluster: int = 3
    max_names_per_sector: int = 5
    rolling_corr_windows: Tuple[int, ...] = (63, 252)

    # ---------------------------------------------------------------- optimisation
    max_holdings: int = 20
    stock_cap: float = 0.10
    sector_cap: float = 0.25
    # optional bands e.g. {"LARGE": (0.3, 0.8), "MID": (0.1, 0.5), "SMALL": (0.0, 0.3)}
    segment_bands: Optional[Dict[str, Tuple[float, float]]] = None
    n_starts: int = 8
    seed: int = 42
    min_weight: float = 1e-4
    frontier_points: int = 25

    # ---------------------------------------------------------------- budget
    investment_amount_inr: float = 1_000_000.0

    # ---------------------------------------------------------------- backtest
    warmup_months: int = 36
    cost_bps: Dict[str, float] = field(
        default_factory=lambda: {"LARGE": 10.0, "MID": 20.0, "SMALL": 30.0, "UNMAPPED": 25.0}
    )
    cash_earns_rf: bool = True
    backtest_capital_inr: float = 10_000_000.0

    # ---------------------------------------------------------------- factors
    factor_units: str = "auto"             # auto | percent | decimal
    factor_mkt_definition: str = "unknown"  # raw | excess | unknown (unknown blocks FF regressions)
    min_factor_months: int = 36
    preferred_factor_months: int = 48

    # ------------------------------------------------------------------------
    def validate(self) -> None:
        if self.alignment_policy not in ALIGNMENT_POLICIES:
            raise ValueError(f"alignment_policy must be one of {ALIGNMENT_POLICIES}")
        if not (1 <= self.max_holdings <= 20):
            raise ValueError("max_holdings must be between 1 and 20 (PRD 8.1)")
        if not (0 < self.stock_cap <= 1) or not (0 < self.sector_cap <= 1):
            raise ValueError("stock_cap and sector_cap must be in (0, 1]")
        if self.investment_amount_inr <= 0:
            raise ValueError("investment amount must be a positive INR value")
        if self.factor_mkt_definition not in ("raw", "excess", "unknown"):
            raise ValueError("factor_mkt_definition must be raw | excess | unknown")
        if self.factor_units not in ("auto", "percent", "decimal"):
            raise ValueError("factor_units must be auto | percent | decimal")

    def to_dict(self) -> dict:
        d = asdict(self)
        if d.get("segment_bands"):
            d["segment_bands"] = {k: list(v) for k, v in d["segment_bands"].items()}
        d["sensitivity_lambdas"] = list(self.sensitivity_lambdas)
        d["sensitivity_mrps"] = list(self.sensitivity_mrps)
        d["rolling_corr_windows"] = list(self.rolling_corr_windows)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    def config_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        for k in ("sensitivity_lambdas", "sensitivity_mrps", "rolling_corr_windows"):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        if d.get("segment_bands"):
            d["segment_bands"] = {k: tuple(v) for k, v in d["segment_bands"].items()}
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_json(cls, s: str) -> "ModelConfig":
        return cls.from_dict(json.loads(s))

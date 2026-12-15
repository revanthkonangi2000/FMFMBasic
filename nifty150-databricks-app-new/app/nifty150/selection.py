"""Correlation-aware stock selection (PRD 7.3, 8.2).

Deterministic two-stage heuristic (the cardinality constraint makes the full problem
non-convex, so no global-optimum claim is made):

1. Candidates = eligible names with a positive estimated excess return (a long-only
   maximum-Sharpe portfolio cannot use the others; they are recorded, not hidden).
2. Coverage seeding: when a universe master exists, the best candidate of each cap segment
   is placed first, so more than one segment is represented when feasible.
3. Forward selection: at every step each remaining candidate is screened
      - REDUNDANT     |rho| with an already selected name >= corr_threshold
      - CLUSTER_FULL  its correlation cluster already holds max_names_per_cluster names
      - SECTOR_FULL   its sector already holds max_names_per_sector names
   and the admissible candidate with the highest correlation-adjusted score
      score_i * (1 - max |rho_i, selected|)      score_i = (mu_i - rf) / sigma_i
   is added. Ties break alphabetically. Stops at max_holdings or when no candidate is admissible.
Every decision is written to the selection trace.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import ModelConfig
from .estimates import Inputs


def select(inp: Inputs, cfg: ModelConfig, cluster_map: dict, master: Optional[pd.DataFrame] = None):
    vol = pd.Series(np.sqrt(np.diag(inp.cov.values)), index=inp.cov.index)
    score = ((inp.mu - inp.rf_annual) / vol).sort_index()
    corr = inp.corr
    sector = {}
    segment = {}
    if master is not None and len(master):
        m = master.set_index("nse_symbol")
        sector = m["sector"].fillna("UNMAPPED").to_dict()
        segment = m["segment"].dropna().to_dict()
    sec = lambda t: sector.get(t, "UNMAPPED")
    seg = lambda t: segment.get(t)
    clus = lambda t: cluster_map.get(t, -1)

    trace = []
    final_reason = {}
    for t in score.index:
        if not score[t] > 0:
            final_reason[t] = "NON_POSITIVE_EXPECTED_EXCESS_RETURN"
    cands = [t for t in score.index if score[t] > 0]
    selected: list = []

    def screen(t):
        if selected:
            rho = corr.loc[t, selected].abs()
            partner = rho.idxmax()
            mx = float(rho.max())
        else:
            partner, mx = None, 0.0
        if mx >= cfg.corr_threshold:
            return None, mx, partner, f"REDUNDANT with {partner} (|rho|={mx:.2f} >= {cfg.corr_threshold})"
        if sum(clus(s) == clus(t) for s in selected) >= cfg.max_names_per_cluster:
            return None, mx, partner, f"CLUSTER_FULL (cluster {clus(t)} has {cfg.max_names_per_cluster})"
        if sector and sec(t) != "UNMAPPED" and sum(sec(s) == sec(t) for s in selected) >= cfg.max_names_per_sector:
            return None, mx, partner, f"SECTOR_FULL ({sec(t)} has {cfg.max_names_per_sector})"
        return score[t] * (1 - mx), mx, partner, ""

    def add(t, step, adj, mx, partner, why):
        selected.append(t)
        new_cluster = sum(clus(s) == clus(t) for s in selected) == 1
        trace.append({"step": step, "nse_symbol": t, "action": "SELECTED", "score": score[t],
                      "adjusted_score": adj, "max_abs_corr_with_selected": mx, "most_correlated_selected": partner,
                      "cluster_id": clus(t), "sector": sec(t), "segment": seg(t),
                      "reason": why + ("; adds a new correlation cluster" if new_cluster else
                                       f"; cluster {clus(t)} already represented, still below caps")})

    step = 0
    # coverage seeding by segment
    if segment:
        for sgm in ("LARGE", "MID", "SMALL"):
            pool = [t for t in cands if seg(t) == sgm and t not in selected]
            pool = sorted(pool, key=lambda t: (-score[t], t))
            for t in pool:
                adj, mx, partner, why = screen(t)
                if adj is not None:
                    step += 1
                    add(t, step, adj, mx, partner, f"segment coverage seed: best admissible {sgm} name")
                    break
                if len(selected) >= cfg.max_holdings:
                    break

    while len(selected) < cfg.max_holdings:
        best = None
        for t in cands:
            if t in selected:
                continue
            adj, mx, partner, why = screen(t)
            if adj is None:
                final_reason[t] = why
                continue
            final_reason.pop(t, None)
            if best is None or adj > best[1] or (adj == best[1] and t < best[0]):
                best = (t, adj, mx, partner)
        if best is None:
            break
        step += 1
        add(best[0], step, best[1], best[2], best[3], "highest correlation-adjusted score")
    for t in cands:
        if t not in selected and t not in final_reason:
            final_reason[t] = f"NOT_REACHED (max_holdings={cfg.max_holdings} filled first)"
    rej = [{"step": None, "nse_symbol": t, "action": "NOT_SELECTED", "score": score[t], "adjusted_score": None,
            "max_abs_corr_with_selected": float(corr.loc[t, selected].abs().max()) if selected else None,
            "most_correlated_selected": corr.loc[t, selected].abs().idxmax() if selected else None,
            "cluster_id": clus(t), "sector": sec(t), "segment": seg(t), "reason": r}
           for t, r in sorted(final_reason.items())]
    return selected, pd.DataFrame(trace + rej)

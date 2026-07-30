"""Frozen hard-cohort eligibility and worst-regression selection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def worst_eligible_cohort_delta(
    cohort_metrics: pd.DataFrame,
    calibration: object,
) -> float:
    required = {
        "cohort_id",
        "total_delta",
        "official_rows",
        "operational_days",
        "bootstrap_day_blocks",
    }
    missing = sorted(required - set(cohort_metrics.columns))
    if missing:
        raise ValueError(f"cohort metrics missing columns: {missing}")
    cohort_metrics["hard_gate_eligible"] = (
        cohort_metrics["official_rows"].ge(
            int(calibration.minimum_cohort_official_rows)
        )
        & cohort_metrics["operational_days"].ge(
            int(calibration.minimum_cohort_operational_days)
        )
        & cohort_metrics["bootstrap_day_blocks"].ge(
            int(calibration.minimum_bootstrap_day_blocks)
        )
    )
    if "hard_gate_dimension" in cohort_metrics:
        cohort_metrics["hard_gate_eligible"] &= cohort_metrics[
            "hard_gate_dimension"
        ].astype(bool)
    eligible = cohort_metrics.loc[cohort_metrics["hard_gate_eligible"]]
    if eligible.empty:
        raise ValueError("no cohort satisfies the frozen hard-gate minimums")
    values = eligible["total_delta"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("eligible cohort delta is non-finite")
    return float(np.min(values))

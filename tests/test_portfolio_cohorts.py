from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from seawind_portfolio.cohorts import worst_eligible_cohort_delta


def test_worst_cohort_excludes_rows_below_frozen_minimums() -> None:
    rows = pd.DataFrame(
        [
            {
                "cohort_id": "too_small",
                "total_delta": -0.01,
                "official_rows": 119,
                "operational_days": 20,
                "bootstrap_day_blocks": 20,
            },
            {
                "cohort_id": "eligible",
                "total_delta": -0.003,
                "official_rows": 120,
                "operational_days": 15,
                "bootstrap_day_blocks": 15,
            },
        ]
    )
    calibration = SimpleNamespace(
        minimum_cohort_official_rows=120,
        minimum_cohort_operational_days=15,
        minimum_bootstrap_day_blocks=15,
    )

    worst = worst_eligible_cohort_delta(rows, calibration)

    assert worst == -0.003
    assert rows["hard_gate_eligible"].tolist() == [False, True]

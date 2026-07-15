from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diagnostics_gbdt_v5 import (
    audit_canonical_oof_keys,
    canonicalize_duplicate_oof,
    conditional_residual_correlation,
    daily_official_ficr_loss,
    ficr_class_disagreement,
    official_top_days,
    official_year_month,
)
from fixtures_gbdt_v5 import CAPACITY, duplicate_fold_fixture


def test_duplicate_timestamps_are_canonicalized_before_top_day_totals() -> None:
    frame = duplicate_fold_fixture()
    canonical = canonicalize_duplicate_oof(frame)
    assert len(canonical) == 2
    assert canonical.attrs["canonicalization_policy"] == "mean_prediction_for_duplicate_target_timestamp"
    top = official_top_days(frame, top_n=5)
    g1 = top.loc[top["target"] == "kpx_group_1"].iloc[0]
    assert g1["official_rows"] == 1
    assert g1["absolute_error_sum"] == pytest.approx(400.0)


def test_canonical_audit_reports_duplicates_and_conflicting_actuals() -> None:
    frame = duplicate_fold_fixture()
    audit = audit_canonical_oof_keys(frame)
    assert audit["duplicate_key_rows"] == 2
    assert audit["duplicate_keys"] == 1
    assert audit["conflicting_actual_keys"] == 0
    broken = frame.copy()
    broken.loc[1, "actual"] += 1.0
    assert audit_canonical_oof_keys(broken)["conflicting_actual_keys"] == 1


def test_official_monthly_metrics_exclude_below_ten_percent_rows() -> None:
    capacity = CAPACITY["kpx_group_1"]
    frame = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "fold_id": "G12-F3",
            "forecast_kst_dtm": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "actual": [0.05 * capacity, 0.50 * capacity],
            "prediction": [capacity, 0.55 * capacity],
        }
    )
    result = official_year_month(frame)
    assert result.loc[0, "official_rows"] == 1
    assert result.loc[0, "official_nmae"] == pytest.approx(0.05)
    assert result.loc[0, "official_ficr"] == pytest.approx(1.0)


def _prediction_fixture() -> pd.DataFrame:
    capacity = CAPACITY["kpx_group_1"]
    actual = np.full(4, 0.50 * capacity)
    timestamps = pd.date_range("2024-01-01", periods=4, freq="h")
    rows = []
    for run_id, rates in {
        "run_a": np.array([0.055, 0.065, 0.075, 0.085]),
        "run_b": np.array([0.065, 0.075, 0.085, 0.095]),
    }.items():
        for timestamp, truth, rate in zip(timestamps, actual, rates):
            rows.append(
                {
                    "run_id": run_id,
                    "target": "kpx_group_1",
                    "fold_id": "G12-F3",
                    "forecast_kst_dtm": timestamp,
                    "actual": truth,
                    "prediction": truth + rate * capacity,
                }
            )
    return pd.DataFrame(rows)


def test_ficr_disagreement_can_exist_with_high_residual_correlation() -> None:
    frame = _prediction_fixture()
    correlations = conditional_residual_correlation(frame, {"all": pd.Series(True, index=frame.index)})
    disagreement = ficr_class_disagreement(frame)
    assert correlations.loc[0, "residual_correlation"] == pytest.approx(1.0)
    assert disagreement.loc[0, "class_disagreement_rate"] > 0.0


def test_conditional_correlation_rejects_nonidentical_run_keys() -> None:
    frame = _prediction_fixture().drop(index=7)
    with pytest.raises(ValueError, match="identical target/timestamp keys"):
        conditional_residual_correlation(frame, {"all": pd.Series(True, index=frame.index)})


def test_daily_ficr_loss_uses_official_actual_weight() -> None:
    frame = _prediction_fixture().query("run_id == 'run_a'").copy()
    result = daily_official_ficr_loss(frame)
    assert result["official_rows"].sum() == 4
    assert result["actual_mass"].sum() == pytest.approx(frame["actual"].sum())
    assert result["ficr_loss_value"].sum() > 0.0

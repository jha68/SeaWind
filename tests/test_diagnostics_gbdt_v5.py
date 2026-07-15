from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from diagnostics_gbdt_v5 import (
    CAP_GRID,
    CONSTANT_CORRECTION_GRID,
    apply_frozen_policy,
    audit_canonical_oof_keys,
    canonicalize_duplicate_oof,
    conditional_residual_correlation,
    consensus_units,
    daily_official_ficr_loss,
    evaluate_oracle_policy,
    family_winner_map,
    ficr_class_disagreement,
    fit_linear_policy,
    generation_decomposition,
    official_top_days,
    official_year_month,
    select_constant_policy,
    ten_percent_generation_bin,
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


def _decomposition_fixture() -> pd.DataFrame:
    capacity = CAPACITY["kpx_group_1"]
    return pd.DataFrame(
        {
            "row_id": range(8),
            "target": "kpx_group_1",
            "fold_id": ["G12-F2"] * 4 + ["G12-F3"] * 4,
            "forecast_kst_dtm": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-01-02",
                    "2023-07-01",
                    "2023-07-02",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-07-01",
                    "2024-07-02",
                ]
            ),
            "actual": np.array([0.15, 0.25, 0.45, 0.65, 0.15, 0.25, 0.45, 0.65]) * capacity,
            "prediction": np.array([0.16, 0.27, 0.48, 0.69, 0.18, 0.29, 0.50, 0.72]) * capacity,
            "weather_regime": ["cold", "cold", "warm", "warm", "cold", "cold", "warm", "warm"],
            "scada_wind": np.arange(8, dtype=float),
        }
    )


def test_ten_percent_bins_reconcile_actual_mass() -> None:
    frame = _decomposition_fixture()
    bins = ten_percent_generation_bin(frame["actual"] / CAPACITY["kpx_group_1"])
    grouped = frame.assign(generation_bin=bins).groupby("generation_bin", observed=True)["actual"].sum()
    assert grouped.sum() == pytest.approx(frame["actual"].sum())
    assert {"10_20", "20_30", "40_50", "60_70"}.issubset(set(bins.astype(str)))


@pytest.mark.parametrize(
    "mode",
    ["same_fold_other_months", "cold_season", "same_calendar_month_cross_fold", "matched_cf_weather"],
)
def test_generation_decomposition_uses_frozen_baseline_rules(mode: str) -> None:
    frame = _decomposition_fixture()
    focus = frame["forecast_kst_dtm"].dt.to_period("M").astype(str).eq("2024-01")
    result = generation_decomposition(frame, focus, mode)
    assert result["focus_rows"] == 2
    assert result["baseline_rows"] > 0
    assert abs(result["reconciliation_error"]) < 1e-12
    assert "scada_wind" not in result["matching_features"]


def test_consensus_counts_raw_family_and_independent_clusters() -> None:
    run_table = pd.DataFrame(
        {"run_id": ["cat_a", "cat_b", "lgb_a"], "family": ["cat", "cat", "lgb"]}
    )
    residual_corr = pd.DataFrame(
        {
            "run_a": ["cat_a", "cat_a", "cat_b"],
            "run_b": ["cat_b", "lgb_a", "lgb_a"],
            "residual_correlation": [0.999, 0.80, 0.82],
        }
    )
    result = consensus_units(run_table, residual_corr).iloc[0]
    assert result["raw_run_count"] == 3
    assert result["family_count"] == 2
    assert result["independent_cluster_count"] == 2


def test_family_winner_map_scores_identical_mask() -> None:
    frame = _prediction_fixture().rename(columns={"run_id": "family"})
    winners = family_winner_map(frame, {"all": pd.Series(True, index=frame.index)})
    assert winners.loc[0, "winner_family"] == "run_a"
    assert winners.loc[0, "cohort"] == "all"


def test_cheap_policy_is_selected_on_inner_and_frozen_on_outer() -> None:
    capacity = CAPACITY["kpx_group_1"]
    inner = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "actual": np.full(20, 0.50 * capacity),
            "prediction": np.full(20, 0.585 * capacity),
        }
    )
    policy = select_constant_policy(inner, 0.03, CONSTANT_CORRECTION_GRID)
    assert policy["delta_fraction"] < 0
    outer = inner.copy()
    first = apply_frozen_policy(outer, policy)
    changed_labels = outer.copy()
    changed_labels["actual"] = 0.20 * capacity
    second = apply_frozen_policy(changed_labels, policy)
    assert first["applied_delta"].tolist() == pytest.approx(second["applied_delta"].tolist())
    assert policy == select_constant_policy(inner, 0.03, CONSTANT_CORRECTION_GRID)


def test_oracle_and_linear_policy_use_common_cap() -> None:
    capacity = CAPACITY["kpx_group_1"]
    frame = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "actual": np.linspace(0.2, 0.8, 30) * capacity,
            "prediction": np.linspace(0.27, 0.87, 30) * capacity,
        }
    )
    oracle = evaluate_oracle_policy(frame, 0.02)
    linear = fit_linear_policy(frame, 0.02)
    assert oracle["cap_fraction"] == 0.02
    corrected = apply_frozen_policy(frame, linear)
    assert corrected["applied_delta"].abs().max() <= 0.02 * capacity + 1e-12
    assert CAP_GRID == (0.01, 0.02, 0.03)

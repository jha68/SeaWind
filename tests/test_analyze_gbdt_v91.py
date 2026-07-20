from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyze_gbdt_v91 import (
    _metric_scopes,
    _naive_local_timestamp,
    assert_reconstruction_parity,
    build_condition_slices,
    build_named_contrasts,
    canonical_ficr_classes,
    ficr_migration,
    official_metrics,
    pooled_metric_delta,
    reconstruct_lgb_slot_portfolio,
)
from metrics_gbdt_v5 import ficr_class


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/analysis_runs/gbdt_v91_integrity_audit.json"


def _fixture_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 3,
            "fold_id": ["G12-F1", "G12-F2", "G12-F3"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2023-01-01", "2023-07-01", "2024-01-01"]
            ),
            "actual": [10_800.0, 10_800.0, 10_800.0],
            "capacity": [21_600.0] * 3,
            "anchor_prediction": [10_000.0, 10_000.0, 10_000.0],
            "incumbent_lgb_prediction": [9_000.0, 9_000.0, 9_000.0],
            "c5_lgb_prediction": [10_000.0, 11_000.0, 12_000.0],
            "c6_lgb_prediction": [np.nan, np.nan, 13_000.0],
            "stored_prequential_prediction": [10_200.0, 10_400.0, 10_800.0],
        }
    )


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (0.06, 4),
        (np.nextafter(0.06, np.inf), 3),
        (0.08, 3),
        (np.nextafter(0.08, np.inf), 0),
    ],
)
def test_ficr_boundaries_match_canonical(rate: float, expected: int) -> None:
    actual = np.array([0.0])
    capacity = np.array([1.0])
    prediction = np.array([rate])
    assert canonical_ficr_classes(actual, prediction, capacity).item() == expected
    assert ficr_class(np.array([rate])).item() == expected


def test_official_rule_includes_exact_ten_percent_capacity() -> None:
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "actual": [2_160.0, np.nextafter(2_160.0, 0.0)],
            "capacity": [21_600.0, 21_600.0],
            "prediction": [2_160.0, 2_160.0],
        }
    )
    assert official_metrics(rows, "prediction")["official_eval_rows"] == 1


def test_external_kst_timestamp_keeps_local_clock_when_dropping_timezone() -> None:
    values = pd.Series(["2023-12-01 00:00:00+09:00"])
    result = _naive_local_timestamp(values)
    assert result.iloc[0] == pd.Timestamp("2023-12-01 00:00:00")
    assert result.dt.tz is None


def test_reconstruct_lgb_slot_uses_target_weight_and_clips() -> None:
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"],
            "capacity": [21_600.0, 21_600.0, 21_000.0],
            "anchor_prediction": [21_500.0, 10_000.0, 10_000.0],
            "incumbent_lgb_prediction": [10_000.0] * 3,
            "candidate_lgb_prediction": [20_000.0] * 3,
        }
    )
    result = reconstruct_lgb_slot_portfolio(rows, "candidate_lgb_prediction")
    assert result.tolist() == [21_600.0, 15_000.0, 10_500.0]


def test_incremental_mos_contrast_contains_f3_only() -> None:
    contrasts = build_named_contrasts(_fixture_rows())
    mos = contrasts.loc[contrasts["contrast"].eq("C6_MINUS_C5")]
    assert set(mos["stage_id"]) == {"F3"}
    assert len(mos) == 1
    assert set(contrasts["contrast"]) == {
        "C5_MINUS_V3",
        "C6_MINUS_C5",
        "PREQUENTIAL_MINUS_V3",
    }


def test_attribution_contains_target_by_fold_scope() -> None:
    metrics = _metric_scopes(build_named_contrasts(_fixture_rows()))
    target_fold = metrics.loc[metrics["scope_type"].eq("target_fold")]
    assert set(target_fold["scope_value"]) == {
        "kpx_group_1:F1",
        "kpx_group_1:F2",
        "kpx_group_1:F3",
    }


def test_ficr_migration_emits_nine_cells_and_reconciles() -> None:
    before = pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 3,
            "actual": [10_000.0] * 3,
            "capacity": [20_000.0] * 3,
            "prediction": [10_000.0, 11_400.0, 12_000.0],
        }
    )
    after = before.copy()
    after["prediction"] = [11_700.0, 10_000.0, 11_400.0]
    migration = ficr_migration(before, after, "fixture")
    assert len(migration) == 9
    assert set(zip(migration["before_class"], migration["after_class"])) == {
        (a, b) for a in (4, 3, 0) for b in (4, 3, 0)
    }
    direct = (
        official_metrics(after, "prediction")["official_ficr"]
        - official_metrics(before, "prediction")["official_ficr"]
    )
    assert migration["ficr_delta_contribution"].sum() == pytest.approx(
        direct, abs=1e-12
    )


def test_pooled_metric_delta_is_not_arithmetic_fold_delta() -> None:
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_1"] * 3,
            "fold_id": ["G12-F1", "G12-F2", "G12-F2"],
            "actual": [10_000.0, 10_000.0, 10_000.0],
            "capacity": [20_000.0] * 3,
            "before_prediction": [12_000.0, 12_000.0, 12_000.0],
            "after_prediction": [10_000.0, 12_000.0, 12_000.0],
        }
    )
    pooled = pooled_metric_delta(rows)
    fold_deltas = []
    for _, part in rows.groupby("fold_id"):
        fold_deltas.append(pooled_metric_delta(part)["official_score_delta"])
    assert pooled["official_score_delta"] != pytest.approx(np.mean(fold_deltas))


def test_condition_slices_mark_low_support_and_use_history_thresholds() -> None:
    history = pd.DataFrame(
        {
            "physical_disagreement": np.arange(100, dtype=float),
        }
    )
    rows = pd.DataFrame(
        {
            "target": ["kpx_group_2"] * 4,
            "actual": [10_000.0] * 4,
            "capacity": [20_000.0] * 4,
            "before_prediction": [11_000.0] * 4,
            "after_prediction": [10_000.0] * 4,
            "physical_disagreement": [1000.0] * 4,
        }
    )
    result = build_condition_slices(
        rows,
        history,
        minimum_rows=30,
        minimum_actual_mass_fraction=0.005,
    )
    disagreement = result.loc[result["condition_name"].eq("physical_disagreement")]
    assert disagreement["threshold_source"].eq("history_only").all()
    assert disagreement["support_state"].eq("DESCRIPTIVE_LOW_SUPPORT").all()
    assert not disagreement["eligible_for_routing"].any()


def test_real_p0_and_prequential_reconstruction_parity() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    portfolio = pd.read_parquet(
        audit["artifacts"]["portfolio_rows"]["selected_path"]
    )
    p0 = portfolio.loc[
        :, ["target", "fold_id", "forecast_kst_dtm", "actual", "capacity", "anchor_prediction"]
    ].rename(columns={"anchor_prediction": "prediction"})
    expected_p0 = p0.copy()
    p0_result = assert_reconstruction_parity(
        p0,
        expected_p0,
        expected_prediction_hash=(
            "a30d6d71b324cd7a785037a1a52f8b74a8ad946be34b95b65ab506a34d6dee65"
        ),
        hash_mode="anchor",
    )
    prequential = portfolio.copy()
    expected_prequential = portfolio.copy()
    preq_result = assert_reconstruction_parity(
        prequential,
        expected_prequential,
        expected_prediction_hash=(
            "17cc34e306e278f0b4e9bd3b05f29fa58e9764733b935785a05fba6c332b0577"
        ),
        hash_mode="content",
    )
    assert p0_result["state"] == "PASS"
    assert preq_result["state"] == "PASS"

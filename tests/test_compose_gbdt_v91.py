from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from compose_gbdt_v91 import (
    apply_exploratory_screen,
    build_decision_axes,
    compose_candidate,
    compose_s1_g3_mos_off,
    evaluate_composition_catalog,
    external_policy_lgb,
)
from gbdt_v91 import V91Candidate


def _rows() -> pd.DataFrame:
    targets = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
    records = []
    for target in targets:
        capacity = 21_000.0 if target.endswith("3") else 21_600.0
        for stage, c5, c6 in (
            ("F1", 12_000.0, np.nan),
            ("F2", 13_000.0, np.nan),
            ("F3", 14_000.0, 15_000.0),
        ):
            records.append(
                {
                    "target": target,
                    "fold_id": ("G3-" if target.endswith("3") else "G12-") + stage,
                    "stage_id": stage,
                    "forecast_kst_dtm": pd.Timestamp(
                        {"F1": "2023-01-01", "F2": "2023-07-01", "F3": "2024-01-01"}[stage]
                    ),
                    "actual": 10_000.0,
                    "capacity": capacity,
                    "anchor_prediction": 10_000.0,
                    "incumbent_lgb_prediction": 10_000.0,
                    "c5_lgb_prediction": c5,
                    "c6_lgb_prediction": c6,
                }
            )
    return pd.DataFrame(records)


def _candidate(
    candidate_id: str,
    *,
    g1: str = "external_policy",
    g2: str = "incumbent",
    g3: str = "external_policy",
    lam: float | None = None,
    cap: float | None = None,
    effective: float | None = None,
) -> V91Candidate:
    return V91Candidate(
        candidate_id=candidate_id,
        g1_policy=g1,
        g2_policy=g2,
        g3_policy=g3,
        g2_lambda=lam,
        g2_lgb_delta_cap_capacity=cap,
        effective_portfolio_delta_cap_capacity=effective,
    )


def test_external_policy_uses_c5_on_f1_f2_and_c6_on_f3() -> None:
    rows = _rows()
    result = external_policy_lgb(rows)
    assert result.loc[rows.stage_id.eq("F1")].eq(12_000.0).all()
    assert result.loc[rows.stage_id.eq("F2")].eq(13_000.0).all()
    assert result.loc[rows.stage_id.eq("F3")].eq(15_000.0).all()


def test_p1_keeps_g2_exactly_at_anchor() -> None:
    rows = _rows()
    result = compose_candidate(rows, _candidate("P1"))
    assert result.loc[rows.target.eq("kpx_group_2")].eq(10_000.0).all()


def test_p2_applies_quarter_lgb_delta_before_half_weight() -> None:
    rows = _rows()
    candidate = _candidate("P2", g2="shrink_lgb_component", lam=0.25)
    result = compose_candidate(rows, candidate)
    g2_f3 = rows.target.eq("kpx_group_2") & rows.stage_id.eq("F3")
    # LGB delta=5000, shrink=1250, frozen G2 slot=0.50 => portfolio +625.
    assert result.loc[g2_f3].item() == pytest.approx(10_625.0)


def test_p3_caps_lgb_delta_at_one_percent_before_half_weight() -> None:
    rows = _rows()
    candidate = _candidate(
        "P3",
        g2="cap_lgb_component_delta",
        cap=0.01,
        effective=0.005,
    )
    result = compose_candidate(rows, candidate)
    g2_f3 = rows.target.eq("kpx_group_2") & rows.stage_id.eq("F3")
    assert result.loc[g2_f3].item() == pytest.approx(10_108.0)
    assert (
        (result.loc[rows.target.eq("kpx_group_2")] - 10_000.0).abs()
        <= 0.005 * 21_600.0 + 1e-12
    ).all()


def test_p3_cap_guard_allows_only_machine_roundoff_at_kwh_scale() -> None:
    rows = pd.DataFrame(
        [
            {
                "target": "kpx_group_2",
                "fold_id": "G12-F1",
                "stage_id": "F1",
                "forecast_kst_dtm": pd.Timestamp("2023-02-23 07:00:00"),
                "actual": 10_000.0,
                "capacity": 21_600.0,
                "anchor_prediction": 16_373.919799371271,
                "incumbent_lgb_prediction": 15_913.419658947503,
                "c5_lgb_prediction": 16_413.90224523992,
                "c6_lgb_prediction": np.nan,
            }
        ]
    )
    candidate = _candidate(
        "P3", g2="cap_lgb_component_delta", cap=0.01, effective=0.005
    )
    prediction = compose_candidate(rows, candidate)
    assert prediction.item() == pytest.approx(16_481.919799371273)


def test_s1_disables_only_g3_f3_mos_and_is_not_primary() -> None:
    rows = _rows()
    sensitivity = compose_s1_g3_mos_off(rows)
    g3_f3 = rows.target.eq("kpx_group_3") & rows.stage_id.eq("F3")
    g1_f3 = rows.target.eq("kpx_group_1") & rows.stage_id.eq("F3")
    assert sensitivity.loc[g3_f3].item() == pytest.approx(10_200.0)
    assert sensitivity.loc[g1_f3].item() == pytest.approx(11_000.0)


def test_composition_metrics_include_target_fold_and_four_primary_candidates() -> None:
    rows = _rows()
    catalog = (
        _candidate("P0", g1="incumbent", g2="incumbent", g3="incumbent"),
        _candidate("P1"),
        _candidate("P2", g2="shrink_lgb_component", lam=0.25),
        _candidate("P3", g2="cap_lgb_component_delta", cap=0.01, effective=0.005),
    )
    metrics = evaluate_composition_catalog(rows, catalog)
    assert set(metrics.candidate_id) == {"P0", "P1", "P2", "P3"}
    assert set(metrics.loc[metrics.scope_type.eq("target_fold"), "scope_value"]) == {
        f"kpx_group_{group}:{stage}"
        for group in (1, 2, 3)
        for stage in ("F1", "F2", "F3")
    }
    assert metrics["selection_eligible"].all()


def test_screen_prefers_g2_preserving_p2_over_p1_when_both_survive() -> None:
    contract = SimpleNamespace(
        exploratory_screen={
            "f2_total_min": 0.0,
            "f3_total_min": 0.0,
            "pooled_total_min": 0.0003,
            "pooled_ficr_min": 0.0,
            "pooled_one_minus_nmae_min": -0.0003,
            "worst_target_min": -0.0005,
            "worst_hard_cohort_min": -0.001,
            "g2_2023_12_total_min": -0.0005,
            "g2_2023_12_ficr_min": -0.001,
            "volume_abs_max": 0.05,
        }
    )
    metrics = pd.DataFrame(
        [
            {"candidate_id": candidate, "scope_type": scope, "scope_value": value,
             "official_score_delta": score, "official_ficr_delta": ficr,
             "official_one_minus_nmae_delta": nmae, "prediction_volume_ratio": volume,
             "max_abs_portfolio_correction_rate": 0.01}
            for candidate, score in (("P1", 0.001), ("P2", 0.0008), ("P3", -0.001))
            for scope, value, ficr, nmae, volume in (
                ("fold", "F2", score, 0.0, 1.0),
                ("fold", "F3", score, 0.0, 1.0),
                ("pooled_confirmatory", "F2_F3", score, 0.0, 1.0),
                ("target", "kpx_group_1", score, 0.0, 1.0),
                ("hard_cohort", "g2_2023_12", score, 0.0, 1.0),
                ("all", "all", score, 0.0, 1.0),
            )
        ]
    )
    result = apply_exploratory_screen(metrics, contract)
    assert result["selected_primary_candidate"] == "P2"


def test_decision_axes_do_not_treat_g2_december_as_mos_evidence() -> None:
    attribution = pd.DataFrame(
        [
            {"contrast": "C6_MINUS_C5", "scope_type": "fold", "scope_value": "F3", "official_score_delta": 0.003, "official_ficr_delta": 0.006},
            {"contrast": "C6_MINUS_C5", "scope_type": "target_fold", "scope_value": "kpx_group_1:F3", "official_score_delta": 0.008, "official_ficr_delta": 0.015},
            {"contrast": "C6_MINUS_C5", "scope_type": "target_fold", "scope_value": "kpx_group_2:F3", "official_score_delta": 0.001, "official_ficr_delta": 0.002},
            {"contrast": "C6_MINUS_C5", "scope_type": "target_fold", "scope_value": "kpx_group_3:F3", "official_score_delta": -0.0007, "official_ficr_delta": -0.0013},
            {"contrast": "C5_MINUS_V3", "scope_type": "hard_cohort", "scope_value": "g2_2023_12", "official_score_delta": -0.003, "official_ficr_delta": -0.007},
        ]
    )
    contract = SimpleNamespace(
        routing_gate={
            "mos_globally_harmful": {"combination": "ANY", "f3_total_max": -0.0003, "f3_ficr_max": -0.0006},
            "mos_target_scope_regression": {"combination": "ANY", "worst_target_f3_total_max": -0.0005, "worst_target_f3_ficr_max": -0.001},
            "chronology_not_applicable": {"C6_MINUS_C5": ("g2_2023_12",)},
        }
    )
    axes = build_decision_axes(
        attribution,
        {"selected_primary_candidate": "P2", "candidates": {}},
        contract,
    )
    assert axes["mos_transfer_state"] == "F3_GLOBAL_PASS_TARGET_SCOPED"
    assert axes["mos_safe_targets"] == ["kpx_group_1", "kpx_group_2"]
    assert axes["mos_regressed_targets"] == ["kpx_group_3"]
    assert axes["g2_2023_12_attribution"] == "C5_INTERACTION_NOT_C6_MOS"

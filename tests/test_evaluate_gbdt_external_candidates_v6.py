from __future__ import annotations

import pandas as pd

from evaluate_gbdt_external_candidates_v6 import (
    classify_stage_role,
    component_delta,
    decide_promotion,
    fixed_slot_predictions,
    resolve_stage_catalog,
)


def _selection_metrics() -> pd.DataFrame:
    rows = []
    for fold, first_delta, second_delta in (
        ("F1", 0.002, 0.001),
        ("F2", 0.001, 0.003),
        ("F3", -0.010, 0.020),
    ):
        for order, (candidate, delta) in enumerate(
            (("candidate_a", first_delta), ("candidate_b", second_delta))
        ):
            rows.append(
                {
                    "candidate": candidate,
                    "block_id": candidate.removeprefix("candidate_"),
                    "target": "kpx_group_1",
                    "source_family": "GEFS",
                    "fold_id": fold,
                    "official_score_delta": delta,
                    "ficr_delta": delta * 2,
                    "integrity_pass": True,
                    "volume_guard_pass": True,
                    "catalog_order": order,
                }
            )
    return pd.DataFrame(rows)


def test_f2_selection_cannot_change_when_f2_or_f3_metrics_change() -> None:
    metrics = _selection_metrics()
    before = resolve_stage_catalog(metrics, ("F1",), "F2")
    mutated = metrics.copy()
    mutated.loc[
        mutated["fold_id"].isin(["F2", "F3"]), "official_score_delta"
    ] = 99.0

    assert resolve_stage_catalog(mutated, ("F1",), "F2") == before


def test_f3_selection_cannot_change_when_f3_metrics_change() -> None:
    metrics = _selection_metrics()
    before = resolve_stage_catalog(metrics, ("F1", "F2"), "F3")
    mutated = metrics.copy()
    mutated.loc[
        mutated["fold_id"].eq("F3"), "official_score_delta"
    ] = 99.0

    assert resolve_stage_catalog(mutated, ("F1", "F2"), "F3") == before


def _oof(predictions: dict[str, float]) -> pd.DataFrame:
    rows = []
    for index, (target, prediction) in enumerate(predictions.items()):
        rows.append(
            {
                "target": target,
                "fold_id": "F1",
                "forecast_kst_dtm": pd.Timestamp("2024-01-01")
                + pd.Timedelta(hours=index),
                "actual": 100.0,
                "prediction": prediction,
            }
        )
    return pd.DataFrame(rows)


def test_fixed_slot_replacement_changes_only_candidate_target() -> None:
    ensemble = _oof(
        {"kpx_group_1": 10.0, "kpx_group_2": 20.0, "kpx_group_3": 30.0}
    )
    lgb = _oof(
        {"kpx_group_1": 12.0, "kpx_group_2": 22.0, "kpx_group_3": 32.0}
    )
    candidate = _oof({"kpx_group_3": 42.0})
    candidate["forecast_kst_dtm"] = ensemble.loc[
        ensemble["target"].eq("kpx_group_3"), "forecast_kst_dtm"
    ].to_numpy()

    result = fixed_slot_predictions(
        ensemble,
        lgb,
        candidate,
        {"kpx_group_1": 0.2, "kpx_group_2": 0.5, "kpx_group_3": 0.05},
    )

    assert result.loc[
        result["target"].ne("kpx_group_3"), "prediction"
    ].tolist() == [10.0, 20.0]
    assert result.loc[
        result["target"].eq("kpx_group_3"), "prediction"
    ].item() == 30.5


def test_component_delta_uses_identical_target_fold_keys() -> None:
    anchor = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["F1", "F1"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2024-01-01 00:00", "2024-01-01 01:00"]
            ),
            "actual": [3000.0, 4000.0],
            "prediction": [1000.0, 1000.0],
        }
    )
    candidate = anchor.copy()
    candidate["prediction"] = [3000.0, 4000.0]

    result = component_delta(candidate, anchor)

    assert len(result) == 1
    assert result.iloc[0]["target"] == "kpx_group_1"
    assert result.iloc[0]["fold_id"] == "F1"
    assert result.iloc[0]["official_score_delta"] > 0


def test_direct_promotion_requires_both_stage_selection_and_f3_materiality() -> None:
    row = {
        "selected_f2": True,
        "selected_f3": True,
        "f2_official_score_delta": 0.0001,
        "f3_official_score_delta": 0.0004,
        "f3_ficr_delta": 0.0002,
        "f3_one_minus_nmae_delta": -0.0002,
        "f3_fixed_slot_score_delta": 0.0001,
        "worst_hard_cohort_delta": -0.001,
        "volume_shift": 0.02,
        "ficr_class_disagreement": 0.0,
        "source_state": "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
    }

    assert decide_promotion(row) == "SURVIVE_DIRECT"
    assert decide_promotion({**row, "selected_f2": False}) == "STOP"
    assert decide_promotion({**row, "f3_official_score_delta": 0.0001}) == "STOP"


def test_warn_sensitive_source_cannot_become_primary_survivor() -> None:
    row = {
        "selected_f2": True,
        "selected_f3": True,
        "f2_official_score_delta": 0.01,
        "f3_official_score_delta": 0.01,
        "f3_ficr_delta": 0.01,
        "f3_one_minus_nmae_delta": 0.01,
        "f3_fixed_slot_score_delta": 0.01,
        "worst_hard_cohort_delta": 0.01,
        "volume_shift": 0.0,
        "ficr_class_disagreement": 0.0,
        "source_state": "WARN_SENSITIVE",
    }

    assert decide_promotion(row) == "WARN_SENSITIVE_LOCAL_ONLY"


def test_stage_role_distinguishes_confirmed_and_new_f3_lineages() -> None:
    assert classify_stage_role(True, True) == "CONFIRMABLE_BLOCK"
    assert classify_stage_role(True, False) == "F2_ONLY"
    assert classify_stage_role(False, True) == "EXPLORATORY_NEXT_LINEAGE"
    assert classify_stage_role(False, False) == "NOT_SELECTED"

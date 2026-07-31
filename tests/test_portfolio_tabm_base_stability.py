from __future__ import annotations

import pandas as pd

from seawind_portfolio.tabm_base_stability import (
    build_dual_run_specs,
    dual_expected_slots,
    evaluate_tabm_dual_stability,
    matched_cutoff_replay,
    normalize_dual_parent,
)


def test_dual_run_specs_preserve_frozen_cutoff_and_gap_contract() -> None:
    specs = build_dual_run_specs()

    assert [spec.fold_id for spec in specs] == [
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "R1",
        "R2",
        "R3",
        "R4",
    ]
    assert specs[0].protocol_id == "canonical"
    assert specs[0].training_cutoff == specs[0].valid_start
    assert specs[-1].protocol_id == "recent"
    assert specs[-1].training_cutoff == (
        specs[-1].valid_start - pd.Timedelta(hours=24)
    )
    assert all(spec.valid_start < spec.valid_end for spec in specs)


def test_dual_parent_uses_final_prediction_and_exact_protocol_keys() -> None:
    timestamp = pd.Timestamp("2024-07-01 00:00", tz="Asia/Seoul")
    canonical = pd.DataFrame(
        {
            "protocol_id": ["canonical", "canonical"],
            "target": ["kpx_group_1", "kpx_group_2"],
            "fold_id": ["C5", "C5"],
            "forecast_kst_dtm": [timestamp, timestamp],
            "final_prediction": [1.5, 2.5],
        }
    )
    recent = canonical.assign(
        protocol_id="recent",
        fold_id="R2",
        final_prediction=[3.5, 4.5],
    )

    parent = normalize_dual_parent(canonical, recent)

    assert parent.columns.tolist() == [
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "prediction",
    ]
    assert set(parent["protocol_id"]) == {"canonical", "recent"}
    assert parent["prediction"].tolist() == [1.5, 2.5, 3.5, 4.5]
    assert not parent.duplicated(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    ).any()


def test_dual_parent_rejects_mixed_protocol_or_duplicate_keys() -> None:
    timestamp = pd.Timestamp("2024-07-01 00:00", tz="Asia/Seoul")
    canonical = pd.DataFrame(
        {
            "protocol_id": ["recent"],
            "target": ["kpx_group_1"],
            "fold_id": ["C5"],
            "forecast_kst_dtm": [timestamp],
            "final_prediction": [1.5],
        }
    )
    recent = canonical.assign(fold_id="R2")

    try:
        normalize_dual_parent(canonical, recent)
    except ValueError as error:
        assert "canonical" in str(error)
    else:  # pragma: no cover - assertion aid
        raise AssertionError("mixed protocol parent must be rejected")


def test_dual_batch_contract_has_parent_and_candidate_per_protocol() -> None:
    slots = dual_expected_slots(
        parent_policy_id="parent",
        candidate_policy_id="candidate",
    )

    assert len(slots) == 4
    assert {
        (slot.candidate_policy_id, slot.protocol_id, slot.fold_id)
        for slot in slots
    } == {
        ("parent", "canonical", "C1,C2,C3,C4,C5"),
        ("candidate", "canonical", "C1,C2,C3,C4,C5"),
        ("parent", "recent", "R1,R2,R3,R4"),
        ("candidate", "recent", "R1,R2,R3,R4"),
    }


def test_dual_evaluation_reports_protocol_and_unweighted_stability_mean() -> None:
    timestamps = pd.date_range(
        "2024-07-01 01:00",
        periods=24,
        freq="h",
        tz="Asia/Seoul",
    )
    parent_parts = []
    candidate_parts = []
    context_parts = []
    label_parts = []
    for protocol_id, fold_id in (("canonical", "C5"), ("recent", "R2")):
        for target, capacity in (
            ("kpx_group_1", 100.0),
            ("kpx_group_2", 120.0),
        ):
            actual = capacity * 0.5
            parent_parts.append(
                pd.DataFrame(
                    {
                        "protocol_id": protocol_id,
                        "target": target,
                        "fold_id": fold_id,
                        "forecast_kst_dtm": timestamps,
                        "prediction": actual - 2.0,
                    }
                )
            )
            context_parts.append(
                pd.DataFrame(
                    {
                        "protocol_id": protocol_id,
                        "target": target,
                        "fold_id": fold_id,
                        "forecast_kst_dtm": timestamps,
                        "capacity": capacity,
                    }
                )
            )
            label_parts.append(
                pd.DataFrame(
                    {
                        "protocol_id": protocol_id,
                        "target": target,
                        "fold_id": fold_id,
                        "forecast_kst_dtm": timestamps,
                        "actual": actual,
                        "is_official": True,
                    }
                )
            )
        candidate_parts.append(
            pd.DataFrame(
                {
                    "protocol_id": protocol_id,
                    "target": "kpx_group_1",
                    "fold_id": fold_id,
                    "forecast_kst_dtm": timestamps,
                    "model_raw_prediction": 49.5,
                    "preclip_prediction": 49.5,
                    "final_prediction": 49.5,
                    "clipping_delta": 0.0,
                    "fallback_reason": "NONE",
                }
            )
        )

    _, _, report, diagnostics = evaluate_tabm_dual_stability(
        pd.concat(parent_parts, ignore_index=True),
        pd.concat(candidate_parts, ignore_index=True),
        pd.concat(context_parts, ignore_index=True),
        pd.concat(label_parts, ignore_index=True),
        primary_target="kpx_group_1",
    )

    assert set(report["protocols"]) == {"canonical", "recent"}
    assert report["independent_confirmation_count"] == 0
    expected = 0.5 * (
        report["protocols"]["canonical"]["portfolio"]["total_delta"]
        + report["protocols"]["recent"]["portfolio"]["total_delta"]
    )
    assert report["dual_selection"]["portfolio_delta"] == expected
    assert set(diagnostics) == {"monthly", "volume", "transition"}


def test_matched_cutoff_replay_requires_exact_common_predictions() -> None:
    timestamp = pd.date_range(
        "2023-07-01", periods=2, freq="h", tz="Asia/Seoul"
    )
    nested = pd.DataFrame(
        {
            "target": "kpx_group_1",
            "forecast_kst_dtm": timestamp,
            "model_raw_prediction": [1.0, 2.0],
            "preclip_prediction": [1.0, 2.0],
            "final_prediction": [1.0, 2.0],
            "clipping_delta": [0.0, 0.0],
        }
    )
    dual = nested.assign(fold_id="C1")

    result = matched_cutoff_replay(nested, dual, fold_id="C1")

    assert result["row_count"] == 2
    assert result["max_abs_difference"] == 0.0
    assert result["passed"] is True

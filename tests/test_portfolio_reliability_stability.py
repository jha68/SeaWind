from __future__ import annotations

from pathlib import Path

import pandas as pd

from seawind_portfolio.reliability_contract import load_reliability_config
from seawind_portfolio.reliability_stability import (
    collapse_nested_history,
    run_reliability_dual_stability,
)

CONFIG = load_reliability_config(
    Path("configs/portfolio_t2_g1_seasonal_reliability_v1.json")
)


def _prediction(
    *,
    fold_id: str,
    timestamp: str,
    correction: float,
    protocol_id: str = "nested",
) -> dict[str, object]:
    return {
        "protocol_id": protocol_id,
        "target": "kpx_group_1",
        "fold_id": fold_id,
        "forecast_kst_dtm": pd.Timestamp(timestamp, tz="Asia/Seoul"),
        "anchor_prediction": 20.0,
        "raw_correction": correction,
        "bounded_correction": correction,
        "effective_correction": correction,
        "preclip_prediction": 20.0 + correction,
        "final_prediction": 20.0 + correction,
        "clipping_delta": 0.0,
    }


def test_collapse_nested_history_uses_latest_stage_without_double_counting():
    timestamp = "2024-01-02 01:00"
    source = pd.DataFrame(
        [
            _prediction(
                fold_id="G12-F1",
                timestamp=timestamp,
                correction=1.0,
            ),
            _prediction(
                fold_id="G12-F2",
                timestamp=timestamp,
                correction=2.0,
            ),
            _prediction(
                fold_id="G12-F3",
                timestamp=timestamp,
                correction=3.0,
            ),
        ]
    )

    result = collapse_nested_history(source)

    assert len(result) == 1
    assert result.iloc[0]["fold_id"] == "G12-F3"
    assert result.iloc[0]["bounded_correction"] == 3.0


def test_dual_stability_fits_only_rows_before_each_validation_cutoff(
):
    history_rows = []
    context_rows = []
    label_rows = []
    for index, timestamp in enumerate(
        pd.date_range(
            "2023-03-01 01:00",
            periods=24 * 10,
            freq="h",
            tz="Asia/Seoul",
        )
    ):
        history_rows.append(
            _prediction(
                fold_id="G12-F1",
                timestamp=str(timestamp),
                correction=2.0,
            )
        )
        context_rows.append(
            {
                "protocol_id": "nested",
                "target": "kpx_group_1",
                "fold_id": "G12-F1",
                "forecast_kst_dtm": timestamp,
                "capacity": 100.0,
                "operational_day_id": str(
                    (timestamp - pd.Timedelta(hours=1)).date()
                ),
                "parent_cf": 0.2,
            }
        )
        label_rows.append(
            {
                "training_protocol_id": "canonical",
                "training_fold_id": "C1",
                "protocol_id": "nested",
                "target": "kpx_group_1",
                "fold_id": "G12-F1",
                "forecast_kst_dtm": timestamp,
                "actual_cf": 0.22,
                "is_official": True,
            }
        )
    current = pd.DataFrame(
        [
            _prediction(
                protocol_id="canonical",
                fold_id="C1",
                timestamp="2023-04-01 01:00",
                correction=2.0,
            )
        ]
    )
    current_context = pd.DataFrame(
        [
            {
                "protocol_id": "canonical",
                "target": "kpx_group_1",
                "fold_id": "C1",
                    "forecast_kst_dtm": pd.Timestamp(
                    "2023-04-01 01:00",
                    tz="Asia/Seoul",
                ),
                "capacity": 100.0,
            }
        ]
    )
    selection = {
        "status": "SURVIVOR_FROZEN",
        "candidate_policy_id": "P1",
        "frozen_policy_hash": "abc",
        "target_scope": ["kpx_group_1"],
        "base_component_variant": "R2_BAYESIAN_RIDGE",
        "reliability_formula": "RIDGE_CLOSED_FORM_ZERO_TO_ONE",
        "prior_reliability": 0.5,
        "prior_equivalent_rows": 168,
        "minimum_season_official_rows": 168,
        "minimum_season_operational_days": 7,
        "correction_cap_cf": 0.025,
    }
    protocol = {
        "dual_protocol": {
            "role": "POST_FREEZE_STABILITY_GUARD",
            "independent_confirmation_count": 0,
            "canonical": {
                "gap_hours": 0,
                "windows_half_open": [
                    [
                        "C1",
                        "2023-04-01T00:00:00+09:00",
                        "2023-04-02T00:00:00+09:00",
                    ]
                ],
            },
            "recent": {
                "gap_hours": 24,
                "windows_half_open": [],
            },
        }
    }

    prediction, diagnostics = run_reliability_dual_stability(
        pd.DataFrame(history_rows),
        pd.DataFrame(context_rows),
        pd.DataFrame(label_rows),
        current,
        current_context,
        CONFIG,
        selection,
        protocol,
        protocols=("canonical",),
    )

    assert prediction["protocol_id"].tolist() == ["canonical"]
    assert prediction["fold_id"].tolist() == ["C1"]
    assert prediction.iloc[0]["effective_correction"] > 0.0
    assert diagnostics.iloc[0]["history_max_timestamp"] < diagnostics.iloc[0][
        "training_cutoff"
    ]
    assert diagnostics.iloc[0]["independent_confirmation_count"] == 0


def test_dual_stability_rejects_current_rows_outside_frozen_window(
):
    selection = {
        "status": "SURVIVOR_FROZEN",
        "candidate_policy_id": "P1",
        "frozen_policy_hash": "abc",
        "target_scope": ["kpx_group_1"],
        "base_component_variant": "R2_BAYESIAN_RIDGE",
        "reliability_formula": "RIDGE_CLOSED_FORM_ZERO_TO_ONE",
        "prior_reliability": 0.5,
        "prior_equivalent_rows": 168,
        "minimum_season_official_rows": 168,
        "minimum_season_operational_days": 7,
        "correction_cap_cf": 0.025,
    }
    protocol = {
        "dual_protocol": {
            "role": "POST_FREEZE_STABILITY_GUARD",
            "independent_confirmation_count": 0,
            "canonical": {
                "gap_hours": 0,
                "windows_half_open": [
                    [
                        "C1",
                        "2023-07-01T00:00:00+09:00",
                        "2023-07-02T00:00:00+09:00",
                    ]
                ],
            },
            "recent": {
                "gap_hours": 24,
                "windows_half_open": [],
            },
        }
    }
    current = pd.DataFrame(
        [
            _prediction(
                protocol_id="canonical",
                fold_id="C1",
                timestamp="2023-07-03 01:00",
                correction=2.0,
            )
        ]
    )
    current_context = pd.DataFrame(
        [
            {
                "protocol_id": "canonical",
                "target": "kpx_group_1",
                "fold_id": "C1",
                "forecast_kst_dtm": pd.Timestamp(
                    "2023-07-03 01:00",
                    tz="Asia/Seoul",
                ),
                "capacity": 100.0,
            }
        ]
    )

    try:
        history = pd.DataFrame(
            [
                _prediction(
                    fold_id="G12-F1",
                    timestamp="2023-01-01 01:00",
                    correction=2.0,
                )
            ]
        )
        run_reliability_dual_stability(
            history,
            pd.DataFrame(
                columns=[
                    "protocol_id",
                    "target",
                    "fold_id",
                    "forecast_kst_dtm",
                ]
            ),
            pd.DataFrame(
                columns=[
                    "training_protocol_id",
                    "training_fold_id",
                    "protocol_id",
                    "target",
                    "fold_id",
                    "forecast_kst_dtm",
                ]
            ),
            current,
            current_context,
            CONFIG,
            selection,
            protocol,
            protocols=("canonical",),
        )
    except ValueError as error:
        assert "key coverage" in str(error) or "validation" in str(error)
    else:
        raise AssertionError("out-of-window prediction was accepted")

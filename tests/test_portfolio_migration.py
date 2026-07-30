from __future__ import annotations

import pandas as pd
import pytest

from seawind_portfolio.migration import (
    direct_ficr_delta,
    ficr_transition_matrix,
    reconstructed_ficr_delta,
    target_volume_delta,
)


def scored_predictions(predictions: list[float]) -> pd.DataFrame:
    transitions = [
        (50.0, predictions[0]),
        (50.0, predictions[1]),
        (50.0, predictions[2]),
        (50.0, predictions[3]),
        (50.0, predictions[4]),
        (50.0, predictions[5]),
        (50.0, predictions[6]),
        (50.0, predictions[7]),
        (50.0, predictions[8]),
    ]
    return pd.DataFrame(
        {
            "protocol_id": "nested",
            "target": "G1",
            "fold_id": "F2",
            "forecast_kst_dtm": pd.date_range(
                "2024-01-01 01:00", periods=9, freq="h", tz="Asia/Seoul"
            ),
            "actual": [actual for actual, _ in transitions],
            "capacity": 100.0,
            "is_official": True,
            "final_prediction": [prediction for _, prediction in transitions],
        }
    )


def test_migration_reconstructs_direct_ficr_delta() -> None:
    parent = scored_predictions([50, 57, 59, 55, 57, 60, 59, 57, 50])
    candidate = scored_predictions([50, 57, 59, 55, 57, 60, 55, 57, 59])

    transition = ficr_transition_matrix(parent, candidate)

    assert set(transition["transition"]) == {
        "4->4",
        "4->3",
        "4->0",
        "3->4",
        "3->3",
        "3->0",
        "0->4",
        "0->3",
        "0->0",
    }
    assert transition["row_count"].sum() == 9
    assert abs(
        reconstructed_ficr_delta(transition)
        - direct_ficr_delta(parent, candidate)
    ) <= 1e-12


def test_transition_matrix_reports_actual_and_capacity_mass() -> None:
    parent = scored_predictions([50] * 9)
    candidate = scored_predictions([59] * 9)
    transition = ficr_transition_matrix(parent, candidate)
    moved = transition.loc[transition["transition"] == "4->0"].iloc[0]

    assert moved["row_count"] == 9
    assert moved["actual_sum"] == 450.0
    assert moved["capacity_sum"] == 900.0


def test_volume_delta_uses_all_rows_and_reports_official_auxiliary() -> None:
    parent = scored_predictions([50] * 9)
    parent.loc[0, "actual"] = 5.0
    parent.loc[0, "is_official"] = False
    candidate = parent.copy()
    candidate["final_prediction"] += 5.0

    result = target_volume_delta(candidate, parent).iloc[0]

    assert result["all_row_volume_delta"] == pytest.approx(0.1)
    assert result["official_row_volume_delta"] == pytest.approx(0.1)


def test_migration_requires_exact_aligned_labels() -> None:
    parent = scored_predictions([50] * 9)
    candidate = scored_predictions([50] * 9)
    candidate.loc[0, "actual"] = 51.0

    with pytest.raises(ValueError, match="label parity"):
        ficr_transition_matrix(parent, candidate)

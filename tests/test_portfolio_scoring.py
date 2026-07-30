from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metrics_gbdt_v5 import summarize_official_metrics
from seawind_portfolio.scoring import ficr_unit_price, score_by_target, score_official


def evaluation_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    timestamp = pd.Timestamp("2024-01-01 01:00", tz="Asia/Seoul")
    specifications = (
        ("kpx_group_1", 100.0, 5.0, 5.0, False),
        ("kpx_group_1", 100.0, 10.0, 16.0, True),
        ("kpx_group_1", 100.0, 50.0, 58.0, True),
        ("kpx_group_2", 200.0, 100.0, 112.0, True),
        ("kpx_group_2", 200.0, 100.0, 116.0, True),
        ("kpx_group_2", 200.0, 100.0, 118.0, True),
    )
    for index, (target, capacity, actual, prediction, official) in enumerate(
        specifications
    ):
        rows.append(
            {
                "protocol_id": "nested",
                "target": target,
                "fold_id": "F2",
                "forecast_kst_dtm": timestamp + pd.Timedelta(hours=index),
                "actual": actual,
                "capacity": capacity,
                "is_official": official,
                "final_prediction": prediction,
            }
        )
    return pd.DataFrame(rows)


def test_ficr_boundaries_are_inclusive() -> None:
    assert ficr_unit_price(np.array([0.06, 0.060000001, 0.08, 0.080000001])).tolist() == [
        4,
        3,
        3,
        0,
    ]


def test_official_mask_is_audited_and_nonofficial_rows_are_excluded() -> None:
    metrics = score_official(evaluation_frame())
    assert metrics.official_eval_rows == 5

    tampered = evaluation_frame()
    tampered.loc[0, "is_official"] = True
    with pytest.raises(ValueError, match="official mask"):
        score_official(tampered)


def test_portfolio_score_uses_row_mean_nmae_and_actual_weighted_ficr() -> None:
    frame = evaluation_frame()
    official = frame.loc[frame["is_official"]]
    rates = np.abs(official["final_prediction"] - official["actual"]) / official[
        "capacity"
    ]
    expected_nmae = float(rates.mean())
    units = ficr_unit_price(rates.to_numpy())
    expected_ficr = float(
        np.sum(official["actual"].to_numpy() * units)
        / np.sum(official["actual"].to_numpy() * 4.0)
    )

    metrics = score_official(frame)

    assert metrics.official_nmae == pytest.approx(expected_nmae)
    assert metrics.official_one_minus_nmae == pytest.approx(1.0 - expected_nmae)
    assert metrics.official_ficr == pytest.approx(expected_ficr)
    assert metrics.official_total == pytest.approx(
        0.5 * (1.0 - expected_nmae) + 0.5 * expected_ficr
    )


def test_target_metrics_regress_to_existing_scorer() -> None:
    frame = evaluation_frame()
    actual = score_by_target(frame)
    for target, rows in frame.groupby("target"):
        legacy = summarize_official_metrics(
            rows.rename(columns={"final_prediction": "prediction"})[
                ["target", "actual", "capacity", "prediction"]
            ]
        )
        assert actual[target].official_one_minus_nmae == pytest.approx(
            legacy["official_one_minus_nmae"], abs=1e-12
        )
        assert actual[target].official_ficr == pytest.approx(
            legacy["official_ficr"], abs=1e-12
        )
        assert actual[target].official_total == pytest.approx(
            legacy["official_score"], abs=1e-12
        )


def test_score_rejects_unclipped_or_nonfinite_prediction() -> None:
    above_capacity = evaluation_frame()
    above_capacity.loc[1, "final_prediction"] = 101.0
    with pytest.raises(ValueError, match="clipped"):
        score_official(above_capacity)

    nonfinite = evaluation_frame()
    nonfinite.loc[1, "actual"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        score_official(nonfinite)


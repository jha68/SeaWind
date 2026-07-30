from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from seawind_portfolio.submissions import assert_submission_parity


def files(tmp_path: Path) -> tuple[Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    timestamps = pd.to_datetime(["2025-01-01 01:00", "2025-01-01 02:00"])
    sample = pd.DataFrame(
        {
            "forecast_id": ["forecast_0001", "forecast_0002"],
            "forecast_kst_dtm": timestamps,
            "kpx_group_1": [0.0, 0.0],
            "kpx_group_2": [0.0, 0.0],
        }
    )
    submission = sample.copy()
    submission["kpx_group_1"] = [14.431201044074181, 20.0]
    submission["kpx_group_2"] = [30.0, 40.0]
    prediction = pd.DataFrame(
        {
            "forecast_kst_dtm": list(
                timestamps.tz_localize("Asia/Seoul")
            )
            * 2,
            "target": ["kpx_group_1", "kpx_group_1", "kpx_group_2", "kpx_group_2"],
            "final_prediction": [14.431201044074181, 20.0, 30.0, 40.0],
            "capacity": [100.0, 100.0, 100.0, 100.0],
        }
    )
    sample_path = tmp_path / "sample.csv"
    submission_path = tmp_path / "submission.csv"
    prediction_path = tmp_path / "prediction.parquet"
    sample.to_csv(sample_path, index=False)
    submission.to_csv(submission_path, index=False)
    prediction.to_parquet(prediction_path, index=False)
    return prediction_path, submission_path, sample_path


def test_submission_manifest_requires_row_order_and_value_parity(tmp_path: Path) -> None:
    prediction, submission, sample = files(tmp_path)
    manifest = assert_submission_parity(prediction, submission, sample)

    assert manifest.test_prediction_artifact_id
    assert manifest.sample_submission_key_hash == manifest.submission_row_key_hash
    assert manifest.submission_csv_sha256


def test_submission_row_reorder_is_rejected(tmp_path: Path) -> None:
    prediction, submission, sample = files(tmp_path)
    frame = pd.read_csv(submission).iloc[::-1]
    frame.to_csv(submission, index=False)

    with pytest.raises(ValueError, match="row order"):
        assert_submission_parity(prediction, submission, sample)


def test_submission_value_and_capacity_clipping_parity_are_rejected(
    tmp_path: Path,
) -> None:
    prediction, submission, sample = files(tmp_path)
    frame = pd.read_csv(submission)
    frame.loc[0, "kpx_group_1"] = 11.0
    frame.to_csv(submission, index=False)
    with pytest.raises(ValueError, match="value parity"):
        assert_submission_parity(prediction, submission, sample)

    prediction, submission, sample = files(tmp_path / "second")
    artifact = pd.read_parquet(prediction)
    artifact.loc[0, "final_prediction"] = 101.0
    artifact.to_parquet(prediction, index=False)
    with pytest.raises(ValueError, match="capacity clipping"):
        assert_submission_parity(prediction, submission, sample)

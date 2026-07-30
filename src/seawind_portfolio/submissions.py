"""Submission row-order, value, and capacity parity audit."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .hashing import file_sha256
from .jsonio import canonical_json_bytes


@dataclass(frozen=True)
class SubmissionManifest:
    test_prediction_artifact_id: str
    sample_submission_key_hash: str
    submission_row_key_hash: str
    submission_value_hash: str
    submission_csv_sha256: str
    submission_builder_code_hash: str


def _key_records(frame: pd.DataFrame) -> list[dict[str, str]]:
    return [
        {
            "forecast_id": str(row.forecast_id),
            "forecast_kst_dtm": pd.Timestamp(row.forecast_kst_dtm).isoformat(),
        }
        for row in frame.itertuples(index=False)
    ]


def _hash_json(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _submission_time(series: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(series, errors="raise")
    if timestamps.dt.tz is None:
        return timestamps
    return timestamps.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)


def assert_submission_parity(
    test_artifact: Path,
    submission: Path,
    sample_submission: Path,
) -> SubmissionManifest:
    prediction = pd.read_parquet(test_artifact)
    submitted = pd.read_csv(submission, float_precision="round_trip")
    sample = pd.read_csv(sample_submission)
    if list(submitted.columns) != list(sample.columns):
        raise ValueError("submission columns do not match sample submission")
    if len(submitted) != len(sample):
        raise ValueError("submission row count does not match sample submission")
    key_columns = ["forecast_id", "forecast_kst_dtm"]
    if submitted.duplicated(key_columns).any():
        raise ValueError("submission has duplicate row keys")
    sample_keys = sample.loc[:, key_columns].copy()
    submitted_keys = submitted.loc[:, key_columns].copy()
    sample_keys["forecast_kst_dtm"] = _submission_time(
        sample_keys["forecast_kst_dtm"]
    )
    submitted_keys["forecast_kst_dtm"] = _submission_time(
        submitted_keys["forecast_kst_dtm"]
    )
    if not submitted_keys.equals(sample_keys):
        raise ValueError("submission row order or key parity failed")

    required = {"forecast_kst_dtm", "target", "final_prediction", "capacity"}
    missing = sorted(required - set(prediction.columns))
    if missing:
        raise ValueError(f"test prediction artifact missing columns: {missing}")
    if prediction.duplicated(["forecast_kst_dtm", "target"]).any():
        raise ValueError("test prediction artifact has duplicate keys")
    values = prediction["final_prediction"].to_numpy(dtype=np.float64)
    capacity = prediction["capacity"].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(values).all()
        or not np.isfinite(capacity).all()
        or np.any(capacity <= 0.0)
        or np.any(values < 0.0)
        or np.any(values > capacity)
    ):
        raise ValueError("test prediction capacity clipping parity failed")
    normalized = prediction.copy()
    normalized["forecast_kst_dtm"] = _submission_time(
        normalized["forecast_kst_dtm"]
    )
    wide = normalized.pivot(
        index="forecast_kst_dtm",
        columns="target",
        values="final_prediction",
    )
    target_columns = [
        column for column in sample.columns if column not in key_columns
    ]
    missing_targets = sorted(set(target_columns) - set(wide.columns))
    if missing_targets:
        raise ValueError(
            f"test prediction artifact missing submission targets: {missing_targets}"
        )
    expected = wide.reindex(sample_keys["forecast_kst_dtm"]).loc[:, target_columns]
    if expected.isna().any().any():
        raise ValueError("test prediction artifact has missing submission keys")
    submitted_values = submitted.loc[:, target_columns].to_numpy(dtype=np.float64)
    if not np.array_equal(
        submitted_values,
        expected.to_numpy(dtype=np.float64),
    ):
        raise ValueError("submission value parity failed")

    sample_key_hash = _hash_json(_key_records(sample_keys))
    submission_key_hash = _hash_json(_key_records(submitted_keys))
    value_hash = _hash_json(
        {
            "columns": target_columns,
            "values": submitted_values.tolist(),
        }
    )
    artifact_hash = file_sha256(test_artifact)
    return SubmissionManifest(
        test_prediction_artifact_id=f"{test_artifact.stem}_{artifact_hash[:16]}",
        sample_submission_key_hash=sample_key_hash,
        submission_row_key_hash=submission_key_hash,
        submission_value_hash=value_hash,
        submission_csv_sha256=file_sha256(submission),
        submission_builder_code_hash=file_sha256(Path(__file__)),
    )

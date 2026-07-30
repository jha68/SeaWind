from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.hashing import canonical_content_hash, file_sha256
from seawind_portfolio.predictions import PREDICTION_KEY, PREDICTION_SCHEMA


def prediction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "protocol_id": ["nested", "nested"],
            "target": ["G1", "G1"],
            "fold_id": ["F2", "F2"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2024-01-01 01:00", "2024-01-01 02:00"]
            ).tz_localize("Asia/Seoul"),
            "preclip_prediction": [0.0, 20.0],
            "final_prediction": [0.0, 20.0],
            "clipping_delta": [0.0, 0.0],
        }
    )


def test_parquet_compression_changes_file_not_content_hash(tmp_path: Path) -> None:
    frame = prediction_frame()
    snappy = tmp_path / "a.parquet"
    gzip = tmp_path / "b.parquet"
    frame.to_parquet(snappy, compression="snappy")
    frame.to_parquet(gzip, compression="gzip")

    assert file_sha256(snappy) != file_sha256(gzip)
    assert canonical_content_hash(
        pd.read_parquet(snappy), PREDICTION_SCHEMA
    ) == canonical_content_hash(pd.read_parquet(gzip), PREDICTION_SCHEMA)


def test_canonical_hash_stable_sorts_and_normalizes_timestamp() -> None:
    kst = prediction_frame()
    utc_reversed = kst.iloc[::-1].reset_index(drop=True)
    utc_reversed["forecast_kst_dtm"] = utc_reversed[
        "forecast_kst_dtm"
    ].dt.tz_convert("UTC")

    assert canonical_content_hash(kst, PREDICTION_SCHEMA) == canonical_content_hash(
        utc_reversed, PREDICTION_SCHEMA
    )


def test_negative_zero_and_positive_zero_hash_equal() -> None:
    left = prediction_frame()
    right = prediction_frame()
    left.loc[0, "preclip_prediction"] = -0.0
    right.loc[0, "preclip_prediction"] = 0.0

    assert canonical_content_hash(left, PREDICTION_SCHEMA) == canonical_content_hash(
        right, PREDICTION_SCHEMA
    )


def test_canonical_key_includes_protocol() -> None:
    frame = prediction_frame().iloc[[0]].copy()
    recent = frame.copy()
    recent["protocol_id"] = "recent"
    combined = pd.concat([frame, recent], ignore_index=True)

    assert not combined.duplicated(list(PREDICTION_KEY)).any()
    canonical_content_hash(combined, PREDICTION_SCHEMA)


def test_duplicate_key_and_nonfinite_core_fail_before_hash() -> None:
    duplicated = pd.concat(
        [prediction_frame().iloc[[0]], prediction_frame().iloc[[0]]],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="duplicate"):
        canonical_content_hash(duplicated, PREDICTION_SCHEMA)

    nonfinite = prediction_frame()
    nonfinite.loc[0, "final_prediction"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        canonical_content_hash(nonfinite, PREDICTION_SCHEMA)


def test_schema_rejects_missing_and_extra_columns() -> None:
    missing = prediction_frame().drop(columns="clipping_delta")
    with pytest.raises(ValueError, match="missing"):
        canonical_content_hash(missing, PREDICTION_SCHEMA)

    extra = prediction_frame().assign(actual=10.0)
    with pytest.raises(ValueError, match="extra"):
        canonical_content_hash(extra, PREDICTION_SCHEMA)


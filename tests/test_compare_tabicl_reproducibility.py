from __future__ import annotations

import copy

import pandas as pd
import pytest

from compare_tabicl_reproducibility import (
    EXACT_IDENTITY_KEYS,
    compare_repeated_runs,
)


def _oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": pd.date_range("2023-01-01", periods=2, freq="h"),
            "actual": [5000.0, 6000.0],
            "prediction_mean": [5100.0, 5900.0],
            "prediction_median": [5050.0, 5950.0],
        }
    )


def _evidence() -> dict:
    return {
        "exact_identity": {key: f"frozen-{key}" for key in EXACT_IDENTITY_KEYS},
        "source_file_sha256": {
            "train_tabicl_v1.py": "frozen-trainer",
            "features_tabicl_v1.py": "frozen-features",
        },
        "numeric_tolerances": {
            "max_abs_diff_capacity": 1e-5,
            "mean_abs_diff_capacity": 1e-6,
            "official_score_abs_diff": 1e-7,
        },
    }


def test_identical_repeat_passes_without_byte_prediction_hash_gate() -> None:
    result = compare_repeated_runs(_oof(), _oof(), _evidence(), _evidence())

    assert result["passed"] is True
    assert result["status"] == "PASS"
    assert all(result["exact_identity"].values())
    assert result["source_file_match"] is True


def test_small_numeric_drift_uses_capacity_normalized_tolerances() -> None:
    candidate = _oof()
    candidate.loc[0, "prediction_mean"] += 0.001

    result = compare_repeated_runs(_oof(), candidate, _evidence(), _evidence())

    assert result["numeric_checks"]["prediction_mean"]["passed"] is True


def test_identity_mismatch_fails_even_when_predictions_match() -> None:
    candidate_evidence = copy.deepcopy(_evidence())
    candidate_evidence["exact_identity"]["feature_name_order_sha256"] = "changed"

    result = compare_repeated_runs(
        _oof(), _oof(), _evidence(), candidate_evidence
    )

    assert result["passed"] is False
    assert result["exact_identity"]["feature_name_order_sha256"] is False


def test_source_hash_mismatch_fails_even_when_config_matches() -> None:
    candidate_evidence = copy.deepcopy(_evidence())
    candidate_evidence["source_file_sha256"]["train_tabicl_v1.py"] = "changed"

    result = compare_repeated_runs(
        _oof(), _oof(), _evidence(), candidate_evidence
    )

    assert result["passed"] is False
    assert result["source_file_match"] is False


def test_key_mismatch_returns_clean_failure_without_scoring_nan() -> None:
    candidate = _oof()
    candidate.loc[1, "forecast_kst_dtm"] += pd.Timedelta(hours=1)

    result = compare_repeated_runs(_oof(), candidate, _evidence(), _evidence())

    assert result["passed"] is False
    assert result["key_match"] is False
    assert result["numeric_checks"] == {}


def test_large_prediction_drift_fails() -> None:
    candidate = _oof()
    candidate.loc[0, "prediction_median"] += 10.0

    result = compare_repeated_runs(_oof(), candidate, _evidence(), _evidence())

    assert result["passed"] is False
    assert result["numeric_checks"]["prediction_median"]["passed"] is False


def test_missing_prediction_column_is_rejected() -> None:
    with pytest.raises(ValueError, match="lacks columns"):
        compare_repeated_runs(
            _oof(),
            _oof().drop(columns=["prediction_median"]),
            _evidence(),
            _evidence(),
        )

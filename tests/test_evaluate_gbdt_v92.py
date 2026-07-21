from __future__ import annotations

from pathlib import Path

import pandas as pd

from evaluate_gbdt_v92 import _normalize_prediction, classify_replay
from gbdt_v92 import load_v92_contract


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v92_contract(ROOT / "configs/gbdt_v92_contract.json")


def _row(**changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "same_oof_keys": True,
        "same_feature_schema_hash": True,
        "same_training_row_fingerprint": True,
        "same_clipping_count": True,
        "prediction_correlation": 0.9999,
        "mean_absolute_delta_capacity_fraction": 0.0002,
        "p99_absolute_delta_capacity_fraction": 0.001,
        "max_absolute_delta_capacity_fraction": 0.003,
        "official_score_abs_delta": 0.0001,
        "volume_shift_abs": 0.0002,
    }
    row.update(changes)
    return row


def test_compatibility_replay_is_not_exact_replay() -> None:
    assert classify_replay(pd.DataFrame([_row()]), CONTRACT) == "COMPATIBILITY_REPLAY"


def test_exact_replay_requires_exact_clipping_and_tolerances() -> None:
    row = _row(
        prediction_correlation=1.0,
        mean_absolute_delta_capacity_fraction=0.0,
        p99_absolute_delta_capacity_fraction=0.0,
        max_absolute_delta_capacity_fraction=0.0,
        official_score_abs_delta=0.0,
        volume_shift_abs=0.0,
    )
    assert classify_replay(pd.DataFrame([row]), CONTRACT) == "EXACT_REPLAY"
    row["same_clipping_count"] = False
    assert classify_replay(pd.DataFrame([row]), CONTRACT) == "COMPATIBILITY_REPLAY"


def test_local_delta_above_gate_rejects_replay() -> None:
    assert classify_replay(
        pd.DataFrame([_row(max_absolute_delta_capacity_fraction=0.021)]), CONTRACT
    ) == "REPLAY_FAILED"


def test_training_identity_is_mandatory() -> None:
    assert classify_replay(
        pd.DataFrame([_row(same_training_row_fingerprint=False)]), CONTRACT
    ) == "REPLAY_FAILED"


def test_prediction_keys_normalize_cross_environment_datetime_precision() -> None:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "fold_id": ["G12-F3"],
            "forecast_kst_dtm": pd.Series(
                [pd.Timestamp("2024-01-01 00:00:00")], dtype="datetime64[ms]"
            ),
            "actual": [1.0],
            "prediction": [1.0],
        }
    )
    result = _normalize_prediction(frame, source="remote")
    assert str(result["forecast_kst_dtm"].dtype) == "datetime64[ns]"

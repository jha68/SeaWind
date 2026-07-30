"""Independent replay and score-parity helpers for residual policies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY


def compare_prediction_replay(
    reference: pd.DataFrame,
    replay: pd.DataFrame,
    *,
    replay_mode: str,
    tolerance: float,
) -> dict[str, object]:
    if replay_mode not in {"EXACT", "TOLERANCE"}:
        raise ValueError("unknown residual replay mode")
    if tolerance < 0.0:
        raise ValueError("residual replay tolerance must be non-negative")
    if set(reference.columns) != set(replay.columns):
        raise ValueError("residual replay schema differs")
    columns = list(reference.columns)
    left = reference.loc[:, columns].sort_values(
        list(PREDICTION_KEY),
        kind="mergesort",
        ignore_index=True,
    )
    right = replay.loc[:, columns].sort_values(
        list(PREDICTION_KEY),
        kind="mergesort",
        ignore_index=True,
    )
    if len(left) != len(right):
        raise ValueError("residual replay row count differs")
    for column in columns:
        if pd.api.types.is_numeric_dtype(left[column]):
            continue
        if not left[column].equals(right[column]):
            raise ValueError(f"residual replay key/state differs: {column}")
    numeric = [
        column
        for column in columns
        if pd.api.types.is_numeric_dtype(left[column])
    ]
    difference = np.abs(
        left.loc[:, numeric].to_numpy(dtype=np.float64)
        - right.loc[:, numeric].to_numpy(dtype=np.float64)
    )
    if not np.isfinite(difference).all():
        raise ValueError("residual replay difference is non-finite")
    max_abs = float(np.max(difference)) if difference.size else 0.0
    limit = 0.0 if replay_mode == "EXACT" else tolerance
    if max_abs > limit:
        raise ValueError(
            f"residual replay max difference {max_abs} exceeds {limit}"
        )
    return {
        "replay_mode": replay_mode,
        "tolerance": limit,
        "row_count": int(len(left)),
        "max_abs_difference": max_abs,
        "passed": True,
    }

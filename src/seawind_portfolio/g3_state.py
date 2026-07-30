"""Frozen parent-only component state for the experimental G3 adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_parent_component_state(
    parent_predictions: pd.DataFrame,
    *,
    capacity: float,
    source_parent_policy_id: str,
    expected_parent_policy_id: str,
) -> pd.DataFrame:
    if source_parent_policy_id != expected_parent_policy_id:
        raise ValueError("component state lineage does not match frozen parent")
    if not np.isfinite(capacity) or capacity <= 0.0:
        raise ValueError("G3 capacity must be finite and positive")
    required = {
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "prediction",
        "actual",
    }
    missing = sorted(required - set(parent_predictions.columns))
    if missing:
        raise ValueError(f"parent component state missing columns: {missing}")
    rows = parent_predictions.copy()
    if set(rows["target"].astype(str)) != {"kpx_group_3"}:
        raise ValueError("G3 component state contains another target")
    key = ["target", "fold_id", "forecast_kst_dtm"]
    if rows.duplicated(key).any():
        raise ValueError("parent component state has duplicate row keys")
    for column in ("prediction", "actual"):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
        if not np.isfinite(rows[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"parent component state {column} is non-finite")
    rows["parent_cf"] = rows["prediction"] / capacity
    rows["actual_cf"] = rows["actual"] / capacity
    return rows.loc[
        :,
        [
            "target",
            "fold_id",
            "forecast_kst_dtm",
            "parent_cf",
            "actual_cf",
        ],
    ].sort_values(key, kind="mergesort", ignore_index=True)

"""FiCR class-transition and prediction-volume audits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY
from .scoring import ficr_unit_price, score_official

FICR_CLASSES = (4, 3, 0)


def _aligned(parent: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    required = {
        *PREDICTION_KEY,
        "actual",
        "capacity",
        "is_official",
        "final_prediction",
    }
    for name, frame in (("parent", parent), ("candidate", candidate)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} missing migration columns: {missing}")
        if frame.duplicated(list(PREDICTION_KEY)).any():
            raise ValueError(f"duplicate {name} migration key")
    merged = parent.loc[:, sorted(required)].merge(
        candidate.loc[:, sorted(required)],
        on=list(PREDICTION_KEY),
        how="outer",
        suffixes=("_parent", "_candidate"),
        indicator=True,
        validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("parent/candidate migration key set mismatch")
    for column in ("actual", "capacity", "is_official"):
        left = merged[f"{column}_parent"].to_numpy()
        right = merged[f"{column}_candidate"].to_numpy()
        if not np.array_equal(left, right):
            raise ValueError(f"label parity failed for {column}")
    return merged


def ficr_transition_matrix(
    parent: pd.DataFrame,
    candidate: pd.DataFrame,
) -> pd.DataFrame:
    merged = _aligned(parent, candidate)
    official = merged.loc[merged["is_official_parent"].astype(bool)].copy()
    actual = official["actual_parent"].to_numpy(dtype=np.float64)
    capacity = official["capacity_parent"].to_numpy(dtype=np.float64)
    old_rate = (
        np.abs(
            official["final_prediction_parent"].to_numpy(dtype=np.float64) - actual
        )
        / capacity
    )
    new_rate = (
        np.abs(
            official["final_prediction_candidate"].to_numpy(dtype=np.float64) - actual
        )
        / capacity
    )
    official["old_class"] = ficr_unit_price(old_rate)
    official["new_class"] = ficr_unit_price(new_rate)

    rows: list[dict[str, object]] = []
    for old_class in FICR_CLASSES:
        for new_class in FICR_CLASSES:
            selected = official.loc[
                (official["old_class"] == old_class)
                & (official["new_class"] == new_class)
            ]
            rows.append(
                {
                    "old_class": old_class,
                    "new_class": new_class,
                    "transition": f"{old_class}->{new_class}",
                    "row_count": int(len(selected)),
                    "actual_sum": float(selected["actual_parent"].sum()),
                    "capacity_sum": float(selected["capacity_parent"].sum()),
                }
            )
    return pd.DataFrame(rows)


def reconstructed_ficr_delta(transition: pd.DataFrame) -> float:
    required = {"old_class", "new_class", "actual_sum"}
    missing = sorted(required - set(transition.columns))
    if missing:
        raise ValueError(f"transition matrix missing columns: {missing}")
    denominator = float(transition["actual_sum"].sum() * 4.0)
    if denominator <= 0.0:
        raise ValueError("transition matrix has no positive official actual mass")
    contribution = transition["actual_sum"] * (
        transition["new_class"] - transition["old_class"]
    )
    return float(contribution.sum() / denominator)


def direct_ficr_delta(parent: pd.DataFrame, candidate: pd.DataFrame) -> float:
    _aligned(parent, candidate)
    return score_official(candidate).official_ficr - score_official(
        parent
    ).official_ficr


def target_volume_delta(
    candidate: pd.DataFrame,
    parent: pd.DataFrame,
) -> pd.DataFrame:
    merged = _aligned(parent, candidate)
    merged["prediction_delta"] = (
        merged["final_prediction_candidate"] - merged["final_prediction_parent"]
    )
    rows: list[dict[str, object]] = []
    for target, target_rows in merged.groupby("target", sort=True):
        parent_all = float(target_rows["final_prediction_parent"].sum())
        if parent_all == 0.0:
            all_delta = float("nan")
        else:
            all_delta = float(target_rows["prediction_delta"].sum() / parent_all)
        official = target_rows.loc[target_rows["is_official_parent"].astype(bool)]
        parent_official = float(official["final_prediction_parent"].sum())
        if parent_official == 0.0:
            official_delta = float("nan")
        else:
            official_delta = float(
                official["prediction_delta"].sum() / parent_official
            )
        rows.append(
            {
                "target": target,
                "all_row_volume_delta": all_delta,
                "official_row_volume_delta": official_delta,
                "all_row_count": int(len(target_rows)),
                "official_row_count": int(len(official)),
            }
        )
    return pd.DataFrame(rows)


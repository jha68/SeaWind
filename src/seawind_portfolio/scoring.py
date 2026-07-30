"""Independent implementation of the official portfolio scorer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY


@dataclass(frozen=True)
class OfficialMetrics:
    official_eval_rows: int
    official_nmae: float
    official_one_minus_nmae: float
    official_ficr: float
    official_total: float


def ficr_unit_price(error_rate: np.ndarray) -> np.ndarray:
    values = np.asarray(error_rate, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("FiCR error rates must be finite and non-negative")
    return np.select(
        [values <= 0.06, values <= 0.08],
        [4, 3],
        default=0,
    ).astype(np.int64)


def _validate_scoring_frame(frame: pd.DataFrame) -> None:
    required = {
        "target",
        "actual",
        "capacity",
        "is_official",
        "final_prediction",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"missing scorer columns: {missing}")
    if set(PREDICTION_KEY).issubset(frame.columns) and frame.duplicated(
        list(PREDICTION_KEY)
    ).any():
        raise ValueError("duplicate scorer row key")
    numeric = frame.loc[:, ["actual", "capacity", "final_prediction"]].to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(numeric).all():
        raise ValueError("non-finite scorer input")
    capacity = frame["capacity"].to_numpy(dtype=np.float64)
    prediction = frame["final_prediction"].to_numpy(dtype=np.float64)
    if np.any(capacity <= 0.0):
        raise ValueError("capacity must be positive")
    if np.any(prediction < 0.0) or np.any(prediction > capacity):
        raise ValueError("final_prediction must be clipped to [0, capacity]")
    expected_mask = frame["actual"].to_numpy(dtype=np.float64) >= 0.10 * capacity
    supplied_mask = frame["is_official"].to_numpy(dtype=bool)
    if not np.array_equal(expected_mask, supplied_mask):
        raise ValueError("official mask does not match the 10% capacity rule")


def score_official(frame: pd.DataFrame) -> OfficialMetrics:
    _validate_scoring_frame(frame)
    official = frame.loc[frame["is_official"].astype(bool)]
    if official.empty:
        return OfficialMetrics(
            official_eval_rows=0,
            official_nmae=float("nan"),
            official_one_minus_nmae=float("nan"),
            official_ficr=float("nan"),
            official_total=float("nan"),
        )
    actual = official["actual"].to_numpy(dtype=np.float64)
    capacity = official["capacity"].to_numpy(dtype=np.float64)
    prediction = official["final_prediction"].to_numpy(dtype=np.float64)
    error_rate = np.abs(prediction - actual) / capacity
    nmae = float(np.mean(error_rate))
    unit_price = ficr_unit_price(error_rate)
    denominator = float(np.sum(actual * 4.0))
    if denominator <= 0.0:
        raise ValueError("official actual-weighted FiCR denominator must be positive")
    ficr = float(np.sum(actual * unit_price) / denominator)
    one_minus_nmae = 1.0 - nmae
    return OfficialMetrics(
        official_eval_rows=len(official),
        official_nmae=nmae,
        official_one_minus_nmae=one_minus_nmae,
        official_ficr=ficr,
        official_total=0.5 * one_minus_nmae + 0.5 * ficr,
    )


def score_by_target(frame: pd.DataFrame) -> dict[str, OfficialMetrics]:
    _validate_scoring_frame(frame)
    return {
        str(target): score_official(rows)
        for target, rows in frame.groupby("target", sort=True)
    }


"""Label-free prediction normalization and reconciliation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .hashing import ColumnSchema, TableSchema

PREDICTION_KEY = (
    "protocol_id",
    "target",
    "fold_id",
    "forecast_kst_dtm",
)
PREDICTION_CORE = (
    *PREDICTION_KEY,
    "preclip_prediction",
    "final_prediction",
    "clipping_delta",
)
FORBIDDEN_LABEL_COLUMNS = frozenset({"actual", "is_official"})

PREDICTION_SCHEMA = TableSchema(
    schema_id="PORTFOLIO_PREDICTION_CORE_V1",
    key_columns=PREDICTION_KEY,
    columns=(
        ColumnSchema("protocol_id", "string"),
        ColumnSchema("target", "string"),
        ColumnSchema("fold_id", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
        ColumnSchema("preclip_prediction", "float64"),
        ColumnSchema("final_prediction", "float64"),
        ColumnSchema("clipping_delta", "float64"),
    ),
)


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...]) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"missing prediction columns: {missing}")


def _reject_label_columns(frame: pd.DataFrame) -> None:
    leaked = sorted(FORBIDDEN_LABEL_COLUMNS.intersection(frame.columns))
    if leaked:
        raise ValueError(f"label columns are forbidden in prediction input: {leaked}")


def _finite_numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    values = frame.loc[:, columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite prediction values in {columns}")


def _validate_keys(frame: pd.DataFrame) -> None:
    _require_columns(frame, PREDICTION_KEY)
    if frame.loc[:, PREDICTION_KEY].isna().any().any():
        raise ValueError("prediction key contains missing values")
    if frame.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError(f"duplicate prediction key: {PREDICTION_KEY}")
    timestamps = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
    if timestamps.dt.tz is None:
        raise ValueError("forecast_kst_dtm must be timezone-aware")


def validate_prediction_core(frame: pd.DataFrame) -> None:
    _reject_label_columns(frame)
    _require_columns(frame, PREDICTION_CORE)
    _validate_keys(frame)
    numeric = (
        "preclip_prediction",
        "final_prediction",
        "clipping_delta",
    )
    _finite_numeric(frame, numeric)
    expected_delta = (
        frame["final_prediction"].to_numpy(dtype=np.float64)
        - frame["preclip_prediction"].to_numpy(dtype=np.float64)
    )
    if not np.allclose(
        frame["clipping_delta"].to_numpy(dtype=np.float64),
        expected_delta,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("clipping_delta does not reconcile with final_prediction")


def _clip(preclip: pd.Series, capacity: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    values = preclip.to_numpy(dtype=np.float64)
    limits = capacity.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("preclip_prediction contains non-finite values")
    if not np.isfinite(limits).all() or np.any(limits <= 0.0):
        raise ValueError("capacity must be finite and positive")
    final = np.clip(values, 0.0, limits)
    final[final == 0.0] = 0.0
    clipping_delta = final - values
    clipping_delta[clipping_delta == 0.0] = 0.0
    return final, clipping_delta


def clip_with_context(preclip: pd.Series, capacity: pd.Series) -> pd.DataFrame:
    final, delta = _clip(preclip, capacity)
    return pd.DataFrame(
        {
            "preclip_prediction": preclip.to_numpy(dtype=np.float64),
            "final_prediction": final,
            "clipping_delta": delta,
        },
        index=preclip.index,
    )


def _output_with_keys(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    preclip: pd.Series,
) -> pd.DataFrame:
    _validate_keys(frame)
    clipped = clip_with_context(preclip, frame["capacity"])
    output = frame.loc[:, (*PREDICTION_KEY, *columns)].copy()
    output["preclip_prediction"] = clipped["preclip_prediction"]
    output["final_prediction"] = clipped["final_prediction"]
    output["clipping_delta"] = clipped["clipping_delta"]
    validate_prediction_core(output)
    return output


def build_base_prediction(frame: pd.DataFrame) -> pd.DataFrame:
    _reject_label_columns(frame)
    required = (*PREDICTION_KEY, "model_raw_prediction", "capacity")
    _require_columns(frame, required)
    _finite_numeric(frame, ("model_raw_prediction", "capacity"))
    return _output_with_keys(
        frame,
        ("model_raw_prediction",),
        frame["model_raw_prediction"],
    )


def build_additive_prediction(frame: pd.DataFrame) -> pd.DataFrame:
    _reject_label_columns(frame)
    specialist = (
        "anchor_prediction",
        "raw_correction",
        "bounded_correction",
    )
    _require_columns(frame, (*PREDICTION_KEY, *specialist, "capacity"))
    _finite_numeric(frame, (*specialist, "capacity"))
    output = frame.copy()
    output["preclip_prediction"] = (
        output["anchor_prediction"] + output["bounded_correction"]
    )
    output["effective_correction"] = (
        output["preclip_prediction"] - output["anchor_prediction"]
    )
    return _output_with_keys(
        output,
        (*specialist, "effective_correction"),
        output["preclip_prediction"],
    )


def build_phase_prediction(frame: pd.DataFrame) -> pd.DataFrame:
    _reject_label_columns(frame)
    specialist = (
        "anchor_prediction",
        "phase_mix_prediction",
        "phase_weight",
    )
    _require_columns(frame, (*PREDICTION_KEY, *specialist, "capacity"))
    _finite_numeric(frame, (*specialist, "capacity"))
    weight = frame["phase_weight"].to_numpy(dtype=np.float64)
    if np.any((weight < 0.0) | (weight > 1.0)):
        raise ValueError("phase_weight must be within [0, 1]")
    output = frame.copy()
    output["preclip_prediction"] = (
        (1.0 - output["phase_weight"]) * output["anchor_prediction"]
        + output["phase_weight"] * output["phase_mix_prediction"]
    )
    output["effective_correction"] = (
        output["preclip_prediction"] - output["anchor_prediction"]
    )
    return _output_with_keys(
        output,
        (*specialist, "effective_correction"),
        output["preclip_prediction"],
    )


def reconcile_additive_specialist(frame: pd.DataFrame) -> None:
    expected = frame["anchor_prediction"] + frame["bounded_correction"]
    if not np.allclose(frame["preclip_prediction"], expected, rtol=0.0, atol=1e-12):
        raise ValueError("additive specialist preclip reconciliation failed")
    validate_prediction_core(frame)


def reconcile_phase_specialist(frame: pd.DataFrame) -> None:
    expected = (
        (1.0 - frame["phase_weight"]) * frame["anchor_prediction"]
        + frame["phase_weight"] * frame["phase_mix_prediction"]
    )
    if not np.allclose(frame["preclip_prediction"], expected, rtol=0.0, atol=1e-12):
        raise ValueError("phase specialist preclip reconciliation failed")
    validate_prediction_core(frame)


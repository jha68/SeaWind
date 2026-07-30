"""Authorized inference context and restricted evaluation joins."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .predictions import PREDICTION_KEY, validate_prediction_core


def _validate_unique_keys(frame: pd.DataFrame, name: str) -> None:
    missing = sorted(set(PREDICTION_KEY) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing key columns: {missing}")
    if frame.loc[:, PREDICTION_KEY].isna().any().any():
        raise ValueError(f"{name} key contains missing values")
    if frame.duplicated(list(PREDICTION_KEY)).any():
        raise ValueError(f"duplicate {name} key")


def _assert_exact_key_set(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_name: str,
    right_name: str,
) -> None:
    _validate_unique_keys(left, left_name)
    _validate_unique_keys(right, right_name)
    comparison = left.loc[:, PREDICTION_KEY].merge(
        right.loc[:, PREDICTION_KEY],
        on=list(PREDICTION_KEY),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not comparison["_merge"].eq("both").all():
        counts = comparison["_merge"].value_counts().to_dict()
        raise ValueError(
            f"{left_name}/{right_name} key set mismatch: {counts}"
        )


def derive_evaluation_context(source: pd.DataFrame) -> pd.DataFrame:
    """Project model-runner context to evaluator-authorized capacity only."""

    _validate_unique_keys(source, "inference context")
    if "capacity" not in source:
        raise ValueError("inference context missing capacity")
    result = source.loc[:, [*PREDICTION_KEY, "capacity"]].copy()
    capacity = result["capacity"].to_numpy(dtype=np.float64)
    if not np.isfinite(capacity).all() or np.any(capacity <= 0.0):
        raise ValueError("authorized capacity must be finite and positive")
    return result


def join_authorized_context(
    prediction: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:
    """Attach authorized capacity and reconcile clipping without labels."""

    _assert_exact_key_set(prediction, context, "prediction", "context")
    if "capacity" not in context:
        raise ValueError("authorized context missing capacity")
    capacity = context["capacity"].to_numpy(dtype=np.float64)
    if not np.isfinite(capacity).all() or np.any(capacity <= 0.0):
        raise ValueError("authorized capacity must be finite and positive")

    authorized_columns = [
        column for column in context.columns if column not in PREDICTION_KEY
    ]
    joined = prediction.merge(
        context.loc[:, (*PREDICTION_KEY, *authorized_columns)],
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    if "preclip_prediction" not in joined:
        raise ValueError("prediction missing preclip_prediction")
    preclip = joined["preclip_prediction"].to_numpy(dtype=np.float64)
    if not np.isfinite(preclip).all():
        raise ValueError("preclip_prediction contains non-finite values")
    expected_final = np.clip(preclip, 0.0, joined["capacity"].to_numpy(float))
    expected_final[expected_final == 0.0] = 0.0
    expected_delta = expected_final - preclip
    expected_delta[expected_delta == 0.0] = 0.0

    if "final_prediction" in joined:
        if not np.allclose(
            joined["final_prediction"],
            expected_final,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("final_prediction violates authorized capacity clipping")
    else:
        joined["final_prediction"] = expected_final
    if "clipping_delta" in joined:
        if not np.allclose(
            joined["clipping_delta"],
            expected_delta,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("clipping_delta violates authorized capacity clipping")
    else:
        joined["clipping_delta"] = expected_delta
    validate_prediction_core(joined.drop(columns=authorized_columns))
    return joined


def join_restricted_labels(
    frame: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """Join actual and official-mask labels after prediction sealing."""

    _assert_exact_key_set(frame, labels, "prediction/context", "restricted labels")
    required = {"actual", "is_official"}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"restricted labels missing columns: {missing}")
    label_columns = ["actual", "is_official"]
    if "capacity" in labels:
        label_columns.append("capacity")
    return frame.merge(
        labels.loc[:, (*PREDICTION_KEY, *label_columns)],
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
        suffixes=("", "_label"),
    )


def join_for_evaluation(
    prediction: pd.DataFrame,
    context: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluator-only three-way join with capacity source-of-truth parity."""

    authorized = join_authorized_context(prediction, context)
    evaluated = join_restricted_labels(authorized, labels)
    if "capacity_label" in evaluated:
        left = evaluated["capacity"].to_numpy(dtype=np.float64)
        right = evaluated["capacity_label"].to_numpy(dtype=np.float64)
        if not np.array_equal(left, right):
            raise ValueError(
                "capacity parity failed: authorized context is the source of truth"
            )
        evaluated = evaluated.drop(columns="capacity_label")
    return evaluated

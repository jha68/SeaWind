from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.phase_features import PHASE_FEATURE_COLUMNS
from seawind_portfolio.phase_model import (
    EvaluationDay,
    choose_action_label,
    fit_phase_classifier,
    predict_shift_probabilities,
    shift_profile,
)


def config(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "shifts": (-2, -1, 0, 1, 2),
        "action_minimum_gain": 0.0025,
        "action_label_tie_tolerance": 1e-12,
        "minimum_official_rows_per_day": 3,
        "prior_source_days": 60,
        "logistic_c": 0.25,
        "solver": "lbfgs",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def history(days: int, *, one_class: bool = False) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, day in enumerate(
        pd.date_range("2023-01-01", periods=days, freq="D")
    ):
        row: dict[str, object] = {
            "operational_day_id": day.strftime("%Y-%m-%d"),
            "action_label": 0 if one_class else (-1 if index % 2 else 1),
        }
        row.update(
            {
                feature: float(index + feature_index / 100.0)
                for feature_index, feature in enumerate(PHASE_FEATURE_COLUMNS)
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def test_shift_never_crosses_operational_day_and_positive_delays() -> None:
    anchor = np.arange(24, dtype=float)
    delayed = shift_profile(anchor, 2)
    advanced = shift_profile(anchor, -2)

    assert np.array_equal(delayed[:2], anchor[:2])
    assert np.array_equal(delayed[2:], anchor[:-2])
    assert np.array_equal(advanced[:-2], anchor[2:])
    assert np.array_equal(advanced[-2:], anchor[-2:])


def test_action_label_uses_material_gain_and_identity_tie_break() -> None:
    anchor = np.linspace(0.1, 0.9, 24)
    actual = shift_profile(anchor, 1)
    day = EvaluationDay(
        anchor_cf=anchor,
        actual_cf=actual,
        is_official=np.ones(24, dtype=bool),
    )
    selected = choose_action_label(day, config(action_minimum_gain=0.0))
    assert selected.action == 1
    assert selected.status == "ELIGIBLE"

    identity = choose_action_label(
        EvaluationDay(anchor, anchor.copy(), np.ones(24, dtype=bool)),
        config(),
    )
    assert identity.action == 0

    below_gain = choose_action_label(
        day,
        config(action_minimum_gain=1.0),
    )
    assert below_gain.action == 0


def test_action_day_with_too_few_official_rows_is_not_eligible() -> None:
    anchor = np.linspace(0.1, 0.9, 24)
    official = np.zeros(24, dtype=bool)
    official[:2] = True
    label = choose_action_label(
        EvaluationDay(anchor, anchor.copy(), official),
        config(minimum_official_rows_per_day=3),
    )
    assert label.action is None
    assert label.status == "NOT_ELIGIBLE_DAY"


def test_fit_uses_only_strictly_prior_days() -> None:
    fit = fit_phase_classifier(
        history(60),
        config(),
        validation_start=pd.Timestamp("2023-03-02"),
    )
    assert not fit.is_identity
    assert fit.source_day_count == 60
    assert fit.training_end < pd.Timestamp("2023-03-02")

    leaked = history(61)
    with pytest.raises(ValueError, match="strictly-prior"):
        fit_phase_classifier(
            leaked,
            config(),
            validation_start=pd.Timestamp("2023-03-02"),
        )


def test_support_and_class_fallback_keep_identity() -> None:
    insufficient = fit_phase_classifier(
        history(59),
        config(),
        validation_start=pd.Timestamp("2024-01-01"),
    )
    assert insufficient.is_identity
    assert insufficient.fallback_reason == "INSUFFICIENT_PRIOR_DAYS"

    one_class = fit_phase_classifier(
        history(60, one_class=True),
        config(),
        validation_start=pd.Timestamp("2024-01-01"),
    )
    assert one_class.is_identity
    assert one_class.fallback_reason == "INSUFFICIENT_ACTION_CLASSES"


def test_probability_output_has_fixed_five_action_columns() -> None:
    fit = fit_phase_classifier(
        history(60),
        config(),
        validation_start=pd.Timestamp("2024-01-01"),
    )
    features = history(2).drop(columns=["action_label", "operational_day_id"])
    probability = predict_shift_probabilities(fit, features, config())

    assert probability.shape == (2, 5)
    assert np.allclose(probability.sum(axis=1), 1.0)

    identity = fit_phase_classifier(
        history(59),
        config(),
        validation_start=pd.Timestamp("2024-01-01"),
    )
    identity_probability = predict_shift_probabilities(
        identity, features, config()
    )
    assert np.array_equal(identity_probability[:, 2], np.ones(2))
    assert np.count_nonzero(identity_probability[:, [0, 1, 3, 4]]) == 0

from __future__ import annotations

from types import SimpleNamespace

import pytest

from seawind_portfolio.grafting import (
    GraftEvidence,
    select_g1_survivor,
)


def test_g1_selection_uses_f1_material_gain_then_smaller_weight() -> None:
    calibration = SimpleNamespace(minimum_material_gain=0.0007)
    evidence = (
        GraftEvidence(
            "lightgbm_g1", 0.1, "F1", 0.0010, 0.0011, 0.0010, True, 5
        ),
        GraftEvidence(
            "lightgbm_g1", 0.2, "F1", 0.0012, 0.0013, 0.0012, True, 5
        ),
        GraftEvidence(
            "lightgbm_g1", 0.3, "F1", 0.0011, 0.0014, 0.0013, True, 5
        ),
    )

    selected = select_g1_survivor(evidence, calibration)

    assert selected.status == "CONSTRUCTION_CANDIDATE"
    assert selected.provider_id == "lightgbm_g1"
    assert selected.weight == 0.1


def test_g1_selection_rejects_non_f1_and_nonmaterial_candidates() -> None:
    calibration = SimpleNamespace(minimum_material_gain=0.0007)
    with pytest.raises(ValueError, match="F1"):
        select_g1_survivor(
            (
                GraftEvidence(
                    "lightgbm_g1",
                    0.1,
                    "F2",
                    0.001,
                    0.001,
                    0.001,
                    True,
                    5,
                ),
            ),
            calibration,
        )
    rejected = select_g1_survivor(
        (
            GraftEvidence(
                "lightgbm_g1",
                0.1,
                "F1",
                0.0001,
                0.0001,
                0.0001,
                True,
                5,
            ),
        ),
        calibration,
    )
    assert rejected.status == "NOT_ELIGIBLE"
    assert rejected.provider_id is None

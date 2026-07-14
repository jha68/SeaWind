from __future__ import annotations

import pandas as pd
import pytest

from train_gbdt_backbone_v3 import CANDIDATES, select_backbone_decisions


def test_catboost_and_xgboost_have_spatial_core_v4_controls() -> None:
    expected = {
        "cat_spatial_core_genw_a185_v4_control": "catboost",
        "xgb_spatial_core_genw_a185_v4_control": "xgboost",
    }

    for run_id, family in expected.items():
        spec = CANDIDATES[run_id]
        assert spec.family == family
        assert spec.feature_family == "spatial_core"
        assert spec.generation_alpha == 1.85


def test_missing_control_is_incomplete_instead_of_pass() -> None:
    summary = pd.DataFrame(
        [
            {
                "candidate": "cat-full",
                "family": "catboost",
                "feature_family": "spatial_full",
                "fold_robust_score": 0.60,
            },
            {
                "candidate": "cat-hardened",
                "family": "catboost",
                "feature_family": "spatial_full_hardened",
                "fold_robust_score": 0.59,
            },
        ]
    )

    decisions = select_backbone_decisions(summary, families=("catboost",))

    assert decisions[0]["gate_status"] == "INCOMPLETE"
    assert decisions[0]["spatial_full_supported"] is False
    assert decisions[0]["best_control"] is None


def test_spatial_core_control_can_pass_support_gate() -> None:
    summary = pd.DataFrame(
        [
            {
                "candidate": "xgb-full",
                "family": "xgboost",
                "feature_family": "spatial_full",
                "fold_robust_score": 0.6000,
            },
            {
                "candidate": "xgb-core",
                "family": "xgboost",
                "feature_family": "spatial_core",
                "fold_robust_score": 0.6004,
            },
        ]
    )

    decisions = select_backbone_decisions(summary, families=("xgboost",))

    assert decisions[0]["gate_status"] == "PASS"
    assert decisions[0]["spatial_full_supported"] is True
    assert decisions[0]["delta_full_vs_control"] == pytest.approx(-0.0004)

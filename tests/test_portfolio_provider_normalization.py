from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seawind_portfolio.provider_normalization import (
    MaterializationRequest,
    UnavailableForComparison,
    authorize_materialization,
    normalize_provider_oof,
)


def expected_keys() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "protocol_id": ["nested", "nested"],
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": pd.date_range(
                "2023-01-01",
                periods=2,
                freq="h",
                tz="Asia/Seoul",
            ),
        }
    )


def context() -> pd.DataFrame:
    return expected_keys().assign(capacity=21_600.0)


def raw_provider() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "fold_id": ["G12-F1", "G12-F1"],
            "forecast_kst_dtm": [
                "2023-01-01 00:00:00",
                "2023-01-01 01:00:00",
            ],
            "prediction": [22_000.0, -1.0],
            "actual": [20_000.0, 10_000.0],
            "is_official_eval": [True, True],
        }
    )


def test_normalization_strips_labels_clips_and_preserves_raw_prediction() -> None:
    normalized, audit = normalize_provider_oof(
        raw_provider(),
        expected_keys(),
        context(),
        validation_label_blind=True,
        fold_schema_version="rolling_3fold_v3_frozen",
        expected_fold_schema_version="rolling_3fold_v3_frozen",
    )

    assert {"actual", "is_official_eval", "capacity"}.isdisjoint(
        normalized.columns
    )
    assert list(normalized["model_raw_prediction"]) == [22_000.0, -1.0]
    assert list(normalized["final_prediction"]) == [21_600.0, 0.0]
    assert audit.raw_capacity_violation_rows == 2
    assert audit.missing_key_rows == 0
    assert audit.extra_key_rows == 0


def test_normalization_refuses_partial_parent_fill() -> None:
    with pytest.raises(UnavailableForComparison, match="coverage"):
        normalize_provider_oof(
            raw_provider().iloc[:-1],
            expected_keys(),
            context(),
            validation_label_blind=True,
            fold_schema_version="rolling_3fold_v3_frozen",
            expected_fold_schema_version="rolling_3fold_v3_frozen",
        )


def test_normalization_rejects_nonfinite_prediction() -> None:
    raw = raw_provider()
    raw.loc[0, "prediction"] = np.nan
    with pytest.raises(UnavailableForComparison, match="non-finite"):
        normalize_provider_oof(
            raw,
            expected_keys(),
            context(),
            validation_label_blind=True,
            fold_schema_version="rolling_3fold_v3_frozen",
            expected_fold_schema_version="rolling_3fold_v3_frozen",
        )


def test_stage_materialization_allows_all_f1_but_only_frozen_survivor_later() -> None:
    inventory_ids = (
        "bounded_tabm_g1",
        "xgboost_g1",
    )
    authorize_materialization(
        MaterializationRequest(
            stage_id="F1",
            provider_id="xgboost_g1",
            inventory_provider_ids=inventory_ids,
            frozen_survivor_provider_id=None,
            frozen_policy_id=None,
            requested_policy_id=None,
        )
    )
    with pytest.raises(ValueError, match="inventory"):
        authorize_materialization(
            MaterializationRequest(
                stage_id="F1",
                provider_id="late_provider",
                inventory_provider_ids=inventory_ids,
                frozen_survivor_provider_id=None,
                frozen_policy_id=None,
                requested_policy_id=None,
            )
        )
    with pytest.raises(ValueError, match="frozen survivor"):
        authorize_materialization(
            MaterializationRequest(
                stage_id="F2",
                provider_id="xgboost_g1",
                inventory_provider_ids=inventory_ids,
                frozen_survivor_provider_id="bounded_tabm_g1",
                frozen_policy_id="P1_candidate",
                requested_policy_id="P1_candidate",
            )
        )
    authorize_materialization(
        MaterializationRequest(
            stage_id="F3",
            provider_id="bounded_tabm_g1",
            inventory_provider_ids=inventory_ids,
            frozen_survivor_provider_id="bounded_tabm_g1",
            frozen_policy_id="P1_candidate",
            requested_policy_id="P1_candidate",
        )
    )

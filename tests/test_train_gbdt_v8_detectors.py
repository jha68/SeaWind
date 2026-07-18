from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from train_gbdt_v8_detectors import (
    EXPECTED_DETECTOR_CATALOG_SHA256,
    external_detector_features,
    load_detector_catalog,
    native_detector_features,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "configs" / "gbdt_v8_detector_catalog.json"


def test_detector_catalog_is_pinned_and_has_only_four_primary_families() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    assert catalog.catalog_sha256 == EXPECTED_DETECTOR_CATALOG_SHA256
    assert tuple(catalog.families) == (
        "factorized_logistic",
        "factorized_shallow_lgb",
        "joint_logistic",
        "joint_shallow_lgb",
    )
    assert catalog.predicted_hard_control_state == (
        "NOT_OPENED_UNFROZEN_CONSTRUCTION"
    )
    assert catalog.artifact_run_ceiling == 4


def test_detector_catalog_freezes_chronology_label_and_tie_break() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    assert catalog.selection_train == (
        "2024-01-01T00:00:00",
        "2024-05-01T00:00:00",
    )
    assert catalog.selection_valid == (
        "2024-05-01T00:00:00",
        "2024-07-01T00:00:00",
    )
    assert catalog.confirmation == (
        "2024-07-01T00:00:00",
        "2025-01-01T00:00:00",
    )
    assert catalog.primary_target == (
        "incremental_external_help_vs_base_only_ficr_any"
    )
    assert catalog.help_label_source == "matched_external_residual"
    assert catalog.selection_tie_break == (
        "capture_10pct_desc",
        "precision_lift_10pct_desc",
        "pr_auc_lift_desc",
        "roc_auc_desc",
        "brier_asc",
        "ece_asc",
        "model_id_asc",
    )


def test_native_detector_feature_contract_is_exact_and_external_free() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    selected = native_detector_features(catalog.native_features)

    assert selected == catalog.native_features
    assert len(selected) == 54
    assert not any(name.startswith("v6_") for name in selected)
    assert "stopped_probability_v2" not in selected


@pytest.mark.parametrize(
    "forbidden",
    [
        "actual",
        "residual_truth",
        "error_rate",
        "ficr_class",
        "scada_wind",
        "issue_kst_dtm",
        "available_kst_dtm",
        "collection_timestamp",
        "absolute_calendar_lead",
    ],
)
def test_feature_contract_rejects_teacher_or_period_identity_columns(
    forbidden: str,
) -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    with pytest.raises(ValueError, match="forbidden detector feature"):
        native_detector_features((*catalog.native_features, forbidden))


def test_external_detector_primary_schema_is_physical_and_exact() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)

    selected = external_detector_features(
        catalog.external_primary_features,
        include_availability=False,
    )

    assert selected == catalog.external_primary_features
    assert len(selected) == 73
    assert "external_available_flag" not in selected
    assert selected[-4:] == (
        "external_delta_cf_raw",
        "external_corrected_prediction_cf",
        "external_minus_base_delta_cf",
        "external_minus_base_prediction_cf",
    )


def test_availability_ablation_adds_only_frozen_flag() -> None:
    catalog = load_detector_catalog(CATALOG_PATH)
    expected = (*catalog.external_primary_features, "external_available_flag")

    assert external_detector_features(expected, include_availability=True) == expected
    with pytest.raises(ValueError, match="external detector schema"):
        external_detector_features(
            (*catalog.external_primary_features, "fallback_cycle_flag"),
            include_availability=True,
        )


def test_catalog_hash_rejects_any_post_freeze_mutation(tmp_path: Path) -> None:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(payload)
    mutated["gates"]["minimum_positive_rows"] = 49
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_detector_catalog(path)

from __future__ import annotations

import json
from pathlib import Path

import pytest

from train_gbdt_external_family_v6 import (
    load_phase3a_catalog,
    phase3a_family_spec,
    phase3a_internal_variants,
)


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "configs/gbdt_v6_phase3a_execution_catalog.json"
SOURCE_AUDIT = (
    ROOT / "reports/analysis_runs/gbdt_v6_external_source_audit.csv"
)


def test_phase3a_catalog_freezes_six_primary_hypotheses() -> None:
    candidates = load_phase3a_catalog(CATALOG, SOURCE_AUDIT)

    assert len(candidates) == 6
    assert sum(candidate.training_mode == "full" for candidate in candidates) == 4
    assert sum(
        candidate.training_mode == "matched_control"
        for candidate in candidates
    ) == 2
    assert {candidate.family for candidate in candidates} == {
        "catboost",
        "xgboost",
    }
    assert {candidate.target for candidate in candidates} == {"kpx_group_3"}


def test_phase3a_catalog_rejects_self_hash_change(tmp_path: Path) -> None:
    payload = json.loads(CATALOG.read_text(encoding="utf-8"))
    payload["candidates"][0]["slot_weight"] = 0.1
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256"):
        load_phase3a_catalog(path, SOURCE_AUDIT)


@pytest.mark.parametrize(
    ("family", "objective", "estimators"),
    (("catboost", "MAE", 900), ("xgboost", "reg:absoluteerror", 1000)),
)
def test_phase3a_spec_preserves_family_incumbent_contract(
    family: str,
    objective: str,
    estimators: int,
) -> None:
    candidate = next(
        item
        for item in load_phase3a_catalog(CATALOG, SOURCE_AUDIT)
        if item.family == family and item.training_mode == "full"
    )

    spec = phase3a_family_spec(candidate)

    assert spec.run_id == candidate.run_id
    assert spec.family == family
    assert spec.objective == objective
    assert spec.feature_family == "spatial_full"
    assert spec.policy.kind == "generation"
    assert spec.policy.alpha == 2.75
    assert spec.policy.beta is None
    assert spec.max_estimators == estimators
    assert spec.learning_rate == 0.04


def test_only_four_external_candidates_open_internal_matched_fits() -> None:
    candidates = load_phase3a_catalog(CATALOG, SOURCE_AUDIT)
    variants = [
        variant
        for candidate in candidates
        for variant in phase3a_internal_variants(candidate)
    ]

    assert len(variants) == 4
    assert all(variant.run_id.endswith("__matched") for variant in variants)
    assert all(variant.training_mode == "matched" for variant in variants)
    assert not any(
        phase3a_internal_variants(candidate)
        for candidate in candidates
        if candidate.training_mode == "matched_control"
    )


def test_phase3a_catalog_freezes_anchor_and_slot_by_family() -> None:
    candidates = load_phase3a_catalog(CATALOG, SOURCE_AUDIT)

    for candidate in candidates:
        if candidate.family == "catboost":
            assert candidate.anchor_run_id == "cat_group3_target_composed_v3"
            assert candidate.slot_weight == 0.60
        else:
            assert candidate.anchor_run_id == "xgb_group3_target_composed_v3"
            assert candidate.slot_weight == 0.35

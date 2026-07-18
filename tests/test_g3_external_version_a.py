from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from g3_external_version_a import (
    catalog_sha256,
    load_g3a_catalog,
    reconcile_source_scope,
)


CATALOG_PATH = Path("configs/gbdt_g3_version_a_catalog.json")


def _write_rehashed_catalog(tmp_path: Path, mutate) -> Path:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    mutate(payload)
    payload["catalog_sha256"] = catalog_sha256(payload)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_catalog_freezes_exact_atomic_runs() -> None:
    catalog = load_g3a_catalog(CATALOG_PATH)

    assert [row.run_id for row in catalog.atomic_candidates] == [
        "g3a_lgb_both_gefs_mean",
        "g3a_lgb_both_gefs_spread",
        "g3a_lgb_both_kma_safe",
        "g3a_lgb_both_ecmwf_det",
        "g3a_lgb_both_ecmwf_enfo",
        "g3a_lgb_both_ecmwf_thermo",
    ]
    assert [row.blocks for row in catalog.atomic_candidates] == [
        ("gefs_mean",),
        ("gefs_spread",),
        ("kma_safe",),
        ("ecmwf_det_g3",),
        ("ecmwf_enfo_g3",),
        ("ecmwf_thermo_g3",),
    ]
    assert all(row.target == "kpx_group_3" for row in catalog.atomic_candidates)
    assert catalog.slot_weights == {
        "catboost": 0.60,
        "xgboost": 0.35,
        "lightgbm": 0.05,
    }


def test_catalog_freezes_native_replays_and_packages() -> None:
    catalog = load_g3a_catalog(CATALOG_PATH)

    assert set(catalog.native_replays) == {"lightgbm", "catboost", "xgboost"}
    assert catalog.native_replays["lightgbm"].blocks == ()
    assert [row.blocks for row in catalog.package_candidates] == [
        ("gefs_mean", "gefs_spread", "kma_safe"),
        ("ecmwf_det_g3", "ecmwf_enfo_g3"),
        (
            "gefs_mean",
            "gefs_spread",
            "kma_safe",
            "ecmwf_det_g3",
            "ecmwf_enfo_g3",
            "ecmwf_thermo_g3",
        ),
    ]
    assert len(catalog.by_run_id) == 12


def test_catalog_hash_is_stored_and_verified(tmp_path: Path) -> None:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert payload["catalog_sha256"] == catalog_sha256(payload)
    payload["fold_schema"] = "drifted"
    path = tmp_path / "stale-hash.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256"):
        load_g3a_catalog(path)


def test_source_availability_does_not_imply_feature_eligibility() -> None:
    selection = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "source_id": "ecmwf_det",
                "coverage_state": "PASS",
                "cutoff_state": "PASS",
                "provenance_state": "PASS",
                "target_coordinate_supported": True,
            },
            {
                "target": "kpx_group_3",
                "source_id": "ecmwf_det",
                "coverage_state": "PASS",
                "cutoff_state": "PASS",
                "provenance_state": "PASS",
                "target_coordinate_supported": True,
            },
            {
                "target": "kpx_group_3",
                "source_id": "station_d2",
                "coverage_state": "PASS",
                "cutoff_state": "PASS",
                "provenance_state": "PASS",
                "target_coordinate_supported": True,
            },
        ]
    )

    result = reconcile_source_scope(
        selection, {"ecmwf_det_g3": ("kpx_group_3",)}
    )

    g1 = result.query("target == 'kpx_group_1'").iloc[0]
    g3 = result.query("target == 'kpx_group_3'").iloc[0]
    assert bool(g1["source_available_for_target"])
    assert not bool(g1["feature_implemented_for_target"])
    assert not bool(g1["eligible_for_model"])
    assert bool(g3["eligible_for_model"])
    station = result.query("source_id == 'station_d2'").iloc[0]
    assert not bool(station["eligible_for_model"])
    assert station["exclusion_reason"] == "SOURCE_NOT_IN_G3A_MODEL_CATALOG"
    assert not set(result.columns).issubset(selection.columns)
    assert list(selection.columns) == [
        "target",
        "source_id",
        "coverage_state",
        "cutoff_state",
        "provenance_state",
        "target_coordinate_supported",
    ]


def test_known_source_without_target_block_is_not_implemented() -> None:
    selection = pd.DataFrame(
        [
            {
                "target": "kpx_group_3",
                "source_id": "gefs",
                "coverage_state": "PASS",
                "cutoff_state": "PASS",
                "provenance_state": "PASS",
                "target_coordinate_supported": True,
            }
        ]
    )

    result = reconcile_source_scope(selection, {})

    assert not bool(result.iloc[0]["feature_implemented_for_target"])
    assert not bool(result.iloc[0]["eligible_for_model"])


def test_catalog_rejects_open_meteo_even_with_valid_hash(tmp_path: Path) -> None:
    path = _write_rehashed_catalog(
        tmp_path,
        lambda payload: payload["atomic_candidates"][0].update(
            {"blocks": ["open_meteo_history"]}
        ),
    )

    with pytest.raises(ValueError, match="Open-Meteo"):
        load_g3a_catalog(path)


@pytest.mark.parametrize(
    ("family", "anchor"),
    [
        ("lightgbm", "lgb_spatial_l1_mixed_a150_b025_v3"),
        ("catboost", "cat_g3_genw_a225_v3"),
        ("xgboost", "xgb_g3_genw_a225_v3"),
    ],
)
def test_catalog_rejects_anchor_alpha_changes_with_valid_hash(
    tmp_path: Path, family: str, anchor: str
) -> None:
    path = _write_rehashed_catalog(
        tmp_path, lambda payload: payload["anchors"].update({family: anchor})
    )

    with pytest.raises(ValueError, match="anchor"):
        load_g3a_catalog(path)


def test_catalog_rejects_slot_weight_changes_with_valid_hash(tmp_path: Path) -> None:
    path = _write_rehashed_catalog(
        tmp_path,
        lambda payload: payload["slot_weights"].update(
            {"catboost": 0.55, "lightgbm": 0.10}
        ),
    )

    with pytest.raises(ValueError, match="slot weights"):
        load_g3a_catalog(path)

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle
from g3_external_version_a import (
    COMMON_BLOCKS,
    build_g3a_bundle,
    catalog_sha256,
    clone_feature_bundle,
    feature_lineage_rows,
    fingerprint_bundle,
    interaction_fold_plan,
    load_g3a_catalog,
    reconcile_source_scope,
)


CATALOG_PATH = Path("configs/gbdt_g3_version_a_catalog.json")


def _interaction_selection() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "evaluation_fold": "F2",
                "history_folds": "F1",
                "selected_block": "ecmwf_det_g3",
            },
            {
                "evaluation_fold": "F3",
                "history_folds": "F1|F2",
                "selected_block": "ecmwf_enfo_g3",
            },
            {
                "evaluation_fold": "FINAL",
                "history_folds": "F1|F2|F3",
                "selected_block": "ecmwf_thermo_g3",
            },
        ]
    )


def test_interaction_uses_history_selected_block_per_fold() -> None:
    assert COMMON_BLOCKS == ("gefs_mean", "gefs_spread", "kma_safe")

    plan = interaction_fold_plan(_interaction_selection())

    assert plan == {
        "F2": (*COMMON_BLOCKS, "ecmwf_det_g3"),
        "F3": (*COMMON_BLOCKS, "ecmwf_enfo_g3"),
        "FINAL": (*COMMON_BLOCKS, "ecmwf_thermo_g3"),
    }


def test_interaction_rejects_empty_selection() -> None:
    selection = pd.DataFrame(
        columns=["evaluation_fold", "history_folds", "selected_block"]
    )

    with pytest.raises(ValueError, match="must not be empty"):
        interaction_fold_plan(selection)


@pytest.mark.parametrize("fold_id", ["F2", "F3", "FINAL"])
def test_interaction_requires_exactly_one_row_per_stage(fold_id: str) -> None:
    selection = _interaction_selection()
    missing = selection.loc[selection["evaluation_fold"].ne(fold_id)]
    duplicate = pd.concat(
        [selection, selection.loc[selection["evaluation_fold"].eq(fold_id)]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match=f"{fold_id}.*exactly one"):
        interaction_fold_plan(missing)
    with pytest.raises(ValueError, match=f"{fold_id}.*exactly one"):
        interaction_fold_plan(duplicate)


@pytest.mark.parametrize("selected_block", ["", "gefs_mean", "ecmwf_unknown_g3"])
def test_interaction_rejects_empty_or_unauthorized_selected_block(
    selected_block: str,
) -> None:
    selection = _interaction_selection()
    selection.loc[selection["evaluation_fold"].eq("F2"), "selected_block"] = (
        selected_block
    )

    with pytest.raises(ValueError, match="selected ECMWF block"):
        interaction_fold_plan(selection)


@pytest.mark.parametrize(
    ("fold_id", "history_folds"),
    [
        ("F2", "F1|F2"),
        ("F3", "F2|F1"),
        ("FINAL", "F1|F2"),
    ],
)
def test_interaction_rejects_history_fold_drift(
    fold_id: str, history_folds: str
) -> None:
    selection = _interaction_selection()
    selection.loc[selection["evaluation_fold"].eq(fold_id), "history_folds"] = (
        history_folds
    )

    with pytest.raises(ValueError, match=f"{fold_id}.*history_folds"):
        interaction_fold_plan(selection)


def test_predefined_det_enfo_interaction_is_isolated() -> None:
    candidate = load_g3a_catalog(CATALOG_PATH).by_run_id[
        "g3a_lgb_both_ecmwf_det_enfo"
    ]

    assert candidate.blocks == ("ecmwf_det_g3", "ecmwf_enfo_g3")
    assert "ecmwf_thermo_g3" not in candidate.blocks
    assert "gefs_mean" not in candidate.blocks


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


def test_auxiliary_audit_opens_local_only_without_fabricating_submission_pass() -> None:
    selection = pd.DataFrame(
        [
            {
                "target": "kpx_group_3",
                "source_id": "ecmwf_det",
                "coverage_state": "PASS",
                "cutoff_state": "PASS",
                "eligible_for_fallback": True,
            }
        ]
    )
    source_audit = pd.DataFrame(
        [
            {
                "source_id": "ecmwf_det",
                "local_state": "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "submission_state": "BLOCKED_PROVENANCE",
            }
        ]
    )

    result = reconcile_source_scope(
        selection,
        {"ecmwf_det_g3": ("kpx_group_3",)},
        source_audit=source_audit,
    )

    row = result.iloc[0]
    assert not bool(row["source_available_for_target"])
    assert bool(row["feature_implemented_for_target"])
    assert not bool(row["eligible_for_model"])
    assert bool(row["eligible_for_local_model"])
    assert row["local_state"] == "ELIGIBLE_FOR_LOCAL_EXPERIMENT"
    assert row["submission_state"] == "BLOCKED_PROVENANCE"


def test_auxiliary_audit_does_not_open_local_model_outside_target_scope() -> None:
    selection = pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "source_id": "ecmwf_det",
                "coverage_state": "PASS",
                "cutoff_state": "PASS",
            }
        ]
    )
    source_audit = pd.DataFrame(
        [
            {
                "source_id": "ecmwf_det",
                "local_state": "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                "submission_state": "BLOCKED_PROVENANCE",
            }
        ]
    )

    result = reconcile_source_scope(
        selection,
        {"ecmwf_det_g3": ("kpx_group_3",)},
        source_audit=source_audit,
    )

    assert not bool(result.iloc[0]["eligible_for_local_model"])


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


@pytest.fixture
def catalog():
    return load_g3a_catalog(CATALOG_PATH)


@pytest.fixture
def base_bundle() -> FeatureBundle:
    train_times = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"])
    test_times = pd.to_datetime(["2025-01-01 00:00"])
    base = BaseFeatureFrames(
        train_df=pd.DataFrame({"forecast_kst_dtm": train_times}),
        test_df=pd.DataFrame({"forecast_kst_dtm": test_times}),
        train_spatial={},
        test_spatial={},
        spatial_metadata=pd.DataFrame(),
    )
    train = pd.DataFrame(
        {
            "gfs_native_wind": [1.0, 2.0],
            "ldaps_native_wind": [3.0, 4.0],
            "hour_sin": [0.0, 0.25],
        }
    )
    test = pd.DataFrame(
        {
            "gfs_native_wind": [5.0],
            "ldaps_native_wind": [6.0],
            "hour_sin": [0.5],
        }
    )
    targets = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
    return FeatureBundle(
        base=base,
        x_train={target: train.copy() for target in targets},
        x_test={target: test.copy() for target in targets},
        feature_columns={target: list(train.columns) for target in targets},
        audit={"nested": {"values": [1, 2]}},
    )


@pytest.fixture
def contract(tmp_path: Path) -> dict[str, object]:
    root = tmp_path / "external"
    root.mkdir()
    times = [
        "2024-01-01 00:00",
        "2024-01-01 01:00",
        "2025-01-01 00:00",
    ]
    pd.DataFrame(
        {
            "forecast_kst_dtm": times,
            "gefs_geavg_gust_surface_g3": [5.0, 6.0, 7.0],
            "gefs_geavg_u10_g3": [3.0, 4.0, 5.0],
            "gefs_geavg_v10_g3": [4.0, 3.0, 0.0],
            "gefs_geavg_u925_g3": [4.0, 5.0, 6.0],
            "gefs_geavg_v925_g3": [4.0, 3.0, 0.0],
            "gefs_geavg_u850_g3": [5.0, 6.0, 7.0],
            "gefs_geavg_v850_g3": [4.0, 3.0, 0.0],
            "gefs_geavg_wind_speed_10_g3": [5.0, 5.0, 5.0],
            "gefs_geavg_wind_direction_10_g3": [10.0, 20.0, 30.0],
            "gefs_geavg_wind_speed_925_g3": [5.7, 5.8, 6.0],
            "gefs_geavg_wind_direction_925_g3": [15.0, 25.0, 35.0],
            "gefs_geavg_wind_speed_850_g3": [6.4, 6.7, 7.0],
            "gefs_geavg_wind_direction_850_g3": [20.0, 30.0, 40.0],
            "gefs_gespr_u10_g3": [0.1, 0.2, 0.3],
        }
    ).to_csv(root / "gefs.csv", index=False)
    pd.DataFrame(
        {
            "forecast_kst_dtm": times,
            "kma_temp_1h": [1.0, 2.0, 3.0],
        }
    ).to_csv(root / "kma.csv", index=False)
    pd.DataFrame(
        {
            "forecast_kst_dtm": times,
            **{
                f"ecmwf_ifs_{component}{level}_g3": [1.0, 2.0, 3.0]
                for component in ("u", "v")
                for level in ("10", "925", "850")
            },
            **{
                f"ecmwf_ifs_wind_{kind}_{level}_g3": [1.0, 2.0, 3.0]
                for kind in ("speed", "direction")
                for level in ("10", "925", "850")
            },
        }
    ).to_csv(root / "ecmwf_det.csv", index=False)
    pd.DataFrame(
        {
            "forecast_kst_dtm": times,
            **{
                f"ecmwf_enfo_{component}10_{member}_g3": [1.0, 2.0, 3.0]
                for member in ("cf", "pf1", "pf2")
                for component in ("u", "v")
            },
        }
    ).to_csv(root / "ecmwf_enfo.csv", index=False)
    pd.DataFrame(
        {
            "forecast_kst_dtm": times,
            "ecmwf_ifs_t2m_g3": [1.0, 2.0, 3.0],
            "ecmwf_ifs_sp_g3": [1.0, 2.0, 3.0],
            "ecmwf_ifs_t850_g3": [1.0, 2.0, 3.0],
            "ecmwf_ifs_r850_g3": [1.0, 2.0, 3.0],
        }
    ).to_csv(root / "ecmwf_thermo.csv", index=False)
    return {
        "external_root": str(root),
        "blocks": {
            "gefs": {"wide": "gefs.csv"},
            "kma_safe": {"wide": "kma.csv"},
            "ecmwf_det": {"wide": "ecmwf_det.csv"},
            "ecmwf_enfo": {"wide": "ecmwf_enfo.csv"},
            "ecmwf_thermo": {"wide": "ecmwf_thermo.csv"},
        },
    }


def test_gefs_mean_bundle_retains_both_native_sources(
    base_bundle, contract, catalog
) -> None:
    candidate = catalog.by_run_id["g3a_lgb_both_gefs_mean"]

    result = build_g3a_bundle(base_bundle, candidate, contract)

    columns = set(result.x_train["kpx_group_3"].columns)
    assert any(name.startswith("gfs_") for name in columns)
    assert any(name.startswith("ldaps_") for name in columns)
    assert any(name.startswith("v6_gefs_mean_") for name in columns)
    assert not any(name.startswith("v6_kma_safe_") for name in columns)
    assert not any("ecmwf" in name for name in columns)


def test_ecmwf_atomic_blocks_are_disjoint(base_bundle, contract, catalog) -> None:
    enfo = build_g3a_bundle(
        base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_enfo"], contract
    )

    columns = set(enfo.x_train["kpx_group_3"].columns)
    assert any(name.startswith("v6_ecmwf_enfo_") for name in columns)
    assert not any(name.startswith("v6_ecmwf_det_") for name in columns)
    assert not any(
        name in {"v6_ecmwf_t2m", "v6_ecmwf_t850", "v6_ecmwf_r850"}
        for name in columns
    )


def test_build_does_not_mutate_base_bundle(base_bundle, contract, catalog) -> None:
    before = fingerprint_bundle(base_bundle)

    build_g3a_bundle(
        base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_det"], contract
    )

    assert fingerprint_bundle(base_bundle) == before


def test_candidate_schema_is_invariant_to_build_order(
    base_bundle, contract, catalog
) -> None:
    det_first = build_g3a_bundle(
        base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_det"], contract
    )
    enfo_second = build_g3a_bundle(
        base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_enfo"], contract
    )
    enfo_first = build_g3a_bundle(
        base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_enfo"], contract
    )
    det_second = build_g3a_bundle(
        base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_det"], contract
    )

    assert fingerprint_bundle(det_first) == fingerprint_bundle(det_second)
    assert fingerprint_bundle(enfo_first) == fingerprint_bundle(enfo_second)


def test_clone_deep_copies_frames_feature_lists_and_audit(base_bundle) -> None:
    cloned = clone_feature_bundle(base_bundle)

    cloned.x_train["kpx_group_3"].iloc[0, 0] = 999.0
    cloned.feature_columns["kpx_group_3"].append("poison")
    cloned.audit["nested"]["values"].append(3)

    assert base_bundle.x_train["kpx_group_3"].iloc[0, 0] == 1.0
    assert "poison" not in base_bundle.feature_columns["kpx_group_3"]
    assert base_bundle.audit == {"nested": {"values": [1, 2]}}


def test_det_enfo_package_allows_only_identical_shared_availability(
    base_bundle, contract, catalog
) -> None:
    result = build_g3a_bundle(
        base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_det_enfo"], contract
    )

    columns = result.x_train["kpx_group_3"].columns
    assert columns.is_unique
    assert list(columns).count("v6_ecmwf_available") == 1
    assert any(name.startswith("v6_ecmwf_det_") for name in columns)
    assert any(name.startswith("v6_ecmwf_enfo_") for name in columns)


def test_feature_lineage_comes_from_explicit_block_metadata(
    base_bundle, contract, catalog
) -> None:
    candidate = catalog.by_run_id["g3a_lgb_both_ecmwf_enfo"]
    result = build_g3a_bundle(base_bundle, candidate, contract)

    lineage = feature_lineage_rows(result, candidate)

    assert set(lineage["run_id"]) == {candidate.run_id}
    assert set(lineage["target"]) == {"kpx_group_3"}
    assert set(lineage["block_id"]) == {"ecmwf_enfo_g3"}
    assert set(lineage["source_id"]) == {"ecmwf_enfo"}
    assert set(lineage["independence_family"]) == {"ECMWF_FAMILY"}
    assert set(lineage["source_lineage"]) == {"EXTERNAL|EXTERNAL:ecmwf_enfo"}

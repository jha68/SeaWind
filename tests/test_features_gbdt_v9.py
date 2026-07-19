from __future__ import annotations

import copy
import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from gbdt_v9 import canonical_sha256, load_v9_catalog, load_v9_contract


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST_PATH = ROOT / "configs" / "gbdt_v9_feature_manifest.json"
SOURCE_MANIFEST_HASH = (
    "75764f15ec3ddb83a8626560c1ea30d1107777b200ddec5879e7f6f4a9f83381"
)
FORBIDDEN_TOKENS = (
    "actual",
    "availability_kst_dtm",
    "candidate_prediction",
    "cutoff_kst_dtm",
    "filename",
    "issue_kst_dtm",
    "oof",
    "path",
    "prediction",
    "score",
)


def _features_module():
    spec = importlib.util.find_spec("features_gbdt_v9")
    assert spec is not None, "features_gbdt_v9 must implement the Task 3 contract"
    return importlib.import_module("features_gbdt_v9")


@pytest.fixture(scope="module")
def features():
    return _features_module()


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    payload = json.loads(SOURCE_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert payload["config_sha256"] == SOURCE_MANIFEST_HASH
    assert canonical_sha256(payload) == SOURCE_MANIFEST_HASH
    return payload


def _native_frame(rows: int, offset: int = 0) -> pd.DataFrame:
    values = np.arange(offset, offset + rows, dtype=float)
    frame = pd.DataFrame(
        {
            "native_int": pd.Series(np.arange(rows), dtype="int64"),
            "native_nan": pd.Series([np.nan, *([2.5] * max(rows - 1, 0))], dtype="float64"),
            "gfs_heightAboveGround_10_10u_mean": 1.0 + values,
            "gfs_heightAboveGround_10_10v_mean": 0.5 + values,
            "ldaps_heightAboveGround_10_10u_mean": 0.5 + values,
            "ldaps_heightAboveGround_10_10v_mean": 0.25 + values,
        }
    )
    return frame


def _base_bundle() -> FeatureBundle:
    train_times = pd.date_range("2023-01-20 01:00:00", periods=2, freq="h")
    test_times = pd.date_range("2023-01-20 03:00:00", periods=1, freq="h")
    train_df = pd.DataFrame({"forecast_kst_dtm": train_times})
    test_df = pd.DataFrame({"forecast_kst_dtm": test_times})
    for target in TARGET_COLS:
        train_df[target] = [100.0, 200.0]
    base = BaseFeatureFrames(
        train_df=train_df,
        test_df=test_df,
        train_spatial={target: pd.DataFrame() for target in TARGET_COLS},
        test_spatial={target: pd.DataFrame() for target in TARGET_COLS},
        spatial_metadata=pd.DataFrame(),
    )
    x_train = {target: _native_frame(2) for target in TARGET_COLS}
    x_test = {target: _native_frame(1, offset=2) for target in TARGET_COLS}
    return FeatureBundle(
        base=base,
        x_train=x_train,
        x_test=x_test,
        feature_columns={target: list(frame.columns) for target, frame in x_train.items()},
        audit={"seed": {"mutable": [1, 2]}},
    )


def _manifest_features(
    manifest: dict[str, Any], block_id: str, target: str
) -> list[str]:
    return [
        str(entry["feature"])
        for entry in manifest["features"]
        if entry["block_id"] == block_id and target in entry["target_scope"]
    ]


def _source_frame(manifest: dict[str, Any], block_id: str) -> pd.DataFrame:
    times = pd.date_range("2023-01-20 01:00:00", periods=3, freq="h")
    columns = sorted(
        {
            str(entry["feature"])
            for entry in manifest["features"]
            if entry["block_id"] == block_id
        }
    )
    frame = pd.DataFrame({"forecast_kst_dtm": times})
    for index, column in enumerate(columns, start=1):
        frame[column] = pd.Series(
            [float(index), float(index + 1), float(index + 2)], dtype="float64"
        )
    for entry in manifest["features"]:
        if entry["block_id"] != block_id or not entry["is_quality_flag"]:
            continue
        column = str(entry["feature"])
        if column.endswith("_was_missing"):
            frame[column] = pd.Series([0.0, 1.0, 0.0], dtype="float64")
        elif column.endswith("_selected_variable_count"):
            frame[column] = pd.Series([4.0, 8.0, 4.0], dtype="float64")
    frame[f"{block_id}_selected_issue_kst_dtm"] = pd.Timestamp("2023-01-19 03:00:00")
    frame[f"{block_id}_provider_path"] = "/forbidden/provider/object"
    return frame


def _source_frames(manifest: dict[str, Any]) -> dict[str, pd.DataFrame]:
    frames = {
        block_id: _source_frame(manifest, block_id)
        for block_id in ("kma_compact", "gefs", "ecmwf_det")
    }
    kma = frames["kma_compact"]
    kma["kma_east_wind_component"] = [1.0, 3.0, np.nan]
    kma["kma_north_wind_component"] = [0.0, 4.0, np.nan]
    kma["kma_component_wind_speed"] = [1.0, 5.0, np.nan]
    kma["kma_component_wind_speed_cubed"] = [1.0, 125.0, np.nan]
    kma["kma_component_wind_dir_sin"] = [0.0, 0.8, np.nan]
    kma["kma_component_wind_dir_cos"] = [1.0, 0.6, np.nan]
    kma["kma_cheoram_east_wind_component"] = [2.0, 1.0, 4.0]
    kma["kma_cheoram_north_wind_component"] = [0.0, 0.0, 3.0]
    kma["kma_cheoram_component_wind_speed"] = [2.0, 1.0, 5.0]
    kma["kma_cheoram_component_wind_speed_cubed"] = [8.0, 1.0, 125.0]
    kma["kma_cheoram_component_wind_dir_sin"] = [0.0, 0.0, 0.6]
    kma["kma_cheoram_component_wind_dir_cos"] = [1.0, 1.0, 0.8]
    return frames


def _catalog_candidates() -> dict[str, Any]:
    contract = load_v9_contract(ROOT / "configs" / "gbdt_v9_contract.json")
    catalog = load_v9_catalog(ROOT / "configs" / "gbdt_v9_candidate_catalog.json", contract)
    return {candidate.candidate_id: candidate for candidate in catalog.candidates[:6]}


def _bundle_fingerprint(bundle: FeatureBundle) -> str:
    payload: dict[str, Any] = {
        "feature_columns": copy.deepcopy(bundle.feature_columns),
        "audit": copy.deepcopy(bundle.audit),
        "train": {},
        "test": {},
    }
    for split, frames in (("train", bundle.x_train), ("test", bundle.x_test)):
        for target, frame in frames.items():
            payload[split][target] = {
                "columns": list(frame.columns),
                "dtypes": frame.dtypes.astype(str).tolist(),
                "values": frame.astype(object).where(frame.notna(), None).values.tolist(),
            }
    return canonical_sha256(payload)


def _assert_block_integrity(
    block: Any,
    *,
    expected: list[str],
    cap: int,
    source_tokens: set[str],
) -> None:
    assert list(block.train.columns) == expected
    assert list(block.test.columns) == expected
    assert len(expected) <= cap
    assert block.train.dtypes.astype(str).tolist() == ["float64"] * len(expected)
    assert block.test.dtypes.astype(str).tolist() == ["float64"] * len(expected)
    assert list(block.lineage) == expected
    assert all(block.lineage[column] for column in expected)
    assert set().union(*(set(block.lineage[column]) for column in expected)).issuperset(
        source_tokens
    )
    assert not any(
        token in column.lower() for column in expected for token in FORBIDDEN_TOKENS
    )


def test_task3_module_contract_exists() -> None:
    _features_module()


def test_kma_compact_exact_projection_and_cross_source_physics(
    features, manifest: dict[str, Any]
) -> None:
    base = _base_bundle()
    source = _source_frames(manifest)["kma_compact"]
    block = features.build_kma_compact(
        base, source, "kpx_group_1", manifest
    )
    raw = _manifest_features(manifest, "kma_compact", "kpx_group_1")
    derived = [
        f"v9_kma_station_{quantity}_{stat}"
        for quantity in ("component_speed", "u", "v")
        for stat in ("mean", "min", "max", "range", "samsu_minus_cheoram")
    ]
    derived += [
        f"v9_kma_{native}_10m_{metric}"
        for native in ("gfs", "ldaps")
        for metric in (
            "speed_difference",
            "speed_ratio",
            "vector_distance",
            "direction_difference",
            "direction_alignment",
            "direction_cross_product",
        )
    ]
    expected = sorted(raw + derived)
    _assert_block_integrity(
        block,
        expected=expected,
        cap=int(manifest["frozen_caps"]["kma_compact"]),
        source_tokens={"kma_safe"},
    )
    assert block.train.loc[0, "kma_east_wind_component"] == 1.0
    assert block.train.loc[1, "kma_north_wind_component"] == 4.0
    assert block.train.loc[1, "kma_component_wind_speed_cubed"] == 125.0
    assert block.train.loc[0, "kma_component_wind_dir_sin"] == 0.0
    assert block.train.loc[0, "kma_component_wind_dir_cos"] == 1.0
    assert block.train.loc[0, "v9_kma_station_component_speed_range"] == 1.0
    assert block.train.loc[1, "v9_kma_station_u_samsu_minus_cheoram"] == 2.0
    assert np.isnan(block.test.loc[0, "kma_east_wind_component"])
    assert np.isnan(block.train.loc[0, "v9_kma_gfs_10m_direction_difference"])
    assert np.isfinite(block.train.loc[1, "v9_kma_gfs_10m_vector_distance"])
    assert np.isfinite(block.train.loc[1, "v9_kma_ldaps_10m_speed_ratio"])


def test_kma_quality_fields_fail_closed_outside_frozen_bounds(
    features, manifest: dict[str, Any]
) -> None:
    source = _source_frames(manifest)["kma_compact"]
    source.loc[0, "kma_wind_speed_was_missing"] = 2.0
    with pytest.raises(ValueError, match="quality.*bounded|was_missing.*0.*1"):
        features.build_kma_compact(
            _base_bundle(), source, "kpx_group_1", manifest
        )


def test_cross_source_speed_ratios_use_frozen_floor_and_upper_bound(
    features, manifest: dict[str, Any]
) -> None:
    source = _source_frames(manifest)["kma_compact"]
    source.loc[0, "kma_east_wind_component"] = 100.0
    source.loc[0, "kma_north_wind_component"] = 0.0
    block = features.build_kma_compact(
        _base_bundle(), source, "kpx_group_1", manifest
    )
    assert features.RATIO_DENOMINATOR_FLOOR_MPS == 0.5
    assert features.SPEED_RATIO_UPPER_BOUND == 20.0
    assert block.train.loc[0, "v9_kma_gfs_10m_speed_ratio"] == 20.0


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (
            "kma_compact_selected_issue_kst_dtm",
            pd.Timestamp("2023-01-19 14:00:00"),
            "strictly before.*cutoff|at or after.*cutoff",
        ),
        ("later_issue_fallback_flag", 1, "later issue fallback|substitution"),
    ],
)
def test_atomic_builder_rejects_noncausal_source_selection_metadata(
    features,
    manifest: dict[str, Any],
    column: str,
    value: object,
    message: str,
) -> None:
    source = _source_frames(manifest)["kma_compact"]
    source[column] = value
    with pytest.raises(ValueError, match=message):
        features.build_kma_compact(
            _base_bundle(), source, "kpx_group_1", manifest
        )


def test_gefs_compact_is_target_local_and_contains_spread_shear_and_disagreement(
    features, manifest: dict[str, Any]
) -> None:
    base = _base_bundle()
    source = _source_frames(manifest)["gefs"]
    block = features.build_gefs_compact(base, source, "kpx_group_2", manifest)
    raw = _manifest_features(manifest, "gefs", "kpx_group_2")
    derived = [
        f"v9_gefs_direction_{level}_{component}"
        for level in ("10", "925", "850")
        for component in ("sin", "cos")
    ]
    derived += [
        "v9_gefs_speed_shear_925_minus_10",
        "v9_gefs_speed_shear_850_minus_925",
        "v9_gefs_speed_shear_850_minus_10",
        "v9_gefs_direction_alignment_925_10",
        "v9_gefs_direction_alignment_850_925",
        "v9_gefs_direction_alignment_850_10",
    ]
    derived += [
        f"v9_gefs_{native}_10m_{metric}"
        for native in ("gfs", "ldaps")
        for metric in (
            "speed_difference",
            "speed_ratio",
            "vector_distance",
            "direction_difference",
            "direction_alignment",
            "direction_cross_product",
        )
    ]
    expected = sorted(raw + derived)
    _assert_block_integrity(
        block,
        expected=expected,
        cap=int(manifest["frozen_caps"]["gefs"]),
        source_tokens={"gefs"},
    )
    assert len(expected) == 47
    assert all(not column.endswith(("_g1", "_g3")) for column in raw)
    assert {
        "gefs_geavg_gust_surface_g2",
        "gefs_geavg_u10_g2",
        "gefs_geavg_v925_g2",
        "gefs_geavg_wind_speed_850_g2",
        "gefs_gespr_component_magnitude_10_g2",
    }.issubset(block.train.columns)
    assert np.isfinite(block.train.loc[0, "v9_gefs_speed_shear_850_minus_10"])
    assert np.isfinite(block.train.loc[1, "v9_gefs_gfs_10m_vector_distance"])


def test_ecmwf_compact_is_g3_only_and_contains_vertical_and_source_distances(
    features, manifest: dict[str, Any]
) -> None:
    base = _base_bundle()
    sources = _source_frames(manifest)
    gefs = features.build_gefs_compact(base, sources["gefs"], "kpx_group_3", manifest)
    augmented = _bundle_with_one_block(base, "kpx_group_3", gefs)
    block = features.build_ecmwf_det_compact(
        augmented, sources["ecmwf_det"], "kpx_group_3", manifest
    )
    raw = _manifest_features(manifest, "ecmwf_det", "kpx_group_3")
    derived = [
        f"v9_ecmwf_direction_{level}_{component}"
        for level in ("10", "925", "850")
        for component in ("sin", "cos")
    ]
    derived += [
        "v9_ecmwf_speed_shear_925_minus_10",
        "v9_ecmwf_speed_shear_850_minus_925",
        "v9_ecmwf_speed_shear_850_minus_10",
        "v9_ecmwf_direction_alignment_925_10",
        "v9_ecmwf_direction_alignment_850_925",
        "v9_ecmwf_direction_alignment_850_10",
    ]
    derived += [
        f"v9_ecmwf_{source}_10m_{metric}"
        for source in ("gfs", "ldaps", "gefs")
        for metric in (
            "speed_difference",
            "vector_distance",
            "direction_difference",
            "direction_alignment",
        )
    ]
    expected = sorted(raw + derived)
    _assert_block_integrity(
        block,
        expected=expected,
        cap=int(manifest["frozen_caps"]["ecmwf_det"]),
        source_tokens={"ecmwf_det"},
    )
    assert len(expected) == 36
    assert np.isfinite(block.train.loc[0, "v9_ecmwf_speed_shear_925_minus_10"])
    assert np.isfinite(block.train.loc[1, "v9_ecmwf_direction_alignment_850_10"])
    assert np.isfinite(block.train.loc[1, "v9_ecmwf_gefs_10m_vector_distance"])
    for target in ("kpx_group_1", "kpx_group_2"):
        with pytest.raises(ValueError, match="G3-only|kpx_group_3"):
            features.build_ecmwf_det_compact(
                base, sources["ecmwf_det"], target, manifest
            )


def _bundle_with_one_block(
    base: FeatureBundle, target: str, block: Any
) -> FeatureBundle:
    x_train = {name: frame.copy(deep=True) for name, frame in base.x_train.items()}
    x_test = {name: frame.copy(deep=True) for name, frame in base.x_test.items()}
    x_train[target] = pd.concat([x_train[target], block.train], axis=1)
    x_test[target] = pd.concat([x_test[target], block.test], axis=1)
    return FeatureBundle(
        base=base.base,
        x_train=x_train,
        x_test=x_test,
        feature_columns={name: list(frame.columns) for name, frame in x_train.items()},
        audit=copy.deepcopy(base.audit),
    )


def test_cumulative_candidates_are_immutable_nested_and_order_invariant(
    features, manifest: dict[str, Any]
) -> None:
    base = _base_bundle()
    before = _bundle_fingerprint(base)
    sources = _source_frames(manifest)
    candidates = _catalog_candidates()
    built = {
        candidate_id: features.build_v9_bundle(
            base, candidates[candidate_id], sources, manifest
        )
        for candidate_id in ("C0", "C2", "C3", "C4", "C5")
    }
    assert _bundle_fingerprint(base) == before
    assert built["C0"] is not base
    for target in TARGET_COLS:
        assert list(built["C0"].x_train[target].columns) == list(
            base.x_train[target].columns
        )
        assert built["C0"].x_train[target].dtypes.astype(str).tolist() == base.x_train[
            target
        ].dtypes.astype(str).tolist()
        assert np.isnan(built["C0"].x_train[target].loc[0, "native_nan"])
        schemas = [set(built[candidate].feature_columns[target]) for candidate in ("C2", "C3", "C4", "C5")]
        assert schemas[0] < schemas[1]
        assert schemas[1].issubset(schemas[2])
        assert schemas[2] < schemas[3]
        for smaller, larger in zip(("C2", "C3", "C4"), ("C3", "C4", "C5")):
            small_columns = built[smaller].feature_columns[target]
            assert built[larger].feature_columns[target][: len(small_columns)] == small_columns
        assert built["C5"].x_train[target].dtypes.astype(str).tolist() == built[
            "C5"
        ].x_test[target].dtypes.astype(str).tolist()
        interaction_columns = [
            column
            for column, block_id in built["C5"].audit["v9"]["block_membership"][target].items()
            if block_id == "interaction"
        ]
        assert interaction_columns
        assert len(interaction_columns) <= int(manifest["frozen_caps"]["interaction"])
        assert "v9_interaction_nwp_cf_proxy" in interaction_columns
        assert not any(
            forbidden in column.lower()
            for column in interaction_columns
            for forbidden in ("actual", "candidate_prediction", "oof", "prediction")
        )
        vertical_lineage = (
            {"gefs", "ecmwf_det"}
            if target == "kpx_group_3"
            else {"gefs"}
        )
        for level in ("925", "850"):
            for stat in ("mean", "range"):
                column = f"v9_interaction_vertical_{level}_speed_{stat}"
                assert set(built["C5"].audit["v9"]["lineage"][target][column]) == vertical_lineage
    assert not any(
        column.startswith("ecmwf_") or column.startswith("v9_ecmwf_")
        for target in ("kpx_group_1", "kpx_group_2")
        for column in built["C5"].feature_columns[target]
    )

    reverse_full = features.build_v9_bundle(base, candidates["C4"], sources, manifest)
    reverse_kma = features.build_v9_bundle(base, candidates["C2"], sources, manifest)
    forward_kma = features.build_v9_bundle(base, candidates["C2"], sources, manifest)
    forward_full = features.build_v9_bundle(base, candidates["C4"], sources, manifest)
    assert reverse_full.audit["v9"]["schema_hashes"] == forward_full.audit["v9"]["schema_hashes"]
    assert reverse_kma.audit["v9"]["schema_hashes"] == forward_kma.audit["v9"]["schema_hashes"]


def test_candidate_build_rejects_frozen_catalog_block_sequence_drift(
    features, manifest: dict[str, Any]
) -> None:
    candidate = _catalog_candidates()["C2"]
    tampered = {
        "candidate_id": candidate.candidate_id,
        "run_id": candidate.run_id,
        "target_blocks": {
            "kpx_group_1": [],
            "kpx_group_2": ["kma_compact"],
            "kpx_group_3": ["kma_compact"],
        },
    }
    with pytest.raises(ValueError, match="frozen.*block|block.*sequence"):
        features.build_v9_bundle(
            _base_bundle(), tampered, _source_frames(manifest), manifest
        )


def test_candidate_build_rejects_native_frame_row_or_index_drift(
    features, manifest: dict[str, Any]
) -> None:
    base = _base_bundle()
    base.x_train["kpx_group_1"].index = pd.Index([10, 11])
    with pytest.raises(ValueError, match="row.*parity|index.*parity"):
        features.build_v9_bundle(
            base,
            _catalog_candidates()["C2"],
            _source_frames(manifest),
            manifest,
        )


def test_final_schema_materializes_every_c0_c5_target_and_fails_closed(
    features, manifest: dict[str, Any], tmp_path: Path
) -> None:
    base = _base_bundle()
    candidates = _catalog_candidates()
    sources = _source_frames(manifest)
    bundles = {
        candidate_id: features.build_v9_bundle(
            base, candidates[candidate_id], sources, manifest
        )
        for candidate_id in ("C0", "C1", "C2", "C3", "C4", "C5")
    }
    output = tmp_path / "gbdt_v9_final_feature_schema.json"
    payload = features.write_v9_final_feature_schema(bundles, manifest, output)
    assert output.read_text(encoding="utf-8").endswith("\n")
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert payload["manifest_kind"] == "FINAL_CANDIDATE_SCHEMA"
    assert payload["gate_state"] == "PASS"
    assert payload["source_allowlist_manifest_sha256"] == SOURCE_MANIFEST_HASH
    assert payload["config_sha256"] == canonical_sha256(payload)
    assert [candidate["candidate_id"] for candidate in payload["candidates"]] == [
        "C0",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
    ]
    assert sum(len(candidate["targets"]) for candidate in payload["candidates"]) == 18
    c5 = payload["candidates"][-1]
    for target in TARGET_COLS:
        schema = c5["targets"][target]
        reconstructed = features.materialize_v9_candidate_target_schema(
            payload, "C5", target
        )
        assert schema["feature_count"] == len(reconstructed)
        assert [entry["position"] for entry in reconstructed] == list(
            range(len(reconstructed))
        )
        assert all(
            tuple(entry) == ("position", "feature", "dtype", "source_lineage", "block_id")
            for entry in reconstructed
        )
        assert any(entry["block_id"] == "interaction" for entry in reconstructed)
    assert payload["mos"]["state"] == "DEFERRED_CONDITIONAL_C6"
    assert len(payload["mos"]["contract_columns"]) == 6

    changed_source = copy.deepcopy(manifest)
    changed_source["config_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source.*hash|allowlist.*hash"):
        features.write_v9_final_feature_schema(
            bundles, changed_source, tmp_path / "changed.json"
        )

    mutated = copy.deepcopy(bundles)
    mutated["C5"].x_train["kpx_group_1"]["late_mutation"] = 1.0
    with pytest.raises(ValueError, match="schema mutation|schema.*drift"):
        features.write_v9_final_feature_schema(
            mutated, manifest, tmp_path / "mutated.json"
        )

    bad_mos = copy.deepcopy(manifest)
    bad_mos["deferred_blocks"]["mos"]["contract_columns"] = ["wrong"] * 6
    bad_mos["config_sha256"] = canonical_sha256(bad_mos)
    with pytest.raises(ValueError, match="MOS schema mismatch"):
        features.write_v9_final_feature_schema(
            bundles, bad_mos, tmp_path / "bad_mos.json"
        )

    noncumulative = copy.deepcopy(bundles)
    substituted = copy.deepcopy(bundles["C2"])
    substituted.audit["v9"]["candidate_id"] = "C3"
    substituted.audit["v9"]["run_id"] = "v9_lgb_kma_gefs"
    noncumulative["C3"] = substituted
    with pytest.raises(ValueError, match="cumulative|frozen.*block"):
        features.write_v9_final_feature_schema(
            noncumulative, manifest, tmp_path / "noncumulative.json"
        )


def test_factorized_final_schema_reconstructs_every_candidate_target_exactly(
    features, manifest: dict[str, Any], tmp_path: Path
) -> None:
    base = _base_bundle()
    candidates = _catalog_candidates()
    sources = _source_frames(manifest)
    bundles = {
        candidate_id: features.build_v9_bundle(
            base, candidates[candidate_id], sources, manifest
        )
        for candidate_id in ("C0", "C1", "C2", "C3", "C4", "C5")
    }
    payload = features.write_v9_final_feature_schema(
        bundles, manifest, tmp_path / "factorized.json"
    )
    assert "schema_definitions" in payload
    assert payload["derived_feature_contract"]["ratio_denominator_floor_mps"] == 0.5
    assert payload["derived_feature_contract"]["capacity_factor_proxy"][
        "uses_model_predictions"
    ] is False
    for candidate_id, bundle in bundles.items():
        for target in TARGET_COLS:
            reconstructed = features.materialize_v9_candidate_target_schema(
                payload, candidate_id, target
            )
            expected = [
                {
                    "position": position,
                    "feature": column,
                    "dtype": str(bundle.x_train[target][column].dtype),
                    "source_lineage": bundle.audit["v9"]["lineage"][target][column],
                    "block_id": bundle.audit["v9"]["block_membership"][target][column],
                }
                for position, column in enumerate(bundle.feature_columns[target])
            ]
            assert reconstructed == expected

    alternate = copy.deepcopy(payload)
    alternate["source_allowlist_manifest_sha256"] = "0" * 64
    alternate["config_sha256"] = canonical_sha256(alternate)
    with pytest.raises(ValueError, match="source allowlist.*hash|frozen.*source"):
        features.materialize_v9_candidate_target_schema(
            alternate, "C5", "kpx_group_3"
        )

    wrong_run = copy.deepcopy(payload)
    wrong_run["candidates"][-1]["run_id"] = "v9_lgb_invented"
    wrong_run["config_sha256"] = canonical_sha256(wrong_run)
    with pytest.raises(ValueError, match="run ID|catalog"):
        features.materialize_v9_candidate_target_schema(
            wrong_run, "C5", "kpx_group_3"
        )

    formula_drift = copy.deepcopy(payload)
    formula_drift["derived_feature_contract"]["ratio_denominator_floor_mps"] = 0.1
    formula_drift["config_sha256"] = canonical_sha256(formula_drift)
    with pytest.raises(ValueError, match="derived feature contract|ratio.*floor"):
        features.materialize_v9_candidate_target_schema(
            formula_drift, "C5", "kpx_group_3"
        )

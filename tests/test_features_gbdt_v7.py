from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import features_gbdt_v7 as features


def _frame(columns: dict[str, list[object]], lineage: dict[str, frozenset[str]]):
    frame = pd.DataFrame(columns)
    frame.attrs["lineage"] = lineage
    return frame


def test_cross_source_feature_is_rejected_by_metadata_not_name():
    lineage = {"innocent_name": frozenset({"GFS", "LDAPS"})}

    with pytest.raises(ValueError, match="source lineage"):
        features.validate_role_allowlist(
            ["innocent_name"], lineage, {"GFS", "TIME", "STATIC"}
        )


def test_role_allowlists_enforce_source_purity_and_hierarchical_external_tokens():
    lineage = {
        "gfs_wind": frozenset({"GFS"}),
        "ext_wind": frozenset({"EXTERNAL", "EXTERNAL:gefs"}),
        "hour": frozenset({"TIME"}),
    }

    features.validate_role_allowlist(
        ["gfs_wind", "ext_wind", "hour"],
        lineage,
        features.ROLE_ALLOWLISTS["P_gfs_ext_lgb"],
        eligible_external_sources={"gefs"},
    )
    with pytest.raises(ValueError, match="source lineage"):
        features.validate_role_allowlist(
            ["gfs_wind"],
            lineage,
            features.ROLE_ALLOWLISTS["P_ext_only_lgb"],
        )
    with pytest.raises(ValueError, match="eligible external"):
        features.validate_role_allowlist(
            ["ext_wind"],
            lineage,
            features.ROLE_ALLOWLISTS["P_gfs_ext_lgb"],
            eligible_external_sources={"kma_safe"},
        )


def test_schema_hash_changes_with_column_order_dtype_or_lineage():
    frame = pd.DataFrame({"a": pd.Series([1.0]), "b": pd.Series([2], dtype="int64")})
    lineage = {"a": frozenset({"GFS"}), "b": frozenset({"TIME"})}

    original = features.feature_schema_hash(frame, lineage)

    assert features.feature_schema_hash(frame[["b", "a"]], lineage) != original
    assert features.feature_schema_hash(frame.astype(float), lineage) != original
    changed = {**lineage, "a": frozenset({"LDAPS"})}
    assert features.feature_schema_hash(frame, changed) != original


def _raw_weather(value: float, source: str = "gfs") -> pd.DataFrame:
    rows = []
    for grid_id, latitude in ((1, 37.0), (2, 37.1)):
        rows.append(
            {
                "forecast_kst_dtm": "2024-01-01 01:00:00",
                "data_available_kst_dtm": "2023-12-31 12:00:00",
                "grid_id": grid_id,
                "latitude": latitude,
                "longitude": 128.0,
                "heightAboveGround_10_10u": value + grid_id,
                "heightAboveGround_10_10v": value,
            }
        )
    return pd.DataFrame(rows)


def _turbines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_2", "kpx_group_3"],
            "turbine_latitude": [37.0, 37.05, 37.1],
            "turbine_longitude": [128.0, 128.0, 128.0],
        }
    )


@pytest.mark.parametrize("source", ["GFS", "LDAPS"])
def test_source_frame_is_built_from_one_raw_source_with_exact_lineage(source):
    frame = features.build_source_frame(
        _raw_weather(3.0, source.lower()), source, _turbines(), "kpx_group_1"
    )

    assert frame.columns[0] == "forecast_kst_dtm"
    assert frame.attrs["lineage"]["forecast_kst_dtm"] == frozenset({"TIME"})
    expected = frozenset({source})
    assert all(
        lineage == expected
        for column, lineage in frame.attrs["lineage"].items()
        if column != "forecast_kst_dtm"
    )
    opposite = "ldaps" if source == "GFS" else "gfs"
    assert not any(opposite in column.lower() for column in frame.columns)


def test_combine_role_frames_rejects_cross_source_contamination():
    keys = ["2024-01-01 01:00:00"]
    gfs = _frame(
        {"forecast_kst_dtm": keys, "gfs_value": [1.0]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "gfs_value": frozenset({"GFS"}),
        },
    )
    ldaps = _frame(
        {"forecast_kst_dtm": keys, "secret": [2.0]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "secret": frozenset({"LDAPS"}),
        },
    )
    calendar = _frame(
        {"forecast_kst_dtm": keys, "hour": [1]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "hour": frozenset({"TIME"}),
        },
    )

    clean = features.combine_role_frames(
        "P_gfs_lgb",
        "kpx_group_1",
        {"GFS": gfs},
        None,
        calendar,
        None,
    )
    assert "gfs_value" in clean
    assert "secret" not in clean

    poisoned = gfs.copy()
    poisoned["secret"] = ldaps["secret"]
    poisoned.attrs["lineage"] = {
        **gfs.attrs["lineage"],
        "secret": frozenset({"LDAPS"}),
    }
    with pytest.raises(ValueError, match="source lineage"):
        features.combine_role_frames(
            "P_gfs_lgb",
            "kpx_group_1",
            {"GFS": poisoned},
            None,
            calendar,
            None,
        )


def _source_selection() -> pd.DataFrame:
    rows = []
    for target in ("kpx_group_1", "kpx_group_2", "kpx_group_3"):
        for source_id, family in (
            ("gefs", "NOAA_GFS_FAMILY"),
            ("kma_safe", "KMA_FAMILY"),
            ("ecmwf_det", "ECMWF_FAMILY"),
        ):
            rows.append(
                {
                    "target": target,
                    "source_id": source_id,
                    "independence_family": family,
                    "eligible_for_fallback": source_id != "ecmwf_det"
                    or target == "kpx_group_3",
                }
            )
    return pd.DataFrame(rows)


def _base_bundle_for_keys(train_keys: pd.DataFrame, test_keys: pd.DataFrame):
    return SimpleNamespace(
        base=SimpleNamespace(
            train_df=train_keys.copy(),
            test_df=test_keys.copy(),
        )
    )


def test_external_frame_preserves_source_and_family_lineage(monkeypatch):
    keys = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.to_datetime(
                ["2024-01-01 01:00:00", "2025-01-01 01:00:00"]
            )
        }
    )

    class Block:
        train = pd.DataFrame({"wind": [1.0]})
        test = pd.DataFrame({"wind": [2.0]})

    monkeypatch.setattr(
        features, "build_phase2_feature_block", lambda *args, **kwargs: Block()
    )
    contract = {
        "source_selection": _source_selection(),
        "base_bundle": _base_bundle_for_keys(
            keys.iloc[[0]].reset_index(drop=True),
            keys.iloc[[1]].reset_index(drop=True),
        ),
        "train_keys": keys.iloc[[0]].reset_index(drop=True),
        "test_keys": keys.iloc[[1]].reset_index(drop=True),
        "blocks": {},
    }

    frame, lineage = features.build_external_frame(contract, "kpx_group_3")

    assert set(frame["split"]) == {"train", "test"}
    external_columns = [column for column in frame if column not in {"split", "forecast_kst_dtm"}]
    assert external_columns
    for column in external_columns:
        assert "EXTERNAL" in lineage[column]
        source_tokens = [token for token in lineage[column] if token.startswith("EXTERNAL:")]
        assert len(source_tokens) == 1
    metadata = frame.attrs["external_metadata"]
    assert {row["independence_family"] for row in metadata} == {
        "NOAA_GFS_FAMILY",
        "KMA_FAMILY",
        "ECMWF_FAMILY",
    }


def test_ecmwf_is_not_materialized_outside_g3_and_open_meteo_fails_closed(monkeypatch):
    selection = _source_selection()
    selection.loc[
        selection["source_id"].eq("ecmwf_det"), "eligible_for_fallback"
    ] = True
    contract = {
        "source_selection": selection,
        "base_bundle": _base_bundle_for_keys(
            pd.DataFrame({"forecast_kst_dtm": ["2024-01-01"]}),
            pd.DataFrame({"forecast_kst_dtm": ["2025-01-01"]}),
        ),
        "train_keys": pd.DataFrame({"forecast_kst_dtm": ["2024-01-01"]}),
        "test_keys": pd.DataFrame({"forecast_kst_dtm": ["2025-01-01"]}),
        "blocks": {},
    }
    class Block:
        train = pd.DataFrame({"wind": [1.0]})
        test = pd.DataFrame({"wind": [2.0]})

    calls: list[str] = []

    def fake_block(_bundle, block_id, _target, _contract):
        calls.append(block_id)
        return Block()

    monkeypatch.setattr(features, "build_phase2_feature_block", fake_block)

    frame, lineage = features.build_external_frame(contract, "kpx_group_1")
    assert not any("ecmwf" in token.lower() for tokens in lineage.values() for token in tokens)
    assert not any("ecmwf" in block_id for block_id in calls)
    assert not any("ecmwf" in column.lower() for column in frame.columns)
    with pytest.raises(ValueError, match="Open-Meteo"):
        features.validate_role_allowlist(
            ["open_meteo_wind"],
            {"open_meteo_wind": frozenset({"EXTERNAL", "EXTERNAL:open_meteo"})},
            features.ROLE_ALLOWLISTS["P_ext_only_lgb"],
            eligible_external_sources={"open_meteo"},
        )


def _bundle_for_manifest() -> features.V7FeatureBundle:
    train = pd.DataFrame({"wind": [1.0, None], "hour": [1, 2]})
    test = pd.DataFrame({"wind": [2.0], "hour": [3]})
    lineage = {
        "wind": frozenset({"GFS"}),
        "hour": frozenset({"TIME"}),
    }
    role = features.RoleFeatureFrames(
        train={"kpx_group_1": train},
        test={"kpx_group_1": test},
        columns={"kpx_group_1": ("wind", "hour")},
        schema_hash={
            "kpx_group_1": features.feature_schema_hash(train, lineage)
        },
    )
    manifest = features.build_lineage_manifest({"P_gfs_lgb": role}, lineage, {})
    return features.V7FeatureBundle(
        labels=pd.DataFrame(),
        sample_keys=pd.DataFrame(),
        roles={"P_gfs_lgb": role},
        lineage=lineage,
        lineage_manifest=manifest,
    )


def test_manifest_is_deterministic_complete_and_atomic(tmp_path):
    bundle = _bundle_for_manifest()
    path = tmp_path / "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv"

    features.write_feature_lineage_manifest(bundle, path)
    first = path.read_bytes()
    features.write_feature_lineage_manifest(bundle, path)

    assert path.read_bytes() == first
    manifest = pd.read_csv(path)
    assert list(manifest.columns) == list(features.MANIFEST_COLUMNS)
    assert set(manifest["feature"]) == {"wind", "hour"}
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("submission.csv"))
    assert not list(tmp_path.rglob("*_submit.csv"))


def test_manifest_writer_rejects_invalid_bundle_before_replacing(tmp_path):
    bundle = _bundle_for_manifest()
    path = tmp_path / "manifest.csv"
    path.write_bytes(b"old")
    poisoned = features.V7FeatureBundle(
        labels=bundle.labels,
        sample_keys=bundle.sample_keys,
        roles=bundle.roles,
        lineage=bundle.lineage,
        lineage_manifest=bundle.lineage_manifest.assign(
            source_lineage="OPEN_METEO"
        ),
    )

    with pytest.raises(ValueError, match="Open-Meteo"):
        features.write_feature_lineage_manifest(poisoned, path)

    assert path.read_bytes() == b"old"


def test_manifest_writer_reconciles_manifest_against_bundle_frames(tmp_path):
    bundle = _bundle_for_manifest()
    path = tmp_path / "manifest.csv"
    poisoned = features.V7FeatureBundle(
        labels=bundle.labels,
        sample_keys=bundle.sample_keys,
        roles=bundle.roles,
        lineage={**bundle.lineage, "wind": frozenset({"LDAPS"})},
        lineage_manifest=bundle.lineage_manifest,
    )

    with pytest.raises(ValueError, match="reconcile|lineage"):
        features.write_feature_lineage_manifest(poisoned, path)

    assert not path.exists()


def test_open_meteo_output_path_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Open-Meteo"):
        features.write_feature_lineage_manifest(
            _bundle_for_manifest(), tmp_path / "open_meteo/manifest.csv"
        )


@pytest.mark.parametrize(
    "source_keys",
    [
        ["2024-01-01 02:00:00", "2024-01-01 01:00:00"],
        ["2024-01-01 01:00:00"],
        ["2024-01-01 01:00:00", "2024-01-01 03:00:00"],
    ],
)
def test_combine_role_frames_requires_exact_ordered_source_keys(source_keys):
    calendar_keys = ["2024-01-01 01:00:00", "2024-01-01 02:00:00"]
    calendar = _frame(
        {"forecast_kst_dtm": calendar_keys, "hour": [1, 2]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "hour": frozenset({"TIME"}),
        },
    )
    source = _frame(
        {"forecast_kst_dtm": source_keys, "gfs_value": list(range(len(source_keys)))},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "gfs_value": frozenset({"GFS"}),
        },
    )

    with pytest.raises(ValueError, match="exact ordered forecast keys"):
        features.combine_role_frames(
            "P_gfs_lgb",
            "kpx_group_1",
            {"GFS": source},
            None,
            calendar,
            None,
        )


def test_combine_role_frames_requires_exact_ordered_static_keys():
    keys = ["2024-01-01 01:00:00", "2024-01-01 02:00:00"]
    calendar = _frame(
        {"forecast_kst_dtm": keys, "hour": [1, 2]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "hour": frozenset({"TIME"}),
        },
    )
    source = _frame(
        {"forecast_kst_dtm": keys, "gfs_value": [1.0, 2.0]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "gfs_value": frozenset({"GFS"}),
        },
    )
    static = _frame(
        {"forecast_kst_dtm": list(reversed(keys)), "capacity": [21_600, 21_600]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "capacity": frozenset({"STATIC"}),
        },
    )

    with pytest.raises(ValueError, match="exact ordered forecast keys"):
        features.combine_role_frames(
            "P_gfs_lgb",
            "kpx_group_1",
            {"GFS": source},
            None,
            calendar,
            static,
        )


def test_external_frame_rejects_declared_keys_not_identical_to_base_bundle(monkeypatch):
    declared_train = pd.DataFrame(
        {"forecast_kst_dtm": pd.to_datetime(["2024-01-01 01:00:00"])}
    )
    declared_test = pd.DataFrame(
        {"forecast_kst_dtm": pd.to_datetime(["2025-01-01 01:00:00"])}
    )
    mismatched_train = pd.DataFrame(
        {"forecast_kst_dtm": pd.to_datetime(["2024-01-01 02:00:00"])}
    )
    contract = {
        "source_selection": _source_selection(),
        "base_bundle": _base_bundle_for_keys(mismatched_train, declared_test),
        "train_keys": declared_train,
        "test_keys": declared_test,
        "blocks": {},
    }
    monkeypatch.setattr(
        features,
        "build_phase2_feature_block",
        lambda *_args, **_kwargs: pytest.fail("external block must not build"),
    )

    with pytest.raises(ValueError, match="base bundle exact ordered forecast keys"):
        features.build_external_frame(contract, "kpx_group_1")


@pytest.mark.parametrize(
    "tokens",
    [
        frozenset({"EXTERNAL:gefs"}),
        frozenset({"EXTERNAL", "EXTERNAL:gefs", "EXTERNAL:kma_safe"}),
        frozenset({"EXTERNAL"}),
    ],
)
def test_external_lineage_requires_base_token_and_exactly_one_source_id(tokens):
    with pytest.raises(ValueError, match="external lineage"):
        features.validate_role_allowlist(
            ["external_wind"],
            {"external_wind": tokens},
            features.ROLE_ALLOWLISTS["P_ext_only_lgb"],
            eligible_external_sources={"gefs", "kma_safe"},
        )


def test_role_rejects_external_source_not_in_frozen_target_selection():
    keys = ["2024-01-01 01:00:00"]
    calendar = _frame(
        {"forecast_kst_dtm": keys, "hour": [1]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "hour": frozenset({"TIME"}),
        },
    )
    external = _frame(
        {"forecast_kst_dtm": keys, "forged": [9.0]},
        {
            "forecast_kst_dtm": frozenset({"TIME"}),
            "forged": frozenset({"EXTERNAL", "EXTERNAL:not_selected"}),
        },
    )
    external.attrs["eligible_external_sources"] = frozenset({"gefs"})
    external.attrs["external_metadata"] = []

    with pytest.raises(ValueError, match="eligible external"):
        features.combine_role_frames(
            "P_ext_only_lgb",
            "kpx_group_1",
            {},
            external,
            calendar,
            None,
        )


def _external_bundle_for_manifest() -> features.V7FeatureBundle:
    train = pd.DataFrame({"external_wind": [1.0, None]})
    test = pd.DataFrame({"external_wind": [2.0]})
    lineage = {
        "external_wind": frozenset({"EXTERNAL", "EXTERNAL:gefs"}),
    }
    role = features.RoleFeatureFrames(
        train={"kpx_group_1": train},
        test={"kpx_group_1": test},
        columns={"kpx_group_1": ("external_wind",)},
        schema_hash={
            "kpx_group_1": features.feature_schema_hash(train, lineage)
        },
    )
    manifest = features.build_lineage_manifest(
        {"P_ext_only_lgb": role},
        lineage,
        {
            "external_wind": {
                "source_id": "gefs",
                "independence_family": "NOAA_GFS_FAMILY",
            }
        },
    )
    return features.V7FeatureBundle(
        labels=pd.DataFrame(),
        sample_keys=pd.DataFrame(),
        roles={"P_ext_only_lgb": role},
        lineage=lineage,
        lineage_manifest=manifest,
    )


@pytest.mark.parametrize(
    ("column", "forged"),
    [
        ("external_source_id", "kma_safe"),
        ("independence_family", "KMA_FAMILY"),
    ],
)
def test_manifest_writer_reconciles_external_provenance(column, forged, tmp_path):
    bundle = _external_bundle_for_manifest()
    poisoned_manifest = bundle.lineage_manifest.copy()
    poisoned_manifest.loc[:, column] = forged
    poisoned = features.V7FeatureBundle(
        labels=bundle.labels,
        sample_keys=bundle.sample_keys,
        roles=bundle.roles,
        lineage=bundle.lineage,
        lineage_manifest=poisoned_manifest,
    )

    with pytest.raises(ValueError, match="external provenance|independence family"):
        features.write_feature_lineage_manifest(poisoned, tmp_path / "manifest.csv")


@pytest.mark.parametrize(
    "flag",
    ["--contract", "--source-selection", "--external-contract", "--data-dir", "--output"],
)
def test_cli_rejects_open_meteo_in_every_input_path_before_io(flag, monkeypatch):
    monkeypatch.setattr(
        features,
        "load_frozen_phase0a_contract",
        lambda *_args, **_kwargs: pytest.fail("CLI performed I/O before path guard"),
    )

    with pytest.raises(ValueError, match="Open-Meteo"):
        features.main(["--validate-only", flag, "forbidden/open meteo/input"])


def test_validate_only_manifest_builder_api_exists_for_bounded_memory():
    assert callable(features.build_v7_feature_manifest_only)


def test_external_source_read_cache_reuses_one_provider_frame_across_blocks(monkeypatch):
    cache_context = getattr(features, "_cached_external_source_reads", None)
    assert callable(cache_context)
    calls: list[str] = []
    provider = pd.DataFrame({"forecast_kst_dtm": ["2024-01-01"]})

    def fake_source_frame(_contract, block_id):
        calls.append(block_id)
        return provider

    monkeypatch.setattr(features.external_v6, "_source_frame", fake_source_frame)
    with cache_context():
        first = features.external_v6._source_frame({}, "gefs_mean")
        second = features.external_v6._source_frame({}, "gefs_spread")

    assert first is second
    assert len(calls) == 1

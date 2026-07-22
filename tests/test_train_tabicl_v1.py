from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features_tabicl_v1 import (
    FoldFiniteContract,
    TABICL_COMPACT_V1_COLUMNS,
    select_tabicl_feature_frame,
)
from train_tabicl_v1 import (
    TabICLModelManifest,
    TabICLRunConfig,
    artifact_request_payload,
)


def test_compact_catalog_is_frozen_unique_and_within_pretraining_neighborhood() -> None:
    assert len(TABICL_COMPACT_V1_COLUMNS) == 126
    assert len(set(TABICL_COMPACT_V1_COLUMNS)) == 126
    assert 64 <= len(TABICL_COMPACT_V1_COLUMNS) <= 128


def test_compact_selector_preserves_frozen_order_and_rejects_missing() -> None:
    reverse = list(reversed(TABICL_COMPACT_V1_COLUMNS))
    frame = pd.DataFrame({column: [float(index)] for index, column in enumerate(reverse)})

    selected = select_tabicl_feature_frame(frame, "tabicl_compact_v1")

    assert tuple(selected.columns) == TABICL_COMPACT_V1_COLUMNS
    with pytest.raises(ValueError, match="missing columns"):
        select_tabicl_feature_frame(frame.drop(columns=[reverse[0]]), "tabicl_compact_v1")


def test_fold_finite_contract_replaces_infinity_and_is_outer_train_local() -> None:
    train = pd.DataFrame(
        {
            "signal": [1.0, np.inf, 3.0, 4.0],
            "constant": [5.0, 5.0, np.nan, 5.0],
            "empty": [np.nan, -np.inf, np.nan, np.nan],
            "may_disappear": [2.0, 3.0, 4.0, 5.0],
        }
    )
    valid = pd.DataFrame(
        {
            "signal": [np.inf, 9.0],
            "constant": [5.0, 5.0],
            "empty": [7.0, 8.0],
            "may_disappear": [np.nan, np.nan],
        }
    )

    contract = FoldFiniteContract.fit(train)
    transformed = contract.transform(valid)

    assert contract.output_columns == ("signal", "may_disappear")
    assert contract.dropped_no_finite == ("empty",)
    assert contract.dropped_constant == ("constant",)
    assert np.isnan(transformed.loc[0, "signal"])
    assert transformed["may_disappear"].isna().all()
    assert not np.isinf(transformed.to_numpy()).any()
    assert transformed.dtypes.tolist() == [np.dtype("float32"), np.dtype("float32")]


def test_model_manifest_freezes_eligible_package_and_checkpoint() -> None:
    manifest = TabICLModelManifest.from_path(
        Path("configs/tabicl_v1_model_manifest.json")
    )

    assert manifest.package["version"] == "2.1.1"
    assert manifest.package["git_tag"] == "v2.1.1"
    assert manifest.package["license"] == "BSD-3-Clause"
    assert manifest.checkpoint["commit"] == "d700cf089377a49ad3cf4d74e3e151c84dfe28b8"
    assert manifest.checkpoint["file_size_bytes"] == 114324594
    assert manifest.runtime["allow_auto_download"] is False


def test_smoke_configs_freeze_compact_primary_and_full_shadow() -> None:
    expected = {
        "configs/tabicl_v1_compact_g1f1_functionality.json": (
            "primary_compact",
            "tabicl_compact_v1",
            "functionality_smoke",
            128,
        ),
        "configs/tabicl_v1_compact_g1f1_scale.json": (
            "primary_compact",
            "tabicl_compact_v1",
            "scale_smoke",
            None,
        ),
        "configs/tabicl_v1_full_g1f1_functionality.json": (
            "shadow_full",
            "spatial_full",
            "functionality_smoke",
            128,
        ),
        "configs/tabicl_v1_full_g1f1_scale.json": (
            "shadow_full",
            "spatial_full",
            "scale_smoke",
            None,
        ),
    }
    for path, values in expected.items():
        config = TabICLRunConfig.from_path(Path(path))
        assert (config.role, config.feature_family, config.stage, config.validation_limit) == values
        assert config.n_estimators == 1
        assert config.batch_size == 1
        assert config.kv_cache is False
        assert config.device == "cuda:0"
        assert config.offload_mode == "auto"
        assert config.output_types == ("mean", "median")
        assert config.blend_weight == pytest.approx(0.30)
        assert config.primary_correction_cap_fraction == pytest.approx(0.08)
        assert config.shadow_correction_cap_fraction == pytest.approx(0.06)
        assert config.tri_blend_promotable is False


def test_pilot_rejects_auto_offload(tmp_path) -> None:
    payload = json.loads(
        Path("configs/tabicl_v1_compact_g1f1_scale.json").read_text(
            encoding="utf-8"
        )
    )
    payload["run_id"] = "tabicl_pilot_bad_auto"
    payload["stage"] = "pilot"
    payload["model"]["n_estimators"] = 8
    payload["model"]["disk_offload_dir"] = "/tmp/tabicl/tabicl_pilot_bad_auto"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="explicit offload"):
        TabICLRunConfig.from_path(path)


def test_pilot_freezes_two_normalization_views(tmp_path) -> None:
    payload = json.loads(
        Path("configs/tabicl_v1_compact_g1f1_scale.json").read_text(
            encoding="utf-8"
        )
    )
    payload["run_id"] = "tabicl_pilot_explicit_gpu"
    payload["stage"] = "pilot"
    payload["model"]["n_estimators"] = 8
    payload["model"]["offload_mode"] = "gpu"
    payload["model"]["disk_offload_dir"] = "/tmp/tabicl/tabicl_pilot_explicit_gpu"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="none and power"):
        TabICLRunConfig.from_path(path)

    payload["model"]["norm_methods"] = ["none", "power"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert TabICLRunConfig.from_path(path).norm_methods == ("none", "power")


def test_compact_g1f1_pilot_freezes_measured_gpu_route() -> None:
    config = TabICLRunConfig.from_path(
        Path("configs/tabicl_v1_compact_g1f1_pilot.json")
    )

    assert config.stage == "pilot"
    assert config.role == "primary_compact"
    assert config.validation_limit is None
    assert config.n_estimators == 8
    assert config.norm_methods == ("none", "power")
    assert config.offload_mode == "gpu"
    assert config.disk_offload_dir == Path(
        "/tmp/tabicl/tabicl_v1_compact_g1f1_pilot"
    )


def test_g3f1_has_independent_two_stage_smoke_and_pilot() -> None:
    functionality = TabICLRunConfig.from_path(
        Path("configs/tabicl_v1_compact_g3f1_functionality.json")
    )
    scale = TabICLRunConfig.from_path(
        Path("configs/tabicl_v1_compact_g3f1_scale.json")
    )
    pilot = TabICLRunConfig.from_path(
        Path("configs/tabicl_v1_compact_g3f1_pilot.json")
    )

    assert {config.target for config in (functionality, scale, pilot)} == {
        "kpx_group_3"
    }
    assert {config.fold_id for config in (functionality, scale, pilot)} == {
        "G3-F1"
    }
    assert functionality.validation_limit == 128
    assert functionality.n_estimators == scale.n_estimators == 1
    assert scale.validation_limit is None
    assert pilot.validation_limit is None
    assert pilot.n_estimators == 8
    assert pilot.offload_mode == "gpu"


def test_artifact_request_keeps_rows_out_of_default_pull() -> None:
    entries = {entry["path"]: entry for entry in artifact_request_payload()["artifacts"]}

    assert entries["outputs/summary.json"]["pull_default"] is True
    assert entries["outputs/memory_telemetry.json"]["pull_default"] is True
    assert entries["outputs/runtime_environment.json"]["pull_default"] is True
    assert entries["outputs/oof_predictions.csv"]["pull_default"] is False

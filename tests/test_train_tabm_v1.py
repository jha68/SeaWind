from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_tabm_v1 import (
    NumericPreprocessor,
    SmokeConfig,
    _assert_label_feature_alignment,
    artifact_request_payload,
    inner_temporal_masks,
    write_artifact_request,
)


def test_smoke_config_loads_frozen_contract(tmp_path) -> None:
    payload = {
        "schema_version": 1,
        "run_id": "tabm_smoke",
        "target": "kpx_group_1",
        "fold_id": "G12-F1",
        "feature_family": "spatial_full",
        "weight_policy": {"kind": "generation", "alpha": 2.25},
        "preprocessing": {
            "kind": "standard",
            "append_missing_indicators": True,
        },
        "model": {
            "arch_type": "tabm",
            "k": 16,
            "n_blocks": 2,
            "d_block": 256,
            "dropout": 0.1,
        },
        "training": {
            "seed": 42,
            "batch_size": 512,
            "eval_batch_size": 1024,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "max_epochs": 80,
            "min_epochs": 10,
            "patience": 12,
            "inner_valid_days": 60,
            "gradient_clip_norm": 1.0,
            "amp_bfloat16": True,
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    config = SmokeConfig.from_path(path)

    assert config.run_id == "tabm_smoke"
    assert config.alpha == pytest.approx(2.25)
    assert config.k == 16
    assert config.max_epochs == 80


def test_v11_confirmation_configs_freeze_g2_g3_learning_axes() -> None:
    expected = {
        "g2f1": ("kpx_group_2", "G12-F1"),
        "g2f2": ("kpx_group_2", "G12-F2"),
        "g2f3": ("kpx_group_2", "G12-F3"),
        "g3f1": ("kpx_group_3", "G3-F1"),
        "g3f2": ("kpx_group_3", "G3-F2"),
        "g3f3": ("kpx_group_3", "G3-F3"),
    }
    for suffix, (target, fold_id) in expected.items():
        config = SmokeConfig.from_path(Path(f"configs/tabm_v11_confirm_{suffix}.json"))
        assert (config.target, config.fold_id) == (target, fold_id)
        assert config.alpha == pytest.approx(2.25)
        assert config.seed == 42
        assert config.feature_family == "spatial_full"
        assert config.k == 16
        assert config.inner_valid_days == 60


def test_smoke_config_rejects_unknown_keys(tmp_path) -> None:
    payload = json.loads(open("configs/tabm_v1_smoke.json", encoding="utf-8").read())
    payload["unexpected"] = True
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="config keys"):
        SmokeConfig.from_path(path)


def test_numeric_preprocessor_is_fold_local_finite_and_schema_strict() -> None:
    train = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0],
            "b": [5.0, 5.0, 5.0, 5.0],
            "c": [np.nan, np.nan, np.nan, np.nan],
            "d": [1.0, np.inf, 3.0, 4.0],
        }
    )
    valid = pd.DataFrame(
        {
            "a": [100.0, np.nan],
            "b": [5.0, 5.0],
            "c": [7.0, np.nan],
            "d": [-np.inf, 2.0],
        }
    )

    preprocessor = NumericPreprocessor.fit(train, append_missing_indicators=True)
    transformed = preprocessor.transform(valid)

    assert transformed.dtype == np.float32
    assert transformed.shape == (2, 8)
    assert np.isfinite(transformed).all()
    assert preprocessor.missing_indicator_indices.tolist() == [0, 1, 2, 3]
    assert preprocessor.medians[0] == pytest.approx(2.0)
    assert transformed[:, 2].tolist() == pytest.approx([0.0, 0.0])
    assert transformed[:, 6].tolist() == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError, match="schema mismatch"):
        preprocessor.transform(valid[["b", "a", "c", "d"]])


def test_numeric_preprocessor_supports_fixed_indicator_allowlist() -> None:
    frame = pd.DataFrame(
        {
            "always_present": [1.0, 2.0, 3.0],
            "nullable": [1.0, float("nan"), 3.0],
            "unlisted_nullable": [float("nan"), 2.0, 3.0],
        }
    )

    preprocessor = NumericPreprocessor.fit(
        frame,
        append_missing_indicators=False,
        missing_indicator_features=("nullable",),
    )
    transformed = preprocessor.transform(frame)

    assert preprocessor.output_dim == 4
    assert preprocessor.missing_indicator_indices.tolist() == [1]
    assert transformed[:, -1].tolist() == [0.0, 1.0, 0.0]


def test_numeric_preprocessor_rejects_non_numeric_features() -> None:
    frame = pd.DataFrame({"numeric": [1.0], "unexpected": ["bad"]})

    with pytest.raises(ValueError, match="non-numeric feature columns"):
        NumericPreprocessor.fit(frame, append_missing_indicators=True)


def test_label_feature_alignment_is_strict() -> None:
    labels = pd.DataFrame(
        {"forecast_kst_dtm": pd.date_range("2023-01-01", periods=2, freq="h")},
        index=[10, 11],
    )
    features = pd.DataFrame({"x": [1.0, 2.0]}, index=[10, 11])

    _assert_label_feature_alignment(labels, features)

    with pytest.raises(ValueError, match="index mismatch"):
        _assert_label_feature_alignment(labels, features.reset_index(drop=True))
    duplicated = labels.copy()
    duplicated.loc[11, "forecast_kst_dtm"] = duplicated.loc[10, "forecast_kst_dtm"]
    with pytest.raises(ValueError, match="duplicates"):
        _assert_label_feature_alignment(duplicated, features)


def test_inner_temporal_masks_leave_outer_validation_untouched() -> None:
    timestamps = pd.Series(pd.date_range("2022-01-01", "2023-06-30", freq="D"))
    outer_train = timestamps.lt(pd.Timestamp("2023-01-01"))
    outer_valid = timestamps.ge(pd.Timestamp("2023-01-01"))

    inner_fit, inner_valid, boundary = inner_temporal_masks(
        timestamps,
        outer_train,
        outer_train_end=pd.Timestamp("2023-01-01"),
        inner_valid_days=60,
    )

    assert boundary == pd.Timestamp("2022-11-02")
    assert not (inner_fit & inner_valid).any()
    assert not (inner_fit & outer_valid).any()
    assert not (inner_valid & outer_valid).any()
    assert (inner_fit | inner_valid).equals(outer_train)


def test_artifact_request_keeps_models_and_rows_out_of_default_pull() -> None:
    payload = artifact_request_payload()
    entries = {entry["path"]: entry for entry in payload["artifacts"]}

    assert entries["outputs/summary.json"]["pull_default"] is True
    assert entries["outputs/fold_metrics.csv"]["pull_default"] is True
    assert entries["outputs/oof_predictions.csv"] == {
        "path": "outputs/oof_predictions.csv",
        "kind": "row_predictions",
        "pull_default": False,
    }
    assert entries["outputs/model.pt"]["pull_default"] is False


def test_artifact_request_requires_runner_output_contract(
    tmp_path, monkeypatch
) -> None:
    output_dir = tmp_path / "secured-output-handle"
    output_dir.mkdir()
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    assert write_artifact_request(output_dir) is False
    assert not (output_dir / "artifacts.request.json").exists()

    monkeypatch.setenv("OUTPUT_DIR", str(output_dir))
    assert write_artifact_request(output_dir) is True
    assert (output_dir / "artifacts.request.json").exists()

    other = tmp_path / "other" / "outputs"
    other.mkdir(parents=True)
    with pytest.raises(ValueError, match="must match"):
        write_artifact_request(other)

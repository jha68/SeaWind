from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from build_portfolio_tabm_feature_context import stage_access_evidence
from features_gbdt_v2 import TARGET_COLS, read_train_keys
from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_features import (
    build_authorized_training_labels,
    build_inference_context,
    build_label_free_feature_context,
    join_authorized_training_labels,
)

CONFIG = load_tabm_base_config(
    Path("configs/portfolio_t3_local_tabm_standalone_v1.json")
)


def test_train_key_reader_does_not_load_target_values(tmp_path: Path) -> None:
    path = tmp_path / "train_labels.csv"
    pd.DataFrame(
        {
            "kst_dtm": ["2022-01-01 01:00", "2022-01-01 02:00"],
            "kpx_group_1": [100.0, 200.0],
            "kpx_group_2": [300.0, 400.0],
            "kpx_group_3": [500.0, 600.0],
        }
    ).to_csv(path, index=False)

    keys = read_train_keys(path)

    assert list(keys.columns) == ["forecast_kst_dtm", *TARGET_COLS]
    assert keys[list(TARGET_COLS)].isna().all().all()
    assert keys["forecast_kst_dtm"].tolist() == pd.to_datetime(
        ["2022-01-01 01:00", "2022-01-01 02:00"]
    ).tolist()


def _fake_bundle(*, include_excluded: bool = False) -> SimpleNamespace:
    timestamp = pd.to_datetime(
        ["2022-01-01 01:00", "2023-01-01 01:00"]
    )
    test_timestamp = pd.to_datetime(["2025-01-01 01:00"])
    train = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]})
    test = pd.DataFrame({"a": [4.0], "b": [5.0]})
    if include_excluded:
        train["all_missing_in_f1"] = np.nan
        test["all_missing_in_f1"] = [1.0]
    return SimpleNamespace(
        base=SimpleNamespace(
            train_df=pd.DataFrame({"forecast_kst_dtm": timestamp}),
            test_df=pd.DataFrame({"forecast_kst_dtm": test_timestamp}),
        ),
        x_train={"kpx_group_1": train},
        x_test={"kpx_group_1": test},
        feature_columns={"kpx_group_1": ["a", "b"]},
        audit={"label_free": True},
    )


def test_feature_context_contains_keys_and_features_but_no_labels() -> None:
    config = replace(
        CONFIG,
        raw_value_features=2,
        expected_value_features=2,
        frozen_excluded_features=(),
        missing_indicator_features=("b",),
    )

    context = build_label_free_feature_context(
        Path("unused"),
        config,
        bundle_builder=lambda **_kwargs: _fake_bundle(),
    )

    assert list(context.feature_columns) == ["a", "b"]
    assert not {
        "actual",
        "actual_cf",
        "is_official",
        "residual",
        *TARGET_COLS,
    }.intersection(context.train.columns)
    assert str(context.train["forecast_kst_dtm"].dt.tz) == "Asia/Seoul"
    assert str(context.test["forecast_kst_dtm"].dt.tz) == "Asia/Seoul"
    assert context.feature_schema_hash


def test_feature_context_applies_f1_frozen_all_nonfinite_exclusion() -> None:
    config = replace(
        CONFIG,
        raw_value_features=3,
        expected_value_features=2,
        frozen_excluded_features=("all_missing_in_f1",),
        missing_indicator_features=("b",),
    )

    context = build_label_free_feature_context(
        Path("unused"),
        config,
        bundle_builder=lambda **_kwargs: _fake_bundle(
            include_excluded=True
        ),
    )

    assert context.feature_columns == ("a", "b")
    assert "all_missing_in_f1" not in context.train.columns
    assert context.source_audit["frozen_excluded_features"] == [
        "all_missing_in_f1"
    ]


def test_authorized_label_join_requires_strictly_prior_rows() -> None:
    config = replace(
        CONFIG,
        raw_value_features=2,
        expected_value_features=2,
        frozen_excluded_features=(),
        missing_indicator_features=("b",),
    )
    context = build_label_free_feature_context(
        Path("unused"),
        config,
        bundle_builder=lambda **_kwargs: _fake_bundle(),
    )
    labels = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2022-01-01 01:00"]
            ).tz_localize("Asia/Seoul"),
            "actual_cf": [0.25],
            "is_official": [True],
        }
    )

    joined = join_authorized_training_labels(
        context.train,
        labels,
        target="kpx_group_1",
        cutoff=pd.Timestamp("2023-01-01", tz="Asia/Seoul"),
    )

    assert len(joined) == 1
    assert joined["actual_cf"].item() == pytest.approx(0.25)
    assert joined["forecast_kst_dtm"].max() < pd.Timestamp(
        "2023-01-01", tz="Asia/Seoul"
    )


def test_authorized_label_join_rejects_current_validation_label() -> None:
    config = replace(
        CONFIG,
        raw_value_features=2,
        expected_value_features=2,
        frozen_excluded_features=(),
        missing_indicator_features=("b",),
    )
    context = build_label_free_feature_context(
        Path("unused"),
        config,
        bundle_builder=lambda **_kwargs: _fake_bundle(),
    )
    labels = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2023-01-01 01:00"]
            ).tz_localize("Asia/Seoul"),
            "actual_cf": [0.25],
            "is_official": [True],
        }
    )

    with pytest.raises(ValueError, match="strictly prior"):
        join_authorized_training_labels(
            context.train,
            labels,
            target="kpx_group_1",
            cutoff=pd.Timestamp("2023-01-01", tz="Asia/Seoul"),
        )


def test_authorized_label_issuer_excludes_current_validation(
    tmp_path: Path,
) -> None:
    train = tmp_path / "train"
    train.mkdir()
    pd.DataFrame(
        {
            "kst_dtm": [
                "2022-12-31 23:00",
                "2023-01-01 00:00",
                "2023-01-01 01:00",
            ],
            "kpx_group_1": [2160.0, 4320.0, 6480.0],
        }
    ).to_csv(train / "train_labels.csv", index=False)

    artifact = build_authorized_training_labels(
        tmp_path,
        target="kpx_group_1",
        stage_id="F1",
        cutoff=pd.Timestamp("2023-01-01", tz="Asia/Seoul"),
        capacity=21600.0,
    )

    assert len(artifact.frame) == 1
    assert artifact.frame["forecast_kst_dtm"].item() == pd.Timestamp(
        "2022-12-31 23:00", tz="Asia/Seoul"
    )
    assert artifact.frame["actual_cf"].item() == pytest.approx(0.1)
    assert artifact.frame["is_official"].item() is True
    assert artifact.manifest["maximum_label_timestamp"] < (
        "2023-01-01T00:00:00+09:00"
    )
    assert artifact.manifest["label_content_hash"]


def test_inference_context_contains_capacity_but_no_evaluation_label() -> None:
    feature_keys = pd.DataFrame(
        {
            "forecast_kst_dtm": pd.date_range(
                "2023-01-01 00:00",
                periods=4,
                freq="h",
                tz="Asia/Seoul",
            )
        }
    )

    artifact = build_inference_context(
        feature_keys,
        target="kpx_group_1",
        protocol_id="NESTED",
        fold_id="G12-F1",
        valid_start=pd.Timestamp("2023-01-01 01:00", tz="Asia/Seoul"),
        valid_end=pd.Timestamp("2023-01-01 04:00", tz="Asia/Seoul"),
        capacity=21600.0,
    )

    assert len(artifact.frame) == 3
    assert artifact.frame["capacity"].eq(21600.0).all()
    assert not {"actual", "is_official"}.intersection(
        artifact.frame.columns
    )
    assert artifact.manifest["capacity_content_hash"]


def test_f2_label_access_requires_released_f1_batch(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="F1"):
        stage_access_evidence(tmp_path, "F2")

    batch_root = tmp_path / "registries" / "evaluation_batches"
    batch_root.mkdir(parents=True)
    released = {
        "cycle_id": "cycle_005",
        "stage_id": "F1",
        "batch_status": "METRICS_RELEASED",
        "batch_release_hash": "released-f1-hash",
    }
    (batch_root / "cycle_005_f1_released.json").write_text(
        __import__("json").dumps(released),
        encoding="utf-8",
    )

    evidence = stage_access_evidence(tmp_path, "F2")

    assert evidence["source_stage_id"] == "F1"
    assert evidence["source_batch_release_hash"] == "released-f1-hash"

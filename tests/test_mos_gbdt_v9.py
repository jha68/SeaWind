from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mos_gbdt_v9 as mos
from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from features_gbdt_v7 import feature_schema_hash
from gbdt_v9 import load_v9_mos_contract
from mos_gbdt_v9 import (
    MOS_COLUMNS,
    augment_with_mos,
    availability_ablated_feature_columns,
    build_mos_training_rows,
    fit_prequential_mos,
    predict_outer_mos,
)
from train_gbdt_v9 import (
    evaluate_mos_availability_ablation,
    mos_branch_open,
    validate_mos_f3_match,
)
from validation_gbdt_v3 import FoldDefinition


ROOT = Path(__file__).resolve().parents[1]
MOS_CONTRACT = load_v9_mos_contract(
    ROOT / "configs" / "gbdt_v9_mos_contract.json"
)
FORECAST_TIME_COLUMN = "forecast_kst_dtm"


def _fold() -> FoldDefinition:
    return FoldDefinition(
        fold_id="G12-F3",
        target="kpx_group_1",
        train_start=pd.Timestamp("2023-01-01 00:00:00"),
        train_end=pd.Timestamp("2023-01-01 12:00:00"),
        valid_start=pd.Timestamp("2023-01-01 12:00:00"),
        valid_end=pd.Timestamp("2023-01-01 16:00:00"),
    )


def _features(periods: int = 16, *, start: str = "2023-01-01") -> pd.DataFrame:
    values = np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            FORECAST_TIME_COLUMN: pd.date_range(start, periods=periods, freq="h"),
            "gfs_ws100_mean": 4.0 + values,
            "ldaps_ws100_mean": 5.0 + values,
            "kma_compact_ws10_mean": 3.0 + values,
            "gfs_external_available_flag": np.ones(periods, dtype=float),
        }
    )


def _labels(periods: int = 16, *, start: str = "2023-01-01") -> pd.DataFrame:
    values = np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            FORECAST_TIME_COLUMN: pd.date_range(start, periods=periods, freq="h"),
            "kpx_group_1": 7.0 + values,
            "kpx_group_2": 8.0 + values,
            "kpx_group_3": 9.0 + values,
        }
    )


class _FakeMOSModel:
    created = 0

    def __init__(self, params: dict[str, object]) -> None:
        type(self).created += 1
        self.ordinal = type(self).created
        self.params = dict(params)
        self.fit_index: pd.Index | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "_FakeMOSModel":
        assert not any(
            token in column.lower()
            for column in x.columns
            for token in ("actual", "scada", "residual", "bias")
        )
        assert len(x) == len(y) > 0
        self.fit_index = x.index.copy()
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), float(self.ordinal * 100), dtype=float)

    def get_params(self, deep: bool = True) -> dict[str, object]:
        del deep
        return dict(self.params)


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeMOSModel.created = 0
    monkeypatch.setattr(
        mos,
        "make_mos_model",
        lambda params: _FakeMOSModel(dict(params)),
    )


def _fit_artifact(target: str):
    outer_fold = replace(
        _fold(),
        target=target,
        fold_id="G3-F3" if target == "kpx_group_3" else "G12-F3",
    )
    rows = build_mos_training_rows(
        _features(), _labels(), outer_fold, MOS_CONTRACT
    )
    return fit_prequential_mos(rows, target, MOS_CONTRACT)


def test_mos_columns_are_the_exact_frozen_six_column_contract() -> None:
    assert MOS_COLUMNS == (
        "mos_kpx_group_1_wind_speed_pred",
        "mos_kpx_group_1_wind_speed_missing",
        "mos_kpx_group_2_wind_speed_pred",
        "mos_kpx_group_2_wind_speed_missing",
        "mos_kpx_group_3_wind_speed_pred",
        "mos_kpx_group_3_wind_speed_missing",
    )
    assert MOS_COLUMNS == MOS_CONTRACT.columns


def test_build_mos_rows_uses_only_outer_training_history_and_safe_sources() -> None:
    rows = build_mos_training_rows(_features(), _labels(), _fold(), MOS_CONTRACT)

    timestamps = pd.to_datetime(rows[FORECAST_TIME_COLUMN])
    assert timestamps.ge(_fold().train_start).all()
    assert timestamps.lt(_fold().train_end).all()
    assert timestamps.lt(_fold().valid_start).all()
    assert rows.attrs["outer_fold"]["fold_id"] == "G12-F3"
    assert rows.attrs["mos_feature_columns"] == (
        "gfs_ws100_mean",
        "ldaps_ws100_mean",
        "kma_compact_ws10_mean",
        "gfs_external_available_flag",
    )
    assert rows.attrs["target_label_columns"] == (MOS_CONTRACT.target_label,)
    assert MOS_CONTRACT.target_label in rows
    assert not set(TARGET_COLS).intersection(rows.columns)


def test_build_mos_rows_normalizes_integer_source_features_to_float() -> None:
    features = _features()
    for column in features.columns.drop(FORECAST_TIME_COLUMN):
        features[column] = features[column].astype(int)

    rows = build_mos_training_rows(features, _labels(), _fold(), MOS_CONTRACT)

    assert rows.loc[:, rows.attrs["mos_feature_columns"]].dtypes.eq("float64").all()


@pytest.mark.parametrize(
    "forbidden",
    [
        "actual_generation",
        "target_time_scada_wind",
        "station_mos_compact_bias",
        "gfs_station_residual_persistence",
    ],
)
def test_build_mos_rows_rejects_actual_scada_or_blocked_v6_lineage(
    forbidden: str,
) -> None:
    features = _features()
    features[forbidden] = 1.0
    with pytest.raises(ValueError, match="forbidden|lineage|MOS"):
        build_mos_training_rows(features, _labels(), _fold(), MOS_CONTRACT)


def test_prequential_fit_persists_chronology_fingerprints_and_prediction_keys(
    fake_models: None,
) -> None:
    artifact = _fit_artifact("kpx_group_1")

    assert artifact.target == "kpx_group_1"
    assert artifact.fit_count == 4
    assert _FakeMOSModel.created == 4
    assert len(artifact.inner_splits) == 3
    assert all(split.train_end <= split.valid_start for split in artifact.inner_splits)
    assert all(split.train_key_fingerprint for split in artifact.inner_splits)
    assert all(split.valid_key_fingerprint for split in artifact.inner_splits)
    assert len(artifact.feature_hash) == 64
    assert dict(artifact.model_params) == dict(MOS_CONTRACT.model_parameters)
    assert artifact.contract_sha256 == MOS_CONTRACT.config_sha256
    assert artifact.prediction_keys[FORECAST_TIME_COLUMN].equals(
        artifact.train_predictions[FORECAST_TIME_COLUMN]
    )
    assert artifact.prediction_key_fingerprint

    pred_col, missing_col = MOS_COLUMNS[:2]
    first_safe = artifact.train_predictions[pred_col].first_valid_index()
    assert first_safe is not None and first_safe > 0
    assert artifact.train_predictions.loc[: first_safe - 1, pred_col].isna().all()
    assert artifact.train_predictions.loc[: first_safe - 1, missing_col].eq(1.0).all()
    assert set(artifact.train_predictions.loc[first_safe:, pred_col]) == {
        100.0,
        200.0,
        300.0,
    }


def test_prequential_prediction_does_not_require_the_rows_own_scada_label(
    fake_models: None,
) -> None:
    labels = _labels()
    labels.loc[4, "kpx_group_1"] = np.nan
    rows = build_mos_training_rows(_features(), labels, _fold(), MOS_CONTRACT)

    artifact = fit_prequential_mos(rows, "kpx_group_1", MOS_CONTRACT)

    pred_col, missing_col = MOS_COLUMNS[:2]
    assert artifact.train_predictions.loc[4, pred_col] == 100.0
    assert artifact.train_predictions.loc[4, missing_col] == 0.0


def test_outer_predictions_use_history_refit_and_missing_rows_stay_nan(
    fake_models: None,
) -> None:
    artifact = _fit_artifact("kpx_group_1")
    outer = _features(3, start="2023-01-01 12:00:00")
    outer.loc[1, list(artifact.feature_columns)] = np.nan

    predicted = predict_outer_mos(artifact, outer)

    pred_col, missing_col = MOS_COLUMNS[:2]
    assert list(predicted.columns) == [FORECAST_TIME_COLUMN, pred_col, missing_col]
    assert predicted.loc[0, pred_col] == 400.0
    assert pd.isna(predicted.loc[1, pred_col])
    assert predicted.loc[1, missing_col] == 1.0
    assert predicted.loc[2, missing_col] == 0.0
    assert predicted.attrs["prediction_mode"] == "full_historical_refit"
    assert predicted.attrs["prediction_key_fingerprint"]

    too_early = outer.copy()
    too_early.loc[0, FORECAST_TIME_COLUMN] = pd.Timestamp("2023-01-01 11:00:00")
    with pytest.raises(ValueError, match="chronology|history|validation"):
        predict_outer_mos(artifact, too_early)


def _bundle_for_augmentation() -> FeatureBundle:
    train_base = _features()
    test_base = _features(3, start="2024-01-01")
    base = BaseFeatureFrames(
        train_df=train_base.loc[:, [FORECAST_TIME_COLUMN]].copy(),
        test_df=test_base.loc[:, [FORECAST_TIME_COLUMN]].copy(),
        train_spatial={},
        test_spatial={},
        spatial_metadata=pd.DataFrame(),
    )
    train_x = train_base.drop(columns=FORECAST_TIME_COLUMN)
    test_x = test_base.drop(columns=FORECAST_TIME_COLUMN)
    lineage = {
        column: [
            "kma_compact"
            if column.startswith("kma_")
            else "ldaps"
            if column.startswith("ldaps_")
            else "gfs"
        ]
        for column in train_x.columns
    }
    return FeatureBundle(
        base=base,
        x_train={target: train_x.copy(deep=True) for target in TARGET_COLS},
        x_test={target: test_x.copy(deep=True) for target in TARGET_COLS},
        feature_columns={target: list(train_x.columns) for target in TARGET_COLS},
        audit={
            "v9": {
                "candidate_id": "C4",
                "run_id": "v9_lgb_full_source",
                "target_blocks": {target: ["kma_compact"] for target in TARGET_COLS},
                "block_counts": {
                    target: {"native": 3, "kma_compact": 1}
                    for target in TARGET_COLS
                },
                "block_membership": {
                    target: {column: "native" for column in train_x.columns}
                    for target in TARGET_COLS
                },
                "lineage": {
                    target: dict(lineage) for target in TARGET_COLS
                },
                "schema_hashes": {
                    target: feature_schema_hash(train_x, lineage)
                    for target in TARGET_COLS
                },
            }
        },
    )


def test_augment_adds_only_six_mos_columns_without_mutating_parent(
    fake_models: None,
) -> None:
    parent = _bundle_for_augmentation()
    before = {
        target: parent.x_train[target].copy(deep=True) for target in TARGET_COLS
    }
    artifacts = {target: _fit_artifact(target) for target in TARGET_COLS}

    augmented = augment_with_mos(parent, artifacts, MOS_CONTRACT)

    assert _FakeMOSModel.created == 12
    for target in TARGET_COLS:
        assert parent.x_train[target].equals(before[target])
        assert augmented.feature_columns[target][-6:] == list(MOS_COLUMNS)
        assert list(augmented.x_train[target].columns[-6:]) == list(MOS_COLUMNS)
        assert list(augmented.x_test[target].columns[-6:]) == list(MOS_COLUMNS)
        assert augmented.x_train[target].index.equals(parent.x_train[target].index)
        assert augmented.x_test[target].index.equals(parent.x_test[target].index)

    group_1_pred, group_1_missing = MOS_COLUMNS[:2]
    assert pd.isna(augmented.x_train["kpx_group_1"].loc[0, group_1_pred])
    assert augmented.x_train["kpx_group_1"].loc[0, group_1_missing] == 1.0
    assert augmented.x_train["kpx_group_1"].loc[3, group_1_pred] == 100.0
    assert augmented.x_train["kpx_group_1"].loc[12, group_1_pred] == 400.0
    assert augmented.x_test["kpx_group_1"][group_1_pred].eq(400.0).all()
    assert augmented.audit["v9_mos"]["auxiliary_fit_count"] == 12
    assert augmented.audit["v9_mos"]["parent_candidate_id"] == "C4"
    assert augmented.audit["v9"]["candidate_id"] == "C6"
    assert augmented.audit["v9"]["run_id"] == "v9_lgb_full_mos"
    for target in TARGET_COLS:
        assert augmented.audit["v9"]["schema_hashes"][target] == feature_schema_hash(
            augmented.x_train[target], augmented.audit["v9"]["lineage"][target]
        )


def test_augment_rejects_wrong_target_fold_role_or_duplicate_bundle_keys(
    fake_models: None,
) -> None:
    parent = _bundle_for_augmentation()
    artifacts = {target: _fit_artifact(target) for target in TARGET_COLS}
    wrong_group = replace(
        artifacts["kpx_group_3"],
        outer_fold=replace(artifacts["kpx_group_3"].outer_fold, fold_id="G12-F3"),
    )
    with pytest.raises(ValueError, match="fold|target"):
        augment_with_mos(
            parent,
            {**artifacts, "kpx_group_3": wrong_group},
            MOS_CONTRACT,
        )

    duplicated = _bundle_for_augmentation()
    duplicated.base.train_df.loc[1, FORECAST_TIME_COLUMN] = (
        duplicated.base.train_df.loc[0, FORECAST_TIME_COLUMN]
    )
    with pytest.raises(ValueError, match="duplicate"):
        augment_with_mos(duplicated, artifacts, MOS_CONTRACT)


def _branch_evidence() -> tuple[dict[str, object], dict[str, object]]:
    parent = {
        "selected_candidate_id": "C4",
        "selection_partition": "POOLED_F1_F2",
        "official_total_delta": 0.0005,
        "ficr_delta": 0.0,
        "target_deltas": {target: -0.0005 for target in TARGET_COLS},
    }
    audit = {
        "source_availability": "PASS",
        "chronology_audit": "PASS",
    }
    return parent, audit


def test_mos_branch_opens_at_every_frozen_boundary() -> None:
    parent, audit = _branch_evidence()
    assert mos_branch_open(parent, audit, MOS_CONTRACT) is True

    parent["official_total_delta"] = np.float64(0.0005)
    parent["ficr_delta"] = np.float64(0.0)
    parent["target_deltas"] = {
        target: np.float64(-0.0005) for target in TARGET_COLS
    }
    assert mos_branch_open(parent, audit, MOS_CONTRACT) is True


@pytest.mark.parametrize(
    ("where", "key", "value"),
    [
        ("parent", "selected_candidate_id", "C3"),
        ("parent", "selection_partition", "F2"),
        ("parent", "official_total_delta", 0.000499),
        ("parent", "ficr_delta", -1e-12),
        ("audit", "source_availability", "FAIL"),
        ("audit", "chronology_audit", "FAIL"),
    ],
)
def test_mos_branch_fails_closed_when_any_opening_gate_fails(
    where: str, key: str, value: object
) -> None:
    parent, audit = _branch_evidence()
    (parent if where == "parent" else audit)[key] = value
    assert mos_branch_open(parent, audit, MOS_CONTRACT) is False


def test_mos_branch_requires_every_target_guard() -> None:
    parent, audit = _branch_evidence()
    parent["target_deltas"] = {
        **parent["target_deltas"],  # type: ignore[arg-type]
        "kpx_group_3": -0.000501,
    }
    assert mos_branch_open(parent, audit, MOS_CONTRACT) is False


def _f3_rows(candidate_id: str, prediction: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, target in enumerate(TARGET_COLS):
        fold_prefix = "G3" if target == "kpx_group_3" else "G12"
        rows.append(
            {
                "candidate_id": candidate_id,
                "target": target,
                "fold_id": f"{fold_prefix}-F3",
                FORECAST_TIME_COLUMN: pd.Timestamp("2024-08-01")
                + pd.Timedelta(hours=index),
                "actual": 10_000.0,
                "prediction": prediction,
            }
        )
    return pd.DataFrame(rows)


def test_c6_f3_comparison_accepts_only_exact_matched_parent_partition() -> None:
    parent = _f3_rows("C4", 8_500.0)
    c6 = _f3_rows("C6", 9_500.0)
    assert validate_mos_f3_match(c6, parent, "C4") is True

    wrong_parent = parent.assign(candidate_id="C5")
    with pytest.raises(ValueError, match="matched parent"):
        validate_mos_f3_match(c6, wrong_parent, "C4")
    wrong_key = parent.copy()
    wrong_key.loc[0, FORECAST_TIME_COLUMN] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="key"):
        validate_mos_f3_match(c6, wrong_key, "C4")

    outside_capacity = c6.copy()
    outside_capacity.loc[
        outside_capacity["target"].eq("kpx_group_3"), "prediction"
    ] = 21_001.0
    with pytest.raises(ValueError, match="capacity|clip"):
        validate_mos_f3_match(outside_capacity, parent, "C4")


def test_availability_ablation_removes_only_allowed_quality_columns() -> None:
    columns = (
        "gfs_ws100_mean",
        "external_available_flag",
        "forecast_lead_category",
        "usable_source_grid_count",
        "fallback_cycle_flag",
        "missing_source_count",
    )
    assert availability_ablated_feature_columns(columns) == ("gfs_ws100_mean",)


def test_availability_ablation_marks_score_or_gate_collapse_ineligible() -> None:
    parent = _f3_rows("C4", 8_500.0)
    primary = _f3_rows("C6", 9_500.0)

    stable = evaluate_mos_availability_ablation(parent, primary, primary.copy())
    assert stable["status"] == "PASS_STABLE"
    assert stable["promotion_eligible"] is True

    collapsed_rows = _f3_rows("C6", 0.0)
    collapsed = evaluate_mos_availability_ablation(
        parent, primary, collapsed_rows
    )
    assert collapsed["status"] == "PERIOD_IDENTITY_DEPENDENT"
    assert collapsed["promotion_eligible"] is False
    assert collapsed["gates"]["volume"] is False

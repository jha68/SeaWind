from __future__ import annotations

import json
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mos_gbdt_v9 as mos
import train_gbdt_v9 as trainer
from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from features_gbdt_v7 import feature_schema_hash
from features_gbdt_v9 import materialize_v9_candidate_target_schema
from gbdt_v9 import canonical_sha256, load_v9_mos_contract
from mos_gbdt_v9 import (
    MOS_COLUMNS,
    augment_with_mos,
    availability_ablated_feature_columns,
    build_mos_training_rows,
    fit_prequential_mos,
    load_mos_artifact,
    predict_outer_mos,
    write_mos_artifact,
)
from train_gbdt_v9 import (
    C6Authorization,
    classify_mos_availability_ablation_evidence,
    evaluate_mos_availability_ablation,
    mos_branch_open,
    validate_mos_f3_match,
)
from validation_gbdt_v3 import FoldDefinition, rolling_fold_definitions


ROOT = Path(__file__).resolve().parents[1]
MOS_CONTRACT = load_v9_mos_contract(
    ROOT / "configs" / "gbdt_v9_mos_contract.json"
)
FORECAST_TIME_COLUMN = "forecast_kst_dtm"


def _fold(target: str = "kpx_group_1") -> FoldDefinition:
    return next(
        fold
        for fold in rolling_fold_definitions()
        if fold.target == target and fold.fold_id.endswith("-F3")
    )


def _features(
    periods: int = 12,
    *,
    start: str = "2023-01-01",
    target: str = "kpx_group_1",
) -> pd.DataFrame:
    values = np.arange(periods, dtype=float)
    frame = pd.DataFrame(
        {
            FORECAST_TIME_COLUMN: pd.date_range(start, periods=periods, freq="h"),
            "gfs_air_density_proxy_mean": 4.0 + values,
            "ldaps_air_density_proxy_mean": 5.0 + values,
            "kma_cheoram_component_wind_speed": 3.0 + values,
            "kma_cheoram_selected_variable_count": np.ones(
                periods, dtype=float
            ),
        }
    )
    source_manifest = json.loads(
        (ROOT / "configs/gbdt_v9_feature_manifest.json").read_text()
    )
    final_schema = json.loads(
        (ROOT / "configs/gbdt_v9_final_feature_schema.json").read_text()
    )
    source_audit = json.loads(
        (ROOT / "reports/analysis_runs/gbdt_v9_integrity_audit.json").read_text()
    )
    source_contract = json.loads(
        (ROOT / "configs/gbdt_v6_external_data_contract.json").read_text()
    )
    v9_contract = json.loads((ROOT / "configs/gbdt_v9_contract.json").read_text())
    parent_schema = next(
        item for item in final_schema["candidates"] if item["candidate_id"] == "C4"
    )["targets"][target]
    value_sha256 = hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    ).hexdigest()
    frame.attrs["mos_source_binding"] = {
        "parent_candidate_id": "C4",
        "target": target,
        "source_manifest_sha256": source_manifest["config_sha256"],
        "final_schema_sha256": final_schema["config_sha256"],
        "source_audit_sha256": source_audit["config_sha256"],
        "source_contract_sha256": canonical_sha256(source_contract),
        "v9_contract_sha256": v9_contract["config_sha256"],
        "operational_cutoff": source_contract["operational_cutoff"],
        "cutoff": v9_contract["cutoff"],
        "parent_schema_sha256": parent_schema["schema_hash"],
        "feature_values_sha256": value_sha256,
        "feature_lineage": {
            "gfs_air_density_proxy_mean": ["gfs"],
            "ldaps_air_density_proxy_mean": ["ldaps"],
            "kma_cheoram_component_wind_speed": ["kma_safe"],
            "kma_cheoram_selected_variable_count": ["kma_safe"],
        },
        "quality_flags": ["kma_cheoram_selected_variable_count"],
    }
    return frame


def _labels(periods: int = 12, *, start: str = "2023-01-01") -> pd.DataFrame:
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
    outer_fold = _fold(target)
    rows = build_mos_training_rows(
        _features(target=target), _labels(), outer_fold, MOS_CONTRACT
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
        "gfs_air_density_proxy_mean",
        "ldaps_air_density_proxy_mean",
        "kma_cheoram_component_wind_speed",
        "kma_cheoram_selected_variable_count",
    )
    assert rows.attrs["target_label_columns"] == (MOS_CONTRACT.target_label,)
    assert MOS_CONTRACT.target_label in rows
    assert not set(TARGET_COLS).intersection(rows.columns)


def test_build_mos_rows_normalizes_integer_source_features_to_float() -> None:
    features = _features()
    for column in features.columns.drop(FORECAST_TIME_COLUMN):
        features[column] = features[column].astype(int)
    features.attrs["mos_source_binding"]["feature_values_sha256"] = hashlib.sha256(
        pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()
    ).hexdigest()

    rows = build_mos_training_rows(features, _labels(), _fold(), MOS_CONTRACT)

    assert rows.loc[:, rows.attrs["mos_feature_columns"]].dtypes.eq("float64").all()


def test_mos_rows_reject_shifted_fold_even_when_fold_id_is_frozen() -> None:
    shifted = replace(
        _fold(),
        train_start=_fold().train_start + pd.Timedelta(hours=1),
    )
    with pytest.raises(ValueError, match="frozen fold|definition"):
        build_mos_training_rows(_features(), _labels(), shifted, MOS_CONTRACT)


def test_mos_rows_reject_unbound_or_provider_metadata_source_columns() -> None:
    unbound = _features()
    unbound.attrs.clear()
    with pytest.raises(ValueError, match="manifest|lineage|binding"):
        build_mos_training_rows(unbound, _labels(), _fold(), MOS_CONTRACT)

    provider_metadata = _features()
    provider_metadata["gfs_provider_path"] = 1.0
    provider_metadata.attrs["mos_source_binding"]["feature_lineage"][
        "gfs_provider_path"
    ] = ["gfs"]
    with pytest.raises(ValueError, match="manifest|metadata|lineage"):
        build_mos_training_rows(
            provider_metadata, _labels(), _fold(), MOS_CONTRACT
        )

    forged_cutoff = _features()
    forged_cutoff.attrs["mos_source_binding"]["operational_cutoff"] = "D+0 23:59 KST"
    with pytest.raises(ValueError, match="manifest|audit|cutoff|binding"):
        build_mos_training_rows(
            forged_cutoff, _labels(), _fold(), MOS_CONTRACT
        )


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
    outer = _features(3, start="2024-01-01 00:00:00")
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
    train_base = pd.concat(
        [
            _features(),
            _features(4, start="2024-07-01 00:00:00"),
        ],
        ignore_index=True,
    )
    test_base = _features(3, start="2025-01-01")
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


def test_mutating_returned_prediction_frame_cannot_change_artifact(
    fake_models: None,
) -> None:
    parent = _bundle_for_augmentation()
    artifacts = {target: _fit_artifact(target) for target in TARGET_COLS}
    exposed = artifacts["kpx_group_1"].train_predictions
    exposed.loc[3, MOS_COLUMNS[0]] = 9_999.0

    augmented = augment_with_mos(parent, artifacts, MOS_CONTRACT)

    assert augmented.x_train["kpx_group_1"].loc[3, MOS_COLUMNS[0]] == 100.0


def test_each_consumer_uses_its_own_frozen_fold_for_all_mos_columns(
    fake_models: None,
) -> None:
    parent = _bundle_for_augmentation()
    artifacts = {target: _fit_artifact(target) for target in TARGET_COLS}

    augmented = augment_with_mos(parent, artifacts, MOS_CONTRACT)

    group_3_pred, group_3_missing = MOS_COLUMNS[4:6]
    # 2024-07-01 is G12 validation, but the G3 auxiliary model was allowed to
    # train through that instant. It therefore cannot populate a G12 consumer.
    assert pd.isna(augmented.x_train["kpx_group_1"].loc[12, group_3_pred])
    assert augmented.x_train["kpx_group_1"].loc[12, group_3_missing] == 1.0
    # The same timestamp is the G3 validation boundary, where that artifact is
    # valid for its own consuming target.
    assert augmented.x_train["kpx_group_3"].loc[12, group_3_pred] == 1200.0


def test_fit_rejects_source_feature_mutation_after_rows_are_bound(
    fake_models: None,
) -> None:
    rows = build_mos_training_rows(_features(), _labels(), _fold(), MOS_CONTRACT)
    rows.loc[0, rows.attrs["mos_feature_columns"][0]] += 99.0

    with pytest.raises(ValueError, match="value|fingerprint|binding"):
        fit_prequential_mos(rows, "kpx_group_1", MOS_CONTRACT)


def test_persistent_fit_ledger_counts_repeated_or_discarded_fits(
    tmp_path: Path, fake_models: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    authorization = C6Authorization(
        "selection.json", str(tmp_path), "artifacts", "surface.json",
        "C4", "{}", "b" * 64,
    )
    monkeypatch.setattr(
        trainer, "verify_c6_authorization", lambda supplied: authorization
    )
    for target in TARGET_COLS:
        rows = build_mos_training_rows(
            _features(target=target), _labels(), _fold(target), MOS_CONTRACT
        )
        fit_prequential_mos(
            rows, target, MOS_CONTRACT, c6_authorization=authorization
        )
    replay = build_mos_training_rows(
        _features(), _labels(), _fold(), MOS_CONTRACT
    )
    with pytest.raises(PermissionError, match="replay|12|budget"):
        fit_prequential_mos(
            replay, "kpx_group_1", MOS_CONTRACT,
            c6_authorization=authorization,
        )

    ledger_path = (
        tmp_path / "reports/artifacts/gbdt_v9_c6_mos_state"
        / authorization.authorization_sha256 / "fit_ledger.json"
    )
    ledger = json.loads(ledger_path.read_text())
    assert ledger["reserved_fits"] == 12
    assert ledger["attempts"] == 4


def test_signed_fit_ledger_ignores_caller_paths_and_rejects_target_replay(
    tmp_path: Path, fake_models: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    authorization = C6Authorization(
        "selection.json",
        str(tmp_path),
        "artifacts",
        "surface.json",
        "C4",
        "{}",
        "a" * 64,
    )
    monkeypatch.setattr(
        trainer, "verify_c6_authorization", lambda supplied: authorization
    )
    rows = build_mos_training_rows(_features(), _labels(), _fold(), MOS_CONTRACT)
    rows.attrs["mos_fit_ledger_path"] = str(tmp_path / "caller-one.json")

    artifact = fit_prequential_mos(
        rows,
        "kpx_group_1",
        MOS_CONTRACT,
        c6_authorization=authorization,
    )

    expected = (
        tmp_path
        / "reports/artifacts/gbdt_v9_c6_mos_state"
        / authorization.authorization_sha256
        / "fit_ledger.json"
    ).resolve()
    assert Path(str(artifact.ledger_path)) == expected
    assert not (tmp_path / "caller-one.json").exists()

    replay = build_mos_training_rows(_features(), _labels(), _fold(), MOS_CONTRACT)
    replay.attrs["mos_fit_ledger_path"] = str(tmp_path / "caller-two.json")
    with pytest.raises(PermissionError, match="replay|reserved|budget"):
        fit_prequential_mos(
            replay,
            "kpx_group_1",
            MOS_CONTRACT,
            c6_authorization=authorization,
        )
    assert not (tmp_path / "caller-two.json").exists()


def test_persisted_mos_artifact_roundtrip_rejects_model_tampering(
    tmp_path: Path,
) -> None:
    artifact = _fit_artifact("kpx_group_1")
    directory = tmp_path / "mos"
    write_mos_artifact(artifact, directory)

    loaded = load_mos_artifact(directory)

    assert loaded.artifact_sha256 == artifact.artifact_sha256
    assert loaded.train_predictions.equals(artifact.train_predictions)
    with (directory / "model.txt").open("a", encoding="utf-8") as handle:
        handle.write("\n# tampered\n")
    with pytest.raises(ValueError, match="model.*hash|integrity"):
        load_mos_artifact(directory)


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
        for offset in range(2):
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "target": target,
                    "fold_id": f"{fold_prefix}-F3",
                    FORECAST_TIME_COLUMN: pd.Timestamp("2024-08-01")
                    + pd.Timedelta(hours=2 * index + offset),
                    "actual": 10_000.0,
                    "prediction": prediction,
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["canonical_parent_keys"] = frame.loc[
        :, ["target", "fold_id", FORECAST_TIME_COLUMN]
    ].copy()
    frame.attrs["signed_artifact_signatures"] = ["a" * 64] * 3
    return frame


def test_c6_f3_comparison_accepts_only_exact_matched_parent_partition() -> None:
    parent = _f3_rows("C4", 8_500.0)
    c6 = _f3_rows("C6", 9_500.0)
    assert trainer._validate_mos_f3_rows_match(c6, parent, "C4") is True

    wrong_parent = parent.assign(candidate_id="C5")
    with pytest.raises(ValueError, match="matched parent"):
        trainer._validate_mos_f3_rows_match(c6, wrong_parent, "C4")
    wrong_key = parent.copy()
    wrong_key.loc[0, FORECAST_TIME_COLUMN] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="key"):
        trainer._validate_mos_f3_rows_match(c6, wrong_key, "C4")

    outside_capacity = c6.copy()
    outside_capacity.loc[
        outside_capacity["target"].eq("kpx_group_3"), "prediction"
    ] = 21_001.0
    with pytest.raises(ValueError, match="capacity|clip"):
        trainer._validate_mos_f3_rows_match(outside_capacity, parent, "C4")

    c6_subset = c6.groupby("target", sort=False).head(1).copy()
    parent_subset = parent.groupby("target", sort=False).head(1).copy()
    parent_subset.attrs = parent.attrs
    with pytest.raises(ValueError, match="complete|canonical|signed"):
        trainer._validate_mos_f3_rows_match(c6_subset, parent_subset, "C4")

    with pytest.raises(PermissionError, match="canonical|signed|authorization"):
        validate_mos_f3_match(c6, parent, "C4")  # type: ignore[arg-type]


def test_internal_c6_artifact_normalizer_accepts_one_explicit_target_only() -> None:
    all_targets = _f3_rows("C6", 9_500.0)
    single_target = all_targets.loc[
        all_targets["target"].eq("kpx_group_1")
    ].copy()

    with pytest.raises(ValueError, match="exact F3 partition"):
        trainer._normalize_mos_f3_rows(single_target, "actual C6")

    normalized = trainer._normalize_mos_f3_rows(
        single_target,
        "actual C6",
        expected_targets=("kpx_group_1",),
    )

    assert set(normalized["target"]) == {"kpx_group_1"}
    assert set(normalized["fold_id"]) == {"G12-F3"}


def test_current_fold_target_evidence_uses_training_validation_mask() -> None:
    target = "kpx_group_1"
    fold = _fold(target)
    labels = pd.DataFrame(
        {
            FORECAST_TIME_COLUMN: [
                fold.valid_start,
                fold.valid_start + pd.Timedelta(hours=1),
                fold.valid_start + pd.Timedelta(hours=2),
            ],
            target: [10.0, np.nan, 30.0],
        }
    )

    _, current_fold = trainer._current_fold_target_evidence(
        labels, fold, target, "C0"
    )

    assert current_fold[FORECAST_TIME_COLUMN].tolist() == [
        fold.valid_start,
        fold.valid_start + pd.Timedelta(hours=2),
    ]
    assert current_fold[target].tolist() == [10.0, 30.0]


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

    stable = classify_mos_availability_ablation_evidence(
        parent, primary, primary.copy()
    )
    assert stable["status"] == "PASS_STABLE"
    assert stable["promotion_eligible"] is True

    collapsed_rows = _f3_rows("C6", 0.0)
    collapsed = classify_mos_availability_ablation_evidence(
        parent, primary, collapsed_rows
    )
    assert collapsed["status"] == "PERIOD_IDENTITY_DEPENDENT"
    assert collapsed["promotion_eligible"] is False
    assert collapsed["gates"]["volume"] is False


def test_availability_ablation_api_rejects_caller_supplied_predictions() -> None:
    parent = _f3_rows("C4", 8_500.0)
    supplied = _f3_rows("C6", 9_500.0)
    with pytest.raises(TypeError, match="FeatureBundle|keyword|argument"):
        evaluate_mos_availability_ablation(parent, supplied, supplied)  # type: ignore[call-arg]


def test_mos_cli_dispatches_the_signed_c6_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    called: dict[str, object] = {}

    def fake_pipeline(**kwargs: object) -> dict[str, object]:
        called.update(kwargs)
        return {
            "candidate_id": "C6",
            "authorization_sha256": "a" * 64,
            "config_sha256": "b" * 64,
        }

    monkeypatch.setattr(mos, "run_c6_pipeline", fake_pipeline)
    assert mos.main(
        [
            "--forward-selection",
            str(tmp_path / "selection.json"),
            "--surface-control-from",
            str(tmp_path / "surface.json"),
            "--root",
            str(ROOT),
            "--artifact-root",
            str(tmp_path / "artifacts"),
            "--output-root",
            str(tmp_path / "mos"),
        ]
    ) == 0

    assert called["forward_selection"] == tmp_path / "selection.json"
    assert called["surface_decision"] == tmp_path / "surface.json"
    assert json.loads(capsys.readouterr().out)["candidate_id"] == "C6"


def test_c6_pipeline_rejects_noncanonical_seed_before_any_state_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifacts"
    output_root = tmp_path / "mos"
    ledger = output_root / "fit_ledger.json"
    artifact = artifact_root / "existing-model.txt"
    ledger.parent.mkdir(parents=True)
    artifact.parent.mkdir(parents=True)
    ledger.write_text("reserved_fits=0\n", encoding="utf-8")
    artifact.write_text("existing artifact\n", encoding="utf-8")
    before = {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    def authorization_would_begin_mutation(*_args: object, **_kwargs: object) -> None:
        ledger.write_text("reserved_fits=4\n", encoding="utf-8")
        artifact.write_text("changed artifact\n", encoding="utf-8")
        raise AssertionError("authorization was reached before seed validation")

    monkeypatch.setattr(
        trainer, "authorize_c6", authorization_would_begin_mutation
    )

    with pytest.raises(ValueError, match="seed.*42|42.*seed"):
        mos.run_c6_pipeline(
            root=ROOT,
            artifact_root=artifact_root,
            output_root=output_root,
            forward_selection=tmp_path / "selection.json",
            surface_decision=tmp_path / "surface.json",
            seed=7,
        )

    after = {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_c6_pipeline_prepares_native_bundle_with_frozen_c0_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = trainer._load_training_gate(ROOT)
    authorization = C6Authorization(
        selection_path=str(tmp_path / "selection.json"),
        root=str(ROOT),
        artifact_root=str(tmp_path / "artifacts"),
        surface_decision_path=str(tmp_path / "surface.json"),
        selected_parent_id="C5",
        evidence_json="{}",
        authorization_sha256="a" * 64,
    )
    native = object()
    prepared_native = object()
    external_frames = {"source": pd.DataFrame()}
    expected_native_schema = {
        target: materialize_v9_candidate_target_schema(
            gate.final_schema, "C0", target
        )
        for target in TARGET_COLS
    }
    stop = RuntimeError("stop after parent bundle assembly")

    monkeypatch.setattr(trainer, "authorize_c6", lambda *_args, **_kwargs: authorization)
    monkeypatch.setattr(trainer, "_load_training_gate", lambda _root: gate)
    monkeypatch.setattr(
        "features_gbdt_v2.build_feature_bundle",
        lambda _path: native,
    )
    prepare_calls: list[tuple[object, object]] = []

    def prepare(candidate: object, schema: object) -> object:
        prepare_calls.append((candidate, schema))
        return prepared_native

    monkeypatch.setattr(trainer, "_prepare_native_v9_bundle", prepare)
    monkeypatch.setattr(
        trainer, "_load_external_source_frames", lambda _root: external_frames
    )
    build_calls: list[tuple[object, object, object, object]] = []

    def stop_after_build(
        candidate: object,
        parent: object,
        sources: object,
        manifest: object,
    ) -> object:
        build_calls.append((candidate, parent, sources, manifest))
        raise stop

    monkeypatch.setattr("features_gbdt_v9.build_v9_bundle", stop_after_build)

    with pytest.raises(RuntimeError, match="stop after parent bundle assembly"):
        mos.run_c6_pipeline(
            root=ROOT,
            artifact_root=tmp_path / "artifacts",
            output_root=tmp_path / "mos",
            forward_selection=tmp_path / "selection.json",
            surface_decision=tmp_path / "surface.json",
        )

    assert prepare_calls == [(native, expected_native_schema)]
    assert build_calls == [
        (
            prepared_native,
            gate.catalog.by_id("C5"),
            external_frames,
            gate.source_manifest,
        )
    ]

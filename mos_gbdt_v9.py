from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from features_gbdt_v7 import feature_schema_hash
from gbdt_v9 import V9MOSContract, canonical_sha256
from validation_gbdt_v3 import FoldDefinition


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
MOS_COLUMNS = (
    "mos_kpx_group_1_wind_speed_pred",
    "mos_kpx_group_1_wind_speed_missing",
    "mos_kpx_group_2_wind_speed_pred",
    "mos_kpx_group_2_wind_speed_missing",
    "mos_kpx_group_3_wind_speed_pred",
    "mos_kpx_group_3_wind_speed_missing",
)
_FORBIDDEN_MODEL_TOKEN = re.compile(
    r"(?:^|_)(?:actual|generation|scada|residual|bias)(?:_|$)|station.*mos.*compact",
    re.IGNORECASE,
)
_ALLOWED_SOURCE_TOKEN = re.compile(r"(?:^|_)(?:gfs|ldaps|kma)(?:_|$)")


@dataclass(frozen=True)
class MOSInnerSplit:
    split_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    train_key_fingerprint: str
    valid_key_fingerprint: str
    prediction_key_fingerprint: str


@dataclass(frozen=True)
class MOSArtifact:
    target: str
    outer_fold: FoldDefinition
    feature_columns: tuple[str, ...]
    feature_hash: str
    model_params: Mapping[str, Any]
    inner_splits: tuple[MOSInnerSplit, ...]
    train_key_fingerprint: str
    prediction_keys: pd.DataFrame
    prediction_key_fingerprint: str
    train_predictions: pd.DataFrame
    outer_model: Any
    fit_count: int
    contract_sha256: str


def _validate_contract(contract: V9MOSContract) -> V9MOSContract:
    if not isinstance(contract, V9MOSContract):
        raise TypeError("contract must be a V9MOSContract")
    if (
        tuple(contract.columns) != MOS_COLUMNS
        or tuple(contract.feature_sources) != ("gfs", "ldaps", "kma_compact")
        or contract.target_label != "historical_scada_wind_speed"
        or contract.train_prediction_mode != "inner_prequential_oof"
        or contract.validation_fit_scope != "outer_training_role_only"
        or contract.test_prediction_mode != "full_historical_refit"
        or contract.missing_prediction_policy != "nan_with_missing_flag"
        or contract.max_auxiliary_prepromotion_fits != 12
    ):
        raise ValueError("V9 MOS contract differs from the frozen lineage")
    return contract


def _normalized_timestamps(values: pd.Series, label: str) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.isna().any():
        raise ValueError(f"{label} contains a missing timestamp")
    if isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        timestamps = timestamps.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return timestamps


def _assert_unique_keys(frame: pd.DataFrame, label: str) -> None:
    if frame[FORECAST_TIME_COLUMN].duplicated().any():
        raise ValueError(f"{label} contains duplicate forecast keys")


def _key_fingerprint(
    frame: pd.DataFrame, *, target: str, fold_id: str
) -> str:
    timestamps = _normalized_timestamps(frame[FORECAST_TIME_COLUMN], "MOS keys")
    payload = [timestamp.isoformat() for timestamp in timestamps]
    return canonical_sha256(
        {"target": target, "fold_id": fold_id, "prediction_keys": payload}
    )


def _fold_payload(fold: FoldDefinition) -> dict[str, str]:
    return {
        key: value.isoformat() if isinstance(value, pd.Timestamp) else str(value)
        for key, value in asdict(fold).items()
    }


def _mos_pair(target: str) -> tuple[str, str]:
    if target not in TARGET_COLS:
        raise ValueError(f"unknown MOS target: {target}")
    offset = TARGET_COLS.index(target) * 2
    return MOS_COLUMNS[offset], MOS_COLUMNS[offset + 1]


def _feature_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    columns = tuple(
        str(column)
        for column in frame.columns
        if str(column) != FORECAST_TIME_COLUMN
    )
    if not columns:
        raise ValueError("MOS input has no model features")
    forbidden = [column for column in columns if _FORBIDDEN_MODEL_TOKEN.search(column)]
    if forbidden:
        raise ValueError(
            f"MOS input contains forbidden actual/SCADA/V6 lineage: {forbidden[:4]}"
        )
    unsupported = [
        column for column in columns if not _ALLOWED_SOURCE_TOKEN.search(column.lower())
    ]
    if unsupported:
        raise ValueError(
            f"MOS input feature lineage is outside GFS/LDAPS/KMA: {unsupported[:4]}"
        )
    return columns


def _numeric_features(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    numeric = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return numeric.astype(float)


def build_mos_training_rows(
    native_external_features: pd.DataFrame,
    scada_wind: pd.DataFrame,
    outer_fold: FoldDefinition,
    contract: V9MOSContract,
) -> pd.DataFrame:
    """Build label-bearing rows from only the explicit outer-training role."""

    _validate_contract(contract)
    if not isinstance(native_external_features, pd.DataFrame):
        raise TypeError("native_external_features must be a DataFrame")
    if not isinstance(scada_wind, pd.DataFrame):
        raise TypeError("scada_wind must be a DataFrame")
    if not isinstance(outer_fold, FoldDefinition) or outer_fold.target not in TARGET_COLS:
        raise ValueError("outer_fold must be an explicit target-aware FoldDefinition")
    if FORECAST_TIME_COLUMN not in native_external_features:
        raise ValueError("MOS features lack forecast_kst_dtm")
    if FORECAST_TIME_COLUMN not in scada_wind:
        raise ValueError("historical SCADA labels lack forecast_kst_dtm")
    label_source = (
        contract.target_label
        if contract.target_label in scada_wind.columns
        else outer_fold.target
    )
    if label_source not in scada_wind.columns:
        raise ValueError("historical SCADA input lacks the target wind-speed label")

    features = native_external_features.copy(deep=True)
    labels = scada_wind.loc[:, [FORECAST_TIME_COLUMN, label_source]].copy(deep=True)
    labels.rename(columns={label_source: contract.target_label}, inplace=True)
    features[FORECAST_TIME_COLUMN] = _normalized_timestamps(
        features[FORECAST_TIME_COLUMN], "MOS feature keys"
    )
    labels[FORECAST_TIME_COLUMN] = _normalized_timestamps(
        labels[FORECAST_TIME_COLUMN], "historical SCADA keys"
    )
    _assert_unique_keys(features, "MOS feature rows")
    _assert_unique_keys(labels, "historical SCADA rows")
    feature_columns = _feature_columns(features)
    numeric_features = _numeric_features(features, feature_columns)
    for column in feature_columns:
        features[column] = numeric_features[column]
    labels[contract.target_label] = pd.to_numeric(
        labels[contract.target_label], errors="coerce"
    )

    timestamps = features[FORECAST_TIME_COLUMN]
    train_mask = timestamps.ge(outer_fold.train_start) & timestamps.lt(
        outer_fold.train_end
    )
    training = features.loc[train_mask].merge(
        labels,
        on=FORECAST_TIME_COLUMN,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if training.empty or training[contract.target_label].notna().sum() < 4:
        raise ValueError("MOS outer-training role lacks four chronological label rows")
    training.sort_values(FORECAST_TIME_COLUMN, kind="stable", inplace=True)
    training.reset_index(drop=True, inplace=True)
    if not training[FORECAST_TIME_COLUMN].lt(outer_fold.valid_start).all():
        raise ValueError("MOS chronology includes a non-training validation timestamp")
    training.attrs = {
        "outer_fold": _fold_payload(outer_fold),
        "outer_fold_definition": outer_fold,
        "mos_feature_columns": feature_columns,
        "target_label_columns": (contract.target_label,),
        "target_label_name": contract.target_label,
        "validation_fit_scope": contract.validation_fit_scope,
        "contract_sha256": contract.config_sha256,
    }
    return training


def make_mos_model(params: Mapping[str, Any]) -> lgb.LGBMRegressor:
    supplied = dict(params)
    if supplied.pop("family", None) != "lightgbm":
        raise ValueError("V9 MOS model family must be LightGBM")
    supplied.setdefault("n_jobs", -1)
    supplied.setdefault("verbosity", -1)
    return lgb.LGBMRegressor(**supplied)


def _model_predictions(
    model: Any, features: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    usable = features.notna().any(axis=1).to_numpy(dtype=bool)
    predictions = np.full(len(features), np.nan, dtype=float)
    if usable.any():
        values = np.asarray(model.predict(features.loc[usable]), dtype=float)
        if values.shape != (int(usable.sum()),):
            raise ValueError("MOS model returned an invalid prediction shape")
        finite = np.isfinite(values)
        positions = np.flatnonzero(usable)
        predictions[positions[finite]] = values[finite]
    missing = np.isnan(predictions).astype(float)
    return predictions, missing


def fit_prequential_mos(
    train_rows: pd.DataFrame,
    target: str,
    contract: V9MOSContract,
) -> MOSArtifact:
    """Fit three expanding inner models and one outer-history refit."""

    _validate_contract(contract)
    if not isinstance(train_rows, pd.DataFrame):
        raise TypeError("train_rows must be a DataFrame")
    if target not in TARGET_COLS or contract.target_label not in train_rows:
        raise ValueError("MOS fit requires one exact V9 target label")
    outer_fold = train_rows.attrs.get("outer_fold_definition")
    feature_columns = tuple(train_rows.attrs.get("mos_feature_columns", ()))
    if (
        not isinstance(outer_fold, FoldDefinition)
        or outer_fold.target != target
        or train_rows.attrs.get("contract_sha256") != contract.config_sha256
        or not feature_columns
    ):
        raise ValueError("MOS training rows lack frozen chronology/contract evidence")
    if any(_FORBIDDEN_MODEL_TOKEN.search(column) for column in feature_columns):
        raise ValueError("MOS model features contain forbidden V6/label lineage")
    if not set(feature_columns).issubset(train_rows.columns):
        raise ValueError("MOS training rows lack their frozen feature schema")

    rows = train_rows.copy(deep=True)
    rows[FORECAST_TIME_COLUMN] = _normalized_timestamps(
        rows[FORECAST_TIME_COLUMN], "MOS training keys"
    )
    _assert_unique_keys(rows, "MOS training rows")
    rows.sort_values(FORECAST_TIME_COLUMN, kind="stable", inplace=True)
    rows.reset_index(drop=True, inplace=True)
    if (
        not rows[FORECAST_TIME_COLUMN].ge(outer_fold.train_start).all()
        or not rows[FORECAST_TIME_COLUMN].lt(outer_fold.train_end).all()
        or not rows[FORECAST_TIME_COLUMN].lt(outer_fold.valid_start).all()
    ):
        raise ValueError("MOS training chronology exceeds the outer-training role")
    labels = pd.to_numeric(rows[contract.target_label], errors="coerce")
    timeline = rows[FORECAST_TIME_COLUMN].drop_duplicates()
    if len(timeline) < 4:
        raise ValueError("MOS prequential fit requires at least four timestamps")
    edges = np.linspace(0, len(timeline), num=5, dtype=int)
    if len(set(edges)) != 5:
        raise ValueError("MOS history is too short for three nonempty inner splits")

    pred_column, missing_column = _mos_pair(target)
    train_predictions = pd.DataFrame(
        {
            FORECAST_TIME_COLUMN: rows[FORECAST_TIME_COLUMN].copy(),
            pred_column: np.nan,
            missing_column: np.ones(len(rows), dtype=float),
        }
    )
    params = dict(contract.model_parameters)
    splits: list[MOSInnerSplit] = []
    for split_number in range(1, 4):
        train_times = timeline.iloc[: edges[split_number]]
        valid_times = timeline.iloc[
            edges[split_number] : edges[split_number + 1]
        ]
        train_mask = rows[FORECAST_TIME_COLUMN].isin(train_times) & labels.notna()
        valid_mask = rows[FORECAST_TIME_COLUMN].isin(valid_times)
        if not train_mask.any() or not valid_mask.any():
            raise ValueError("MOS inner chronology produced an empty split")
        train_keys = rows.loc[train_mask, [FORECAST_TIME_COLUMN]]
        valid_keys = rows.loc[valid_mask, [FORECAST_TIME_COLUMN]]
        if train_keys[FORECAST_TIME_COLUMN].max() >= valid_keys[
            FORECAST_TIME_COLUMN
        ].min():
            raise ValueError("MOS inner split is not strictly prequential")
        model = make_mos_model(params)
        model.fit(
            _numeric_features(rows.loc[train_mask], feature_columns),
            labels.loc[train_mask].astype(float),
        )
        predictions, missing = _model_predictions(
            model, _numeric_features(rows.loc[valid_mask], feature_columns)
        )
        train_predictions.loc[valid_mask, pred_column] = predictions
        train_predictions.loc[valid_mask, missing_column] = missing
        splits.append(
            MOSInnerSplit(
                split_id=f"inner_{split_number}",
                train_start=train_keys[FORECAST_TIME_COLUMN].min(),
                train_end=train_keys[FORECAST_TIME_COLUMN].max(),
                valid_start=valid_keys[FORECAST_TIME_COLUMN].min(),
                valid_end=valid_keys[FORECAST_TIME_COLUMN].max(),
                train_key_fingerprint=_key_fingerprint(
                    train_keys, target=target, fold_id=outer_fold.fold_id
                ),
                valid_key_fingerprint=_key_fingerprint(
                    valid_keys, target=target, fold_id=outer_fold.fold_id
                ),
                prediction_key_fingerprint=_key_fingerprint(
                    valid_keys, target=target, fold_id=outer_fold.fold_id
                ),
            )
        )

    full_mask = labels.notna()
    outer_model = make_mos_model(params)
    outer_model.fit(
        _numeric_features(rows.loc[full_mask], feature_columns),
        labels.loc[full_mask].astype(float),
    )
    prediction_keys = train_predictions.loc[:, [FORECAST_TIME_COLUMN]].copy()
    train_key_fingerprint = _key_fingerprint(
        rows.loc[full_mask, [FORECAST_TIME_COLUMN]],
        target=target,
        fold_id=outer_fold.fold_id,
    )
    prediction_key_fingerprint = _key_fingerprint(
        prediction_keys, target=target, fold_id=outer_fold.fold_id
    )
    feature_hash = canonical_sha256(
        {
            "columns": list(feature_columns),
            "dtypes": [str(rows[column].dtype) for column in feature_columns],
            "sources": list(contract.feature_sources),
        }
    )
    return MOSArtifact(
        target=target,
        outer_fold=outer_fold,
        feature_columns=feature_columns,
        feature_hash=feature_hash,
        model_params=MappingProxyType(params),
        inner_splits=tuple(splits),
        train_key_fingerprint=train_key_fingerprint,
        prediction_keys=prediction_keys,
        prediction_key_fingerprint=prediction_key_fingerprint,
        train_predictions=train_predictions,
        outer_model=outer_model,
        fit_count=4,
        contract_sha256=contract.config_sha256,
    )


def predict_outer_mos(
    artifact: MOSArtifact, outer_valid_features: pd.DataFrame
) -> pd.DataFrame:
    if not isinstance(artifact, MOSArtifact):
        raise TypeError("artifact must be a MOSArtifact")
    if not isinstance(outer_valid_features, pd.DataFrame):
        raise TypeError("outer_valid_features must be a DataFrame")
    required = {FORECAST_TIME_COLUMN, *artifact.feature_columns}
    if not required.issubset(outer_valid_features.columns):
        raise ValueError("outer MOS features differ from the frozen feature schema")
    forbidden = [
        str(column)
        for column in outer_valid_features.columns
        if _FORBIDDEN_MODEL_TOKEN.search(str(column))
    ]
    if forbidden:
        raise ValueError("outer MOS features contain forbidden label/V6 lineage")
    frame = outer_valid_features.copy(deep=True)
    frame[FORECAST_TIME_COLUMN] = _normalized_timestamps(
        frame[FORECAST_TIME_COLUMN], "outer MOS keys"
    )
    _assert_unique_keys(frame, "outer MOS rows")
    if frame[FORECAST_TIME_COLUMN].lt(artifact.outer_fold.valid_start).any():
        raise ValueError("outer MOS chronology predates the history-refit validation role")
    predictions, missing = _model_predictions(
        artifact.outer_model, _numeric_features(frame, artifact.feature_columns)
    )
    pred_column, missing_column = _mos_pair(artifact.target)
    result = pd.DataFrame(
        {
            FORECAST_TIME_COLUMN: frame[FORECAST_TIME_COLUMN].to_numpy(),
            pred_column: predictions,
            missing_column: missing,
        },
        index=outer_valid_features.index,
    )
    result.attrs = {
        "target": artifact.target,
        "prediction_mode": "full_historical_refit",
        "training_key_fingerprint": artifact.train_key_fingerprint,
        "feature_hash": artifact.feature_hash,
        "prediction_key_fingerprint": _key_fingerprint(
            result, target=artifact.target, fold_id=artifact.outer_fold.fold_id
        ),
    }
    return result


def _copy_base(base: BaseFeatureFrames) -> BaseFeatureFrames:
    return BaseFeatureFrames(
        train_df=base.train_df.copy(deep=True),
        test_df=base.test_df.copy(deep=True),
        train_spatial={key: value.copy(deep=True) for key, value in base.train_spatial.items()},
        test_spatial={key: value.copy(deep=True) for key, value in base.test_spatial.items()},
        spatial_metadata=base.spatial_metadata.copy(deep=True),
    )


def _artifact_input(
    bundle: FeatureBundle, artifact: MOSArtifact, split: str
) -> pd.DataFrame:
    base = bundle.base.train_df if split == "train" else bundle.base.test_df
    matrix = bundle.x_train[artifact.target] if split == "train" else bundle.x_test[
        artifact.target
    ]
    if FORECAST_TIME_COLUMN not in base:
        raise ValueError(f"bundle {split} keys lack forecast_kst_dtm")
    keys = base.loc[:, [FORECAST_TIME_COLUMN]].copy(deep=True)
    keys[FORECAST_TIME_COLUMN] = _normalized_timestamps(
        keys[FORECAST_TIME_COLUMN], f"bundle {split} keys"
    )
    _assert_unique_keys(keys, f"bundle {split} keys")
    if not set(artifact.feature_columns).issubset(matrix.columns):
        raise ValueError(f"bundle {split} lacks the MOS frozen feature schema")
    if len(base) != len(matrix) or not base.index.equals(matrix.index):
        raise ValueError(f"bundle {split} MOS row/index parity mismatch")
    return pd.concat(
        [
            keys,
            matrix.loc[:, list(artifact.feature_columns)].copy(deep=True),
        ],
        axis=1,
    )


def _aligned_train_pair(bundle: FeatureBundle, artifact: MOSArtifact) -> pd.DataFrame:
    inputs = _artifact_input(bundle, artifact, "train")
    pred_column, missing_column = _mos_pair(artifact.target)
    pair = pd.DataFrame(
        {
            pred_column: np.nan,
            missing_column: np.ones(len(inputs), dtype=float),
        },
        index=inputs.index,
    )
    timestamps = _normalized_timestamps(inputs[FORECAST_TIME_COLUMN], "bundle train keys")
    outer_mask = timestamps.ge(artifact.outer_fold.valid_start)
    if outer_mask.any():
        outer = predict_outer_mos(artifact, inputs.loc[outer_mask])
        pair.loc[outer_mask, [pred_column, missing_column]] = outer.loc[
            :, [pred_column, missing_column]
        ].to_numpy()
    safe = artifact.train_predictions.copy(deep=True)
    _assert_unique_keys(safe, "MOS train predictions")
    safe = safe.set_index(FORECAST_TIME_COLUMN)
    keyed = pd.Index(timestamps)
    matched = keyed.isin(safe.index)
    pair.loc[matched, [pred_column, missing_column]] = safe.loc[
        keyed[matched], [pred_column, missing_column]
    ].to_numpy()
    return pair.astype(float)


def _aligned_test_pair(bundle: FeatureBundle, artifact: MOSArtifact) -> pd.DataFrame:
    predicted = predict_outer_mos(artifact, _artifact_input(bundle, artifact, "test"))
    pred_column, missing_column = _mos_pair(artifact.target)
    return predicted.loc[:, [pred_column, missing_column]].astype(float)


def augment_with_mos(
    bundle: FeatureBundle,
    fold_artifacts: Mapping[str, MOSArtifact],
    contract: V9MOSContract,
) -> FeatureBundle:
    _validate_contract(contract)
    if not isinstance(bundle, FeatureBundle):
        raise TypeError("bundle must be a FeatureBundle")
    if not isinstance(fold_artifacts, Mapping) or set(fold_artifacts) != set(
        TARGET_COLS
    ):
        raise ValueError("MOS augmentation requires exactly one artifact per target")
    artifacts = {target: fold_artifacts[target] for target in TARGET_COLS}
    for target, artifact in artifacts.items():
        expected_fold_id = "G3-F3" if target == "kpx_group_3" else "G12-F3"
        if (
            not isinstance(artifact, MOSArtifact)
            or artifact.target != target
            or artifact.outer_fold.target != target
            or artifact.outer_fold.fold_id != expected_fold_id
            or artifact.contract_sha256 != contract.config_sha256
            or artifact.fit_count != 4
        ):
            raise ValueError("MOS artifact target/contract/fit evidence mismatch")
    fit_count = sum(artifact.fit_count for artifact in artifacts.values())
    if fit_count > contract.max_auxiliary_prepromotion_fits:
        raise ValueError("MOS auxiliary fits exceed the pre-promotion budget")
    v9_audit = bundle.audit.get("v9") if isinstance(bundle.audit, Mapping) else None
    parent_candidate = v9_audit.get("candidate_id") if isinstance(v9_audit, Mapping) else None
    if parent_candidate not in {"C4", "C5"}:
        raise ValueError("C6 MOS augmentation requires a selected C4/C5 parent")

    train_pairs = [_aligned_train_pair(bundle, artifacts[target]) for target in TARGET_COLS]
    test_pairs = [_aligned_test_pair(bundle, artifacts[target]) for target in TARGET_COLS]
    mos_train = pd.concat(train_pairs, axis=1).loc[:, list(MOS_COLUMNS)]
    mos_test = pd.concat(test_pairs, axis=1).loc[:, list(MOS_COLUMNS)]
    if list(mos_train.columns) != list(contract.columns) or list(
        mos_test.columns
    ) != list(contract.columns):
        raise ValueError("materialized MOS columns differ from the exact contract")

    working = FeatureBundle(
        base=_copy_base(bundle.base),
        x_train={
            target: frame.copy(deep=True)
            for target, frame in bundle.x_train.items()
        },
        x_test={
            target: frame.copy(deep=True)
            for target, frame in bundle.x_test.items()
        },
        feature_columns={
            target: list(columns)
            for target, columns in bundle.feature_columns.items()
        },
        audit=copy.deepcopy(bundle.audit),
    )
    for target in TARGET_COLS:
        if set(MOS_COLUMNS).intersection(working.x_train[target].columns):
            raise ValueError("parent bundle already contains MOS columns")
        working.x_train[target] = pd.concat(
            [working.x_train[target], mos_train.copy(deep=True)], axis=1
        )
        working.x_test[target] = pd.concat(
            [working.x_test[target], mos_test.copy(deep=True)], axis=1
        )
        working.feature_columns[target] = list(working.x_train[target].columns)
    materialization = working.audit.setdefault("v9", {})
    materialization["candidate_id"] = "C6"
    materialization["run_id"] = "v9_lgb_full_mos"
    target_blocks = materialization.get("target_blocks")
    if isinstance(target_blocks, Mapping):
        materialization["target_blocks"] = {
            target: [*map(str, target_blocks.get(target, ())), "mos"]
            for target in TARGET_COLS
        }
    block_counts = materialization.get("block_counts")
    if isinstance(block_counts, Mapping):
        materialization["block_counts"] = {
            target: {**dict(block_counts.get(target, {})), "mos": len(MOS_COLUMNS)}
            for target in TARGET_COLS
        }
    membership = materialization.get("block_membership")
    if isinstance(membership, Mapping):
        materialization["block_membership"] = {
            target: {
                **dict(membership.get(target, {})),
                **{column: "mos" for column in MOS_COLUMNS},
            }
            for target in TARGET_COLS
        }
    lineage = materialization.get("lineage")
    if isinstance(lineage, Mapping):
        materialization["lineage"] = {
            target: {
                **dict(lineage.get(target, {})),
                **{
                    column: list(contract.feature_sources)
                    for column in MOS_COLUMNS
                },
            }
            for target in TARGET_COLS
        }
        materialization["schema_hashes"] = {
            target: feature_schema_hash(
                working.x_train[target], materialization["lineage"][target]
            )
            for target in TARGET_COLS
        }
    working.audit["v9_mos"] = {
        "candidate_id": "C6",
        "run_id": "v9_lgb_full_mos",
        "parent_candidate_id": parent_candidate,
        "contract_sha256": contract.config_sha256,
        "columns": list(MOS_COLUMNS),
        "auxiliary_fit_count": fit_count,
        "chronology_audit": "PASS",
        "artifacts": {
            target: {
                "outer_fold": _fold_payload(artifact.outer_fold),
                "inner_splits": [asdict(split) for split in artifact.inner_splits],
                "train_key_fingerprint": artifact.train_key_fingerprint,
                "prediction_key_fingerprint": artifact.prediction_key_fingerprint,
                "feature_hash": artifact.feature_hash,
                "model_params": dict(artifact.model_params),
            }
            for target, artifact in artifacts.items()
        },
    }
    return working


def _is_quality_column(column: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")
    return bool(
        normalized.endswith("external_available_flag")
        or (
            "forecast_lead" in normalized
            and any(token in normalized for token in ("category", "bucket"))
        )
        or (
            "usable" in normalized
            and "count" in normalized
            and ("source" in normalized or "grid" in normalized)
        )
        or ("fallback" in normalized and "flag" in normalized)
        or normalized.endswith("missing_source_count")
    )


def availability_ablated_feature_columns(columns: Sequence[str]) -> tuple[str, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("feature columns must be a sequence")
    normalized = tuple(map(str, columns))
    if len(normalized) != len(set(normalized)):
        raise ValueError("feature columns must be unique")
    return tuple(column for column in normalized if not _is_quality_column(column))


__all__ = [
    "MOS_COLUMNS",
    "MOSArtifact",
    "MOSInnerSplit",
    "augment_with_mos",
    "availability_ablated_feature_columns",
    "build_mos_training_rows",
    "fit_prequential_mos",
    "make_mos_model",
    "predict_outer_mos",
]

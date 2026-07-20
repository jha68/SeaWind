from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, TARGET_COLS
from features_gbdt_v7 import feature_schema_hash
from gbdt_v9 import V9MOSContract, canonical_sha256
from validation_gbdt_v3 import FoldDefinition, rolling_fold_definitions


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
_PROVIDER_METADATA_TOKEN = re.compile(
    r"(?:^|_)(?:provider|issue|availability|publication|path|bucket|key|url|"
    r"filename|last_modified|etag|checksum|sha256)(?:_|$)",
    re.IGNORECASE,
)
_ROOT = Path(__file__).resolve().parent
_SOURCE_MANIFEST = _ROOT / "configs/gbdt_v9_feature_manifest.json"
_FINAL_SCHEMA = _ROOT / "configs/gbdt_v9_final_feature_schema.json"
_SOURCE_AUDIT = _ROOT / "reports/analysis_runs/gbdt_v9_integrity_audit.json"
_SOURCE_CONTRACT = _ROOT / "configs/gbdt_v6_external_data_contract.json"
_V9_CONTRACT = _ROOT / "configs/gbdt_v9_contract.json"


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
    prediction_key_fingerprint: str
    prediction_key_rows: tuple[str, ...]
    train_prediction_rows: tuple[tuple[str, float | None, float], ...]
    outer_model: Any
    fit_count: int
    contract_sha256: str
    source_binding_json: str
    source_binding_sha256: str
    model_sha256: str
    artifact_sha256: str
    ledger_path: str | None
    ledger_reservation_id: str | None

    @property
    def prediction_keys(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                FORECAST_TIME_COLUMN: pd.to_datetime(
                    list(self.prediction_key_rows), errors="raise"
                )
            }
        )

    @property
    def train_predictions(self) -> pd.DataFrame:
        pred_column, missing_column = _mos_pair(self.target)
        return pd.DataFrame(
            {
                FORECAST_TIME_COLUMN: pd.to_datetime(
                    [row[0] for row in self.train_prediction_rows], errors="raise"
                ),
                pred_column: [np.nan if row[1] is None else row[1] for row in self.train_prediction_rows],
                missing_column: [row[2] for row in self.train_prediction_rows],
            }
        )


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


def _frozen_fold(fold: FoldDefinition) -> FoldDefinition:
    if not isinstance(fold, FoldDefinition):
        raise ValueError("outer fold must be a frozen FoldDefinition")
    matches = [
        candidate
        for candidate in rolling_fold_definitions()
        if candidate.target == fold.target and candidate.fold_id == fold.fold_id
    ]
    if len(matches) != 1 or fold != matches[0]:
        raise ValueError("outer fold differs from the complete frozen fold definition")
    return matches[0]


def _load_json_evidence(path: Path, label: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if type(payload) is not dict or payload.get("config_sha256") != canonical_sha256(payload):
        raise ValueError(f"{label} self-hash mismatch")
    return payload


def _validate_source_binding(
    frame: pd.DataFrame,
    columns: Sequence[str],
    target: str,
    *,
    verify_values: bool = True,
) -> tuple[dict[str, Any], str]:
    binding = frame.attrs.get("mos_source_binding")
    if type(binding) is not dict:
        raise ValueError("MOS feature source manifest/lineage binding is missing")
    manifest = _load_json_evidence(_SOURCE_MANIFEST, "MOS source manifest")
    final_schema = _load_json_evidence(_FINAL_SCHEMA, "MOS final schema")
    source_audit = _load_json_evidence(_SOURCE_AUDIT, "MOS source audit")
    source_contract = json.loads(_SOURCE_CONTRACT.read_text(encoding="utf-8"))
    v9_contract = _load_json_evidence(_V9_CONTRACT, "V9 cutoff contract")
    source_contract_sha256 = canonical_sha256(source_contract)
    if (
        source_audit.get("status") != "PASS"
        or source_audit.get("teacher_blind") is not True
        or source_audit.get("manifest_config_sha256") != manifest["config_sha256"]
        or binding.get("source_manifest_sha256") != manifest["config_sha256"]
        or binding.get("final_schema_sha256") != final_schema["config_sha256"]
        or binding.get("source_audit_sha256") != source_audit["config_sha256"]
        or binding.get("source_contract_sha256") != source_contract_sha256
        or binding.get("v9_contract_sha256") != v9_contract["config_sha256"]
        or binding.get("operational_cutoff") != source_contract.get("operational_cutoff")
        or source_contract.get("strict_cutoff") is not True
        or binding.get("cutoff") != v9_contract.get("cutoff")
        or binding.get("target") != target
        or binding.get("parent_candidate_id") not in {"C4", "C5"}
    ):
        raise ValueError("MOS source manifest/audit binding differs from frozen evidence")

    # Import lazily because the V9 feature materializer imports this module for
    # the frozen MOS column declaration.
    from features_gbdt_v9 import materialize_v9_candidate_target_schema

    parent = str(binding["parent_candidate_id"])
    materialized = materialize_v9_candidate_target_schema(
        final_schema, parent, target
    )
    by_name = {str(entry["feature"]): entry for entry in materialized}
    parent_target_schema = next(
        item for item in final_schema["candidates"] if item["candidate_id"] == parent
    )["targets"][target]
    if binding.get("parent_schema_sha256") != parent_target_schema.get("schema_hash"):
        raise ValueError("MOS parent schema binding differs from Task 3 evidence")
    lineage = binding.get("feature_lineage")
    if type(lineage) is not dict or set(lineage) != set(columns):
        raise ValueError("MOS feature lineage binding is not exact")
    quality_flags = binding.get("quality_flags")
    if type(quality_flags) is not list or not set(map(str, quality_flags)).issubset(columns):
        raise ValueError("MOS quality-flag binding is invalid")
    manifest_by_name = {
        str(entry.get("feature")): entry
        for entry in manifest.get("features", [])
        if type(entry) is dict
    }
    for column in columns:
        if _PROVIDER_METADATA_TOKEN.search(column):
            raise ValueError(f"MOS provider metadata is not model lineage: {column}")
        entry = by_name.get(column)
        supplied_lineage = lineage.get(column)
        if entry is None or supplied_lineage != entry.get("source_lineage"):
            raise ValueError(f"MOS feature is not bound to the final schema lineage: {column}")
        sources = set(map(str, supplied_lineage))
        if not sources or not sources.issubset({"gfs", "ldaps", "kma_safe"}):
            raise ValueError(f"MOS feature has ineligible source lineage: {column}")
        if "kma_safe" in sources:
            manifest_entry = manifest_by_name.get(column)
            if (
                manifest_entry is None
                or manifest_entry.get("block_id") != "kma_compact"
                or manifest_entry.get("forbidden_reason") not in {"", None}
                or target not in manifest_entry.get("target_scope", [])
                or manifest_entry.get("source_lineage") != supplied_lineage
            ):
                raise ValueError(f"MOS KMA feature lacks exact Task 2/3 manifest lineage: {column}")
    expected_quality = sorted(
        column
        for column in columns
        if bool(manifest_by_name.get(column, {}).get("is_quality_flag"))
    )
    if sorted(map(str, quality_flags)) != expected_quality:
        raise ValueError("MOS quality flags differ from the signed source manifest")
    if verify_values:
        values = frame.loc[:, [FORECAST_TIME_COLUMN, *columns]].copy(deep=True)
        values[FORECAST_TIME_COLUMN] = pd.to_datetime(
            values[FORECAST_TIME_COLUMN], errors="raise"
        )
        value_sha256 = _feature_value_sha256(values, columns)
        if binding.get("feature_values_sha256") != value_sha256:
            raise ValueError("MOS feature values differ from their Task 3 parent binding")
    else:
        value_sha256 = str(binding.get("feature_values_sha256", ""))
        if len(value_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in value_sha256
        ):
            raise ValueError("MOS bound feature-value fingerprint is invalid")
    normalized = {
        "parent_candidate_id": parent,
        "target": target,
        "source_manifest_sha256": manifest["config_sha256"],
        "final_schema_sha256": final_schema["config_sha256"],
        "source_audit_sha256": source_audit["config_sha256"],
        "source_contract_sha256": source_contract_sha256,
        "v9_contract_sha256": v9_contract["config_sha256"],
        "operational_cutoff": source_contract["operational_cutoff"],
        "cutoff": v9_contract["cutoff"],
        "parent_schema_sha256": parent_target_schema["schema_hash"],
        "feature_values_sha256": value_sha256,
        "feature_lineage": {column: list(map(str, lineage[column])) for column in columns},
        "quality_flags": expected_quality,
    }
    return normalized, canonical_sha256(normalized)


def _feature_value_sha256(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> str:
    values = frame.loc[:, [FORECAST_TIME_COLUMN, *columns]].copy(deep=True)
    values[FORECAST_TIME_COLUMN] = pd.to_datetime(
        values[FORECAST_TIME_COLUMN], errors="raise"
    )
    return hashlib.sha256(
        pd.util.hash_pandas_object(values, index=True).to_numpy().tobytes()
    ).hexdigest()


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
    outer_fold = _frozen_fold(outer_fold)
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
    source_binding, source_binding_sha256 = _validate_source_binding(
        native_external_features, feature_columns, outer_fold.target
    )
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
        "source_binding": source_binding,
        "source_binding_sha256": source_binding_sha256,
        "training_feature_values_sha256": _feature_value_sha256(
            training, feature_columns
        ),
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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _reserve_fit_budget(
    train_rows: pd.DataFrame,
    target: str,
    fold: FoldDefinition,
    contract: V9MOSContract,
    c6_authorization: Any | None,
) -> tuple[str | None, str | None]:
    authorization_sha256: str | None = None
    selected_parent_id: str | None = None
    if c6_authorization is not None:
        from train_gbdt_v9 import verify_c6_authorization

        verified = verify_c6_authorization(c6_authorization)
        authorization_sha256 = str(verified.authorization_sha256)
        selected_parent_id = str(verified.selected_parent_id)
        path = (
            Path(verified.root).resolve()
            / "reports/artifacts/gbdt_v9_c6_mos_state"
            / authorization_sha256
            / "fit_ledger.json"
        )
        raw_path: str | None = str(path)
    else:
        raw_path = None
    if raw_path is None:
        return None, None
    path = Path(str(raw_path)).resolve()
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            ledger = json.loads(path.read_text(encoding="utf-8"))
        else:
            ledger = {
                "version": "gbdt_v9_mos_fit_ledger_v1",
                "contract_sha256": contract.config_sha256,
                "max_fits": contract.max_auxiliary_prepromotion_fits,
                "authorization_sha256": authorization_sha256,
                "selected_parent_id": selected_parent_id,
                "reserved_fits": 0,
                "attempts": 0,
                "reservations": [],
            }
        if (
            type(ledger) is not dict
            or ledger.get("version") != "gbdt_v9_mos_fit_ledger_v1"
            or ledger.get("contract_sha256") != contract.config_sha256
            or ledger.get("max_fits") != contract.max_auxiliary_prepromotion_fits
            or ledger.get("authorization_sha256") != authorization_sha256
            or ledger.get("selected_parent_id") != selected_parent_id
            or type(ledger.get("reserved_fits")) is not int
            or type(ledger.get("attempts")) is not int
            or type(ledger.get("reservations")) is not list
            or ledger["reserved_fits"] != 4 * len(ledger["reservations"])
        ):
            raise ValueError("MOS persistent fit budget ledger is invalid")
        ledger["attempts"] += 1
        if authorization_sha256 is not None and target in {
            item.get("target")
            for item in ledger["reservations"]
            if type(item) is dict
        }:
            _atomic_write_json(path, ledger)
            raise PermissionError(f"MOS target fit replay is forbidden: {target}")
        if ledger["reserved_fits"] + 4 > contract.max_auxiliary_prepromotion_fits:
            _atomic_write_json(path, ledger)
            raise PermissionError("MOS auxiliary fit budget of 12 is exhausted")
        reservation = {
            "ordinal": len(ledger["reservations"]) + 1,
            "target": target,
            "fold": _fold_payload(fold),
            "fit_count": 4,
            "source_binding_sha256": train_rows.attrs.get("source_binding_sha256"),
            "authorization_sha256": authorization_sha256,
            "selected_parent_id": selected_parent_id,
        }
        reservation_id = canonical_sha256(reservation)
        reservation["reservation_id"] = reservation_id
        ledger["reservations"].append(reservation)
        ledger["reserved_fits"] += 4
        _atomic_write_json(path, ledger)
        return str(path), reservation_id


def _model_sha256(model: Any) -> str:
    booster = getattr(model, "booster_", None)
    if callable(getattr(model, "model_to_string", None)):
        state: Any = model.model_to_string()
    elif booster is not None and callable(getattr(booster, "model_to_string", None)):
        state: Any = booster.model_to_string()
    else:
        params = model.get_params(deep=True) if callable(getattr(model, "get_params", None)) else {}
        public_state = {
            str(key): str(value)
            for key, value in vars(model).items()
            if not str(key).startswith("_") and key not in {"fit_index"}
        }
        state = {"class": type(model).__qualname__, "params": params, "state": public_state}
    return canonical_sha256({"model": state})


def write_mos_artifact(artifact: MOSArtifact, directory: Path) -> Path:
    _validate_artifact(artifact)
    destination = Path(directory)
    if destination.exists():
        raise FileExistsError(f"MOS artifact already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        os.path.join(destination.parent, f".{destination.name}.{os.getpid()}.tmp")
    )
    if staging.exists():
        raise FileExistsError(f"MOS staging path already exists: {staging}")
    staging.mkdir()
    try:
        booster = getattr(artifact.outer_model, "booster_", artifact.outer_model)
        if not callable(getattr(booster, "save_model", None)):
            raise ValueError("MOS outer model is not persistable")
        model_path = staging / "model.txt"
        booster.save_model(str(model_path))
        payload = _artifact_payload(
            target=artifact.target,
            outer_fold=artifact.outer_fold,
            feature_columns=artifact.feature_columns,
            feature_hash=artifact.feature_hash,
            model_params=artifact.model_params,
            inner_splits=artifact.inner_splits,
            train_key_fingerprint=artifact.train_key_fingerprint,
            prediction_key_fingerprint=artifact.prediction_key_fingerprint,
            prediction_key_rows=artifact.prediction_key_rows,
            train_prediction_rows=artifact.train_prediction_rows,
            fit_count=artifact.fit_count,
            contract_sha256=artifact.contract_sha256,
            source_binding_json=artifact.source_binding_json,
            source_binding_sha256=artifact.source_binding_sha256,
            model_sha256=artifact.model_sha256,
            ledger_path=artifact.ledger_path,
            ledger_reservation_id=artifact.ledger_reservation_id,
        )
        persisted = {
            "version": "gbdt_v9_mos_artifact_v1",
            "artifact": payload,
            "artifact_sha256": artifact.artifact_sha256,
            "model_file": "model.txt",
            "model_file_sha256": canonical_sha256(
                {"bytes_hex": model_path.read_bytes().hex()}
            ),
        }
        persisted["config_sha256"] = canonical_sha256(persisted)
        _atomic_write_json(staging / "artifact.json", persisted)
        os.replace(staging, destination)
    except BaseException:
        if staging.exists():
            for child in staging.iterdir():
                child.unlink()
            staging.rmdir()
        raise
    return destination


def load_mos_artifact(directory: Path) -> MOSArtifact:
    source = Path(directory)
    persisted = json.loads((source / "artifact.json").read_text(encoding="utf-8"))
    if (
        type(persisted) is not dict
        or persisted.get("version") != "gbdt_v9_mos_artifact_v1"
        or persisted.get("config_sha256") != canonical_sha256(persisted)
        or persisted.get("model_file") != "model.txt"
    ):
        raise ValueError("persisted MOS artifact integrity failed")
    model_path = source / "model.txt"
    if persisted.get("model_file_sha256") != canonical_sha256(
        {"bytes_hex": model_path.read_bytes().hex()}
    ):
        raise ValueError("persisted MOS model file hash mismatch")
    payload = persisted.get("artifact")
    if type(payload) is not dict or persisted.get("artifact_sha256") != canonical_sha256(payload):
        raise ValueError("persisted MOS artifact content hash mismatch")
    fold_payload = payload["outer_fold"]
    fold = FoldDefinition(
        fold_id=str(fold_payload["fold_id"]),
        target=str(fold_payload["target"]),
        train_start=pd.Timestamp(fold_payload["train_start"]),
        train_end=pd.Timestamp(fold_payload["train_end"]),
        valid_start=pd.Timestamp(fold_payload["valid_start"]),
        valid_end=pd.Timestamp(fold_payload["valid_end"]),
    )
    splits = tuple(
        MOSInnerSplit(
            split_id=str(item["split_id"]),
            train_start=pd.Timestamp(item["train_start"]),
            train_end=pd.Timestamp(item["train_end"]),
            valid_start=pd.Timestamp(item["valid_start"]),
            valid_end=pd.Timestamp(item["valid_end"]),
            train_key_fingerprint=str(item["train_key_fingerprint"]),
            valid_key_fingerprint=str(item["valid_key_fingerprint"]),
            prediction_key_fingerprint=str(item["prediction_key_fingerprint"]),
        )
        for item in payload["inner_splits"]
    )
    artifact = MOSArtifact(
        target=str(payload["target"]),
        outer_fold=fold,
        feature_columns=tuple(map(str, payload["feature_columns"])),
        feature_hash=str(payload["feature_hash"]),
        model_params=MappingProxyType(dict(payload["model_params"])),
        inner_splits=splits,
        train_key_fingerprint=str(payload["train_key_fingerprint"]),
        prediction_key_fingerprint=str(payload["prediction_key_fingerprint"]),
        prediction_key_rows=tuple(map(str, payload["prediction_key_rows"])),
        train_prediction_rows=tuple(
            (str(row[0]), None if row[1] is None else float(row[1]), float(row[2]))
            for row in payload["train_prediction_rows"]
        ),
        outer_model=lgb.Booster(model_file=str(model_path)),
        fit_count=int(payload["fit_count"]),
        contract_sha256=str(payload["contract_sha256"]),
        source_binding_json=str(payload["source_binding_json"]),
        source_binding_sha256=str(payload["source_binding_sha256"]),
        model_sha256=str(payload["model_sha256"]),
        artifact_sha256=str(persisted["artifact_sha256"]),
        ledger_path=payload.get("ledger_path"),
        ledger_reservation_id=payload.get("ledger_reservation_id"),
    )
    _validate_artifact(artifact)
    return artifact


def _prediction_rows(frame: pd.DataFrame, target: str) -> tuple[tuple[str, float | None, float], ...]:
    pred_column, missing_column = _mos_pair(target)
    result: list[tuple[str, float | None, float]] = []
    for timestamp, prediction, missing in frame.loc[
        :, [FORECAST_TIME_COLUMN, pred_column, missing_column]
    ].itertuples(index=False, name=None):
        value = float(prediction) if pd.notna(prediction) else None
        result.append((pd.Timestamp(timestamp).isoformat(), value, float(missing)))
    return tuple(result)


def _artifact_payload(
    *,
    target: str,
    outer_fold: FoldDefinition,
    feature_columns: Sequence[str],
    feature_hash: str,
    model_params: Mapping[str, Any],
    inner_splits: Sequence[MOSInnerSplit],
    train_key_fingerprint: str,
    prediction_key_fingerprint: str,
    prediction_key_rows: Sequence[str],
    train_prediction_rows: Sequence[tuple[str, float | None, float]],
    fit_count: int,
    contract_sha256: str,
    source_binding_json: str,
    source_binding_sha256: str,
    model_sha256: str,
    ledger_path: str | None,
    ledger_reservation_id: str | None,
) -> dict[str, Any]:
    return {
        "target": target,
        "outer_fold": _fold_payload(outer_fold),
        "feature_columns": list(feature_columns),
        "feature_hash": feature_hash,
        "model_params": dict(model_params),
        "inner_splits": [
            {
                key: value.isoformat() if isinstance(value, pd.Timestamp) else value
                for key, value in asdict(split).items()
            }
            for split in inner_splits
        ],
        "train_key_fingerprint": train_key_fingerprint,
        "prediction_key_fingerprint": prediction_key_fingerprint,
        "prediction_key_rows": list(prediction_key_rows),
        "train_prediction_rows": [list(row) for row in train_prediction_rows],
        "fit_count": fit_count,
        "contract_sha256": contract_sha256,
        "source_binding_json": source_binding_json,
        "source_binding_sha256": source_binding_sha256,
        "model_sha256": model_sha256,
        "ledger_path": ledger_path,
        "ledger_reservation_id": ledger_reservation_id,
    }


def fit_prequential_mos(
    train_rows: pd.DataFrame,
    target: str,
    contract: V9MOSContract,
    *,
    c6_authorization: Any | None = None,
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
    outer_fold = _frozen_fold(outer_fold)
    if any(_FORBIDDEN_MODEL_TOKEN.search(column) for column in feature_columns):
        raise ValueError("MOS model features contain forbidden V6/label lineage")
    if not set(feature_columns).issubset(train_rows.columns):
        raise ValueError("MOS training rows lack their frozen feature schema")
    bound = train_rows.loc[:, [FORECAST_TIME_COLUMN, *feature_columns]].copy(deep=True)
    bound.attrs["mos_source_binding"] = copy.deepcopy(
        train_rows.attrs.get("source_binding")
    )
    source_binding, source_binding_sha256 = _validate_source_binding(
        bound, feature_columns, target, verify_values=False
    )
    if source_binding_sha256 != train_rows.attrs.get("source_binding_sha256"):
        raise ValueError("MOS training rows source binding hash mismatch")
    if _feature_value_sha256(
        train_rows, feature_columns
    ) != train_rows.attrs.get("training_feature_values_sha256"):
        raise ValueError("MOS training feature value fingerprint changed after binding")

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

    ledger_path, reservation_id = _reserve_fit_budget(
        train_rows, target, outer_fold, contract, c6_authorization
    )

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
    prediction_key_rows = tuple(
        pd.Timestamp(value).isoformat()
        for value in prediction_keys[FORECAST_TIME_COLUMN]
    )
    train_prediction_rows = _prediction_rows(train_predictions, target)
    model_sha256 = _model_sha256(outer_model)
    source_binding_json = json.dumps(
        source_binding, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    payload = _artifact_payload(
        target=target,
        outer_fold=outer_fold,
        feature_columns=feature_columns,
        feature_hash=feature_hash,
        model_params=params,
        inner_splits=splits,
        train_key_fingerprint=train_key_fingerprint,
        prediction_key_fingerprint=prediction_key_fingerprint,
        prediction_key_rows=prediction_key_rows,
        train_prediction_rows=train_prediction_rows,
        fit_count=4,
        contract_sha256=contract.config_sha256,
        source_binding_json=source_binding_json,
        source_binding_sha256=source_binding_sha256,
        model_sha256=model_sha256,
        ledger_path=ledger_path,
        ledger_reservation_id=reservation_id,
    )
    return MOSArtifact(
        target=target,
        outer_fold=outer_fold,
        feature_columns=feature_columns,
        feature_hash=feature_hash,
        model_params=MappingProxyType(params),
        inner_splits=tuple(splits),
        train_key_fingerprint=train_key_fingerprint,
        prediction_key_fingerprint=prediction_key_fingerprint,
        prediction_key_rows=prediction_key_rows,
        train_prediction_rows=train_prediction_rows,
        outer_model=outer_model,
        fit_count=4,
        contract_sha256=contract.config_sha256,
        source_binding_json=source_binding_json,
        source_binding_sha256=source_binding_sha256,
        model_sha256=model_sha256,
        artifact_sha256=canonical_sha256(payload),
        ledger_path=ledger_path,
        ledger_reservation_id=reservation_id,
    )


def _validate_artifact(artifact: MOSArtifact) -> None:
    if not isinstance(artifact, MOSArtifact):
        raise TypeError("artifact must be a MOSArtifact")
    frozen = _frozen_fold(artifact.outer_fold)
    if frozen.target != artifact.target or artifact.fit_count != 4:
        raise ValueError("MOS artifact target/frozen fold/fit evidence mismatch")
    if artifact.contract_sha256 == "" or artifact.source_binding_sha256 == "":
        raise ValueError("MOS artifact integrity binding is missing")
    try:
        source_binding = json.loads(artifact.source_binding_json)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("MOS artifact source binding is invalid") from exc
    probe = pd.DataFrame(columns=[FORECAST_TIME_COLUMN, *artifact.feature_columns])
    probe.attrs["mos_source_binding"] = source_binding
    _, current_binding_hash = _validate_source_binding(
        probe, artifact.feature_columns, artifact.target, verify_values=False
    )
    if current_binding_hash != artifact.source_binding_sha256:
        raise ValueError("MOS artifact source manifest binding changed")
    prediction_keys = artifact.prediction_keys
    train_predictions = artifact.train_predictions
    _assert_unique_keys(prediction_keys, "MOS artifact prediction keys")
    _assert_unique_keys(train_predictions, "MOS artifact train predictions")
    if not prediction_keys[FORECAST_TIME_COLUMN].equals(
        train_predictions[FORECAST_TIME_COLUMN]
    ):
        raise ValueError("MOS artifact prediction key rows are inconsistent")
    if not train_predictions[FORECAST_TIME_COLUMN].ge(frozen.train_start).all() or not train_predictions[
        FORECAST_TIME_COLUMN
    ].lt(frozen.train_end).all():
        raise ValueError("MOS artifact history predictions overwrite outer validation/test")
    if _key_fingerprint(
        prediction_keys, target=artifact.target, fold_id=frozen.fold_id
    ) != artifact.prediction_key_fingerprint:
        raise ValueError("MOS artifact prediction key fingerprint mismatch")
    if _model_sha256(artifact.outer_model) != artifact.model_sha256:
        raise ValueError("MOS artifact model integrity hash mismatch")
    payload = _artifact_payload(
        target=artifact.target,
        outer_fold=frozen,
        feature_columns=artifact.feature_columns,
        feature_hash=artifact.feature_hash,
        model_params=artifact.model_params,
        inner_splits=artifact.inner_splits,
        train_key_fingerprint=artifact.train_key_fingerprint,
        prediction_key_fingerprint=artifact.prediction_key_fingerprint,
        prediction_key_rows=artifact.prediction_key_rows,
        train_prediction_rows=artifact.train_prediction_rows,
        fit_count=artifact.fit_count,
        contract_sha256=artifact.contract_sha256,
        source_binding_json=artifact.source_binding_json,
        source_binding_sha256=artifact.source_binding_sha256,
        model_sha256=artifact.model_sha256,
        ledger_path=artifact.ledger_path,
        ledger_reservation_id=artifact.ledger_reservation_id,
    )
    if canonical_sha256(payload) != artifact.artifact_sha256:
        raise ValueError("MOS artifact content integrity hash mismatch")
    if artifact.ledger_path is not None:
        ledger = json.loads(Path(artifact.ledger_path).read_text(encoding="utf-8"))
        reservations = ledger.get("reservations", []) if type(ledger) is dict else []
        if (
            ledger.get("reserved_fits", 0) > ledger.get("max_fits", -1)
            or artifact.ledger_reservation_id
            not in {item.get("reservation_id") for item in reservations if type(item) is dict}
        ):
            raise ValueError("MOS artifact persistent fit reservation is invalid")


def predict_outer_mos(
    artifact: MOSArtifact, outer_valid_features: pd.DataFrame
) -> pd.DataFrame:
    _validate_artifact(artifact)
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


def _f3_fold_for_target(target: str) -> FoldDefinition:
    matches = [
        fold
        for fold in rolling_fold_definitions()
        if fold.target == target and fold.fold_id.endswith("-F3")
    ]
    if len(matches) != 1:
        raise ValueError(f"target lacks one frozen F3 fold: {target}")
    return matches[0]


def _missing_mos_pair(index: pd.Index, artifact: MOSArtifact) -> pd.DataFrame:
    pred_column, missing_column = _mos_pair(artifact.target)
    return pd.DataFrame(
        {
            pred_column: np.nan,
            missing_column: np.ones(len(index), dtype=float),
        },
        index=index,
    )


def _aligned_train_pair(
    bundle: FeatureBundle,
    artifact: MOSArtifact,
    consumer_target: str,
) -> pd.DataFrame:
    inputs = _artifact_input(bundle, artifact, "train")
    pred_column, missing_column = _mos_pair(artifact.target)
    pair = _missing_mos_pair(inputs.index, artifact)
    consumer_fold = _f3_fold_for_target(consumer_target)
    timestamps = _normalized_timestamps(inputs[FORECAST_TIME_COLUMN], "bundle train keys")
    outer_mask = timestamps.ge(artifact.outer_fold.valid_start) & (
        artifact.outer_fold.train_end <= consumer_fold.train_end
    )
    if outer_mask.any():
        outer = predict_outer_mos(artifact, inputs.loc[outer_mask])
        pair.loc[outer_mask, [pred_column, missing_column]] = outer.loc[
            :, [pred_column, missing_column]
        ].to_numpy()
    safe = artifact.train_predictions.copy(deep=True)
    _assert_unique_keys(safe, "MOS train predictions")
    safe = safe.set_index(FORECAST_TIME_COLUMN)
    keyed = pd.Index(timestamps)
    matched = keyed.isin(safe.index) & timestamps.lt(consumer_fold.valid_start)
    pair.loc[matched, [pred_column, missing_column]] = safe.loc[
        keyed[matched], [pred_column, missing_column]
    ].to_numpy()
    return pair.astype(float)


def _aligned_test_pair(
    bundle: FeatureBundle,
    artifact: MOSArtifact,
    consumer_target: str,
) -> pd.DataFrame:
    inputs = _artifact_input(bundle, artifact, "test")
    pred_column, missing_column = _mos_pair(artifact.target)
    consumer_fold = _f3_fold_for_target(consumer_target)
    if artifact.outer_fold.train_end > consumer_fold.train_end:
        return _missing_mos_pair(inputs.index, artifact)
    predicted = predict_outer_mos(artifact, inputs)
    return predicted.loc[:, [pred_column, missing_column]].astype(float)


def augment_with_mos(
    bundle: FeatureBundle,
    fold_artifacts: Mapping[str, MOSArtifact],
    contract: V9MOSContract,
    *,
    c6_authorization: Any | None = None,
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
        _validate_artifact(artifact)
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
    if any(
        json.loads(artifact.source_binding_json).get("parent_candidate_id")
        != parent_candidate
        for artifact in artifacts.values()
    ):
        raise ValueError("MOS artifacts differ from the exact parent source lineage")
    authorization_sha256: str | None = None
    if c6_authorization is not None:
        from train_gbdt_v9 import verify_c6_authorization

        verified = verify_c6_authorization(c6_authorization)
        if verified.selected_parent_id != parent_candidate:
            raise PermissionError("C6 authorization differs from the materialized parent")
        authorization_sha256 = verified.authorization_sha256
        ledger_paths = {artifact.ledger_path for artifact in artifacts.values()}
        if None in ledger_paths or len(ledger_paths) != 1:
            raise PermissionError("authorized C6 requires one shared persistent fit ledger")
        canonical_ledger = (
            Path(verified.root).resolve()
            / "reports/artifacts/gbdt_v9_c6_mos_state"
            / verified.authorization_sha256
            / "fit_ledger.json"
        ).resolve()
        if Path(str(next(iter(ledger_paths)))).resolve() != canonical_ledger:
            raise PermissionError("authorized C6 fit ledger path is not canonical")
        ledger = json.loads(canonical_ledger.read_text(encoding="utf-8"))
        artifact_reservations = {
            artifact.ledger_reservation_id for artifact in artifacts.values()
        }
        ledger_reservations = {
            item.get("reservation_id")
            for item in ledger.get("reservations", [])
            if type(item) is dict
        }
        if (
            ledger.get("reserved_fits") != contract.max_auxiliary_prepromotion_fits
            or ledger.get("attempts") != len(TARGET_COLS)
            or ledger.get("authorization_sha256") != verified.authorization_sha256
            or ledger.get("selected_parent_id") != verified.selected_parent_id
            or {
                item.get("target")
                for item in ledger.get("reservations", [])
                if type(item) is dict
            }
            != set(TARGET_COLS)
            or None in artifact_reservations
            or artifact_reservations != ledger_reservations
        ):
            raise PermissionError("authorized C6 persistent fit budget evidence is incomplete")

    mos_train: dict[str, pd.DataFrame] = {}
    mos_test: dict[str, pd.DataFrame] = {}
    for consumer_target in TARGET_COLS:
        mos_train[consumer_target] = pd.concat(
            [
                _aligned_train_pair(bundle, artifacts[source_target], consumer_target)
                for source_target in TARGET_COLS
            ],
            axis=1,
        ).loc[:, list(MOS_COLUMNS)]
        mos_test[consumer_target] = pd.concat(
            [
                _aligned_test_pair(bundle, artifacts[source_target], consumer_target)
                for source_target in TARGET_COLS
            ],
            axis=1,
        ).loc[:, list(MOS_COLUMNS)]
        if (
            list(mos_train[consumer_target].columns) != list(contract.columns)
            or list(mos_test[consumer_target].columns) != list(contract.columns)
        ):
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
            [working.x_train[target], mos_train[target].copy(deep=True)], axis=1
        )
        working.x_test[target] = pd.concat(
            [working.x_test[target], mos_test[target].copy(deep=True)], axis=1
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
        "authorization_sha256": authorization_sha256,
        "source_quality_flags": sorted(
            {
                str(column)
                for artifact in artifacts.values()
                for column in json.loads(artifact.source_binding_json).get(
                    "quality_flags", []
                )
            }
        ),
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


def _cli_source_frame(
    bundle: FeatureBundle,
    target: str,
    parent_candidate_id: str,
) -> pd.DataFrame:
    manifest = _load_json_evidence(_SOURCE_MANIFEST, "MOS source manifest")
    final_schema = _load_json_evidence(_FINAL_SCHEMA, "MOS final schema")
    source_audit = _load_json_evidence(_SOURCE_AUDIT, "MOS source audit")
    source_contract = json.loads(_SOURCE_CONTRACT.read_text(encoding="utf-8"))
    v9_contract = _load_json_evidence(_V9_CONTRACT, "V9 cutoff contract")
    from features_gbdt_v9 import materialize_v9_candidate_target_schema

    schema = materialize_v9_candidate_target_schema(
        final_schema, parent_candidate_id, target
    )
    manifest_by_name = {
        str(item["feature"]): item
        for item in manifest["features"]
        if type(item) is dict
    }
    selected = [
        str(item["feature"])
        for item in schema
        if set(map(str, item["source_lineage"])).issubset(
            {"gfs", "ldaps", "kma_safe"}
        )
        and _ALLOWED_SOURCE_TOKEN.search(str(item["feature"]).lower())
        and not _PROVIDER_METADATA_TOKEN.search(str(item["feature"]))
        and (
            "kma_safe" not in item["source_lineage"]
            or str(item["feature"]) in manifest_by_name
        )
    ]
    if not selected:
        raise ValueError(f"{target} has no signed MOS-eligible source features")
    frame = pd.concat(
        [
            bundle.base.train_df.loc[:, [FORECAST_TIME_COLUMN]].copy(deep=True),
            bundle.x_train[target].loc[:, selected].copy(deep=True),
        ],
        axis=1,
    )
    value_sha256 = hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    ).hexdigest()
    parent_target_schema = next(
        item
        for item in final_schema["candidates"]
        if item["candidate_id"] == parent_candidate_id
    )["targets"][target]
    lineage_by_name = {str(item["feature"]): item["source_lineage"] for item in schema}
    frame.attrs["mos_source_binding"] = {
        "parent_candidate_id": parent_candidate_id,
        "target": target,
        "source_manifest_sha256": manifest["config_sha256"],
        "final_schema_sha256": final_schema["config_sha256"],
        "source_audit_sha256": source_audit["config_sha256"],
        "source_contract_sha256": canonical_sha256(source_contract),
        "v9_contract_sha256": v9_contract["config_sha256"],
        "operational_cutoff": source_contract["operational_cutoff"],
        "cutoff": v9_contract["cutoff"],
        "parent_schema_sha256": parent_target_schema["schema_hash"],
        "feature_values_sha256": value_sha256,
        "feature_lineage": {column: lineage_by_name[column] for column in selected},
        "quality_flags": sorted(
            column
            for column in selected
            if bool(manifest_by_name.get(column, {}).get("is_quality_flag"))
        ),
    }
    return frame


def run_c6_pipeline(
    *,
    root: Path,
    artifact_root: Path,
    output_root: Path,
    forward_selection: Path,
    surface_decision: Path,
    seed: int = 42,
) -> dict[str, Any]:
    if type(seed) is not int or seed != 42:
        raise ValueError("signed V9 C6 pipeline seed must equal frozen value 42")
    import train_gbdt_v9 as trainer
    from analyze_gbdt_monthly_residual_diagnostics_v4 import _load_scada_hourly_wind
    from features_gbdt_v2 import build_feature_bundle
    from features_gbdt_v9 import (
        build_v9_bundle,
        materialize_v9_candidate_target_schema,
    )
    from gbdt_v9 import load_v9_mos_contract

    root = Path(root).resolve()
    artifact_root = Path(artifact_root).resolve()
    output_root = Path(output_root).resolve()
    authorization = trainer.authorize_c6(
        Path(forward_selection),
        root=root,
        artifact_root=artifact_root,
        surface_decision=Path(surface_decision),
    )
    gate = trainer._load_training_gate(root)
    parent_candidate = gate.catalog.by_id(authorization.selected_parent_id)
    native_schema = {
        target: materialize_v9_candidate_target_schema(
            gate.final_schema, "C0", target
        )
        for target in TARGET_COLS
    }
    native = trainer._prepare_native_v9_bundle(
        build_feature_bundle(root / "open"), native_schema
    )
    source_frames = trainer._load_external_source_frames(root)
    parent_bundle = build_v9_bundle(
        native, parent_candidate, source_frames, gate.source_manifest
    )
    scada = _load_scada_hourly_wind(root / "open/train")
    mos_contract = load_v9_mos_contract(root / "configs/gbdt_v9_mos_contract.json")
    fitted: dict[str, MOSArtifact] = {}
    for target in TARGET_COLS:
        fold = next(
            item
            for item in rolling_fold_definitions()
            if item.target == target and item.fold_id.endswith("-F3")
        )
        labels = scada.loc[
            scada["target"].eq(target),
            [FORECAST_TIME_COLUMN, "scada_wind_speed"],
        ].rename(columns={"scada_wind_speed": target})
        rows = build_mos_training_rows(
            _cli_source_frame(parent_bundle, target, authorization.selected_parent_id),
            labels,
            fold,
            mos_contract,
        )
        artifact = fit_prequential_mos(
            rows,
            target,
            mos_contract,
            c6_authorization=authorization,
        )
        directory = output_root / "mos_artifacts" / fold.fold_id / target
        write_mos_artifact(artifact, directory)
        fitted[target] = load_mos_artifact(directory)
    augmented = augment_with_mos(
        parent_bundle,
        fitted,
        mos_contract,
        c6_authorization=authorization,
    )
    c6 = trainer.train_v9_candidate(
        "C6",
        ("F3",),
        root=root,
        output_root=artifact_root,
        bundle=augmented,
        seed=seed,
        c6_authorization=authorization,
    )
    ablation = trainer.evaluate_mos_availability_ablation(
        augmented,
        c6_artifact=c6,
        c6_authorization=authorization,
        root=root,
        output_root=output_root,
        seed=seed,
    )
    result = {
        "version": "gbdt_v9_c6_pipeline_v1",
        "candidate_id": c6.candidate_id,
        "run_id": c6.run_id,
        "fold_artifacts": len(c6.folds),
        "authorization_sha256": authorization.authorization_sha256,
        "selected_parent_id": authorization.selected_parent_id,
        "fit_ledger": str(next(iter(fitted.values())).ledger_path),
        "availability_ablation_sha256": ablation["config_sha256"],
    }
    result["config_sha256"] = canonical_sha256(result)
    _atomic_write_json(output_root / "gbdt_v9_c6_pipeline.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the signed fold-safe V9 C6 MOS branch")
    parser.add_argument("--forward-selection", type=Path, required=True)
    parser.add_argument("--surface-control-from", type=Path, required=True)
    parser.add_argument("--fold", choices=("F3",), default="F3")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--artifact-root", type=Path, default=Path("reports/artifacts"))
    parser.add_argument("--output-root", type=Path, default=Path("reports/artifacts/gbdt_v9_c6_mos"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    result = run_c6_pipeline(
        root=args.root,
        artifact_root=args.artifact_root,
        output_root=args.output_root,
        forward_selection=args.forward_selection,
        surface_decision=args.surface_control_from,
        seed=args.seed,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


__all__ = [
    "MOS_COLUMNS",
    "MOSArtifact",
    "MOSInnerSplit",
    "augment_with_mos",
    "availability_ablated_feature_columns",
    "build_mos_training_rows",
    "fit_prequential_mos",
    "load_mos_artifact",
    "main",
    "make_mos_model",
    "predict_outer_mos",
    "run_c6_pipeline",
    "write_mos_artifact",
]


if __name__ == "__main__":
    raise SystemExit(main())

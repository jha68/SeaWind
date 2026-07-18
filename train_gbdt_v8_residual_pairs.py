from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd


EXPECTED_RESIDUAL_CONTRACT_SHA256 = (
    "84e716f29a90673df70386a0b2b4cc58742a60438c28fe1ccdea84534d1f5d9f"
)
DEFAULT_RESIDUAL_CONTRACT_PATH = (
    Path(__file__).resolve().parent / "configs" / "gbdt_v8_residual_contract.json"
)
NATIVE_SCHEMA_REFERENCE_RELATIVE_PATH = (
    "reports/artifacts/g3a_lgb_native_replay/models/feature_schema_kpx_group_3.csv"
)
OOF_KEYS = ("target", "fold_id", "forecast_kst_dtm")
G3_FOLDS = ("G3-F1", "G3-F2", "G3-F3")
TIME_FEATURES = frozenset(
    {
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "doy_sin",
        "doy_cos",
        "is_winter",
    }
)
FORBIDDEN_RESIDUAL_FEATURE_TOKENS = (
    "actual",
    "residual",
    "error",
    "ficr",
    "scada",
    "issue_kst_dtm",
    "available_kst_dtm",
    "stopped_probability",
)


@dataclass(frozen=True)
class ResidualContract:
    version: str
    target: str
    capacity_kwh: float
    fold_schema: str
    training_label: str
    native_feature_columns: tuple[str, ...]
    prediction_context_columns: tuple[str, ...]
    prediction_context_artifacts: Mapping[str, str]
    external_candidates: tuple[str, ...]
    external_blocks: Mapping[str, tuple[str, ...]]
    external_lineage_artifacts: Mapping[str, str]
    excluded_features: tuple[str, ...]
    model_parameters: Mapping[str, object]
    weight_policy: Mapping[str, object]
    stage_history: Mapping[str, tuple[str, ...]]
    stage_prediction_fold: Mapping[str, str | None]
    stage_expected_rows: Mapping[str, Mapping[str, int]]
    stage_states: Mapping[str, str]
    final_state: str
    run_ids: tuple[str, ...]
    artifact_run_budget: int
    fit_budget: int
    contract_sha256: str

    @property
    def f1_state(self) -> str:
        return self.stage_states["F1"]


@dataclass(frozen=True)
class ResidualCandidate:
    run_id: str
    external_blocks: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("residual candidate run_id must be non-empty")
        if len(self.external_blocks) != len(set(self.external_blocks)):
            raise ValueError("residual candidate external blocks must be unique")


@dataclass(frozen=True)
class ResidualStageFit:
    model: object | None
    predictions: pd.DataFrame
    metadata: dict[str, object]


def residual_contract_sha256(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("contract_sha256", None)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_exact_type(value: object, expected: type, label: str) -> None:
    if type(value) is not expected:
        raise ValueError(f"residual contract {label} has the wrong JSON type")


def _require_string_list(payload: Mapping[str, Any], field: str) -> list[str]:
    value = payload.get(field)
    _require_exact_type(value, list, field)
    if not all(type(item) is str and item for item in value):
        raise ValueError(f"residual contract {field} must be a non-null string list")
    return value


def _validate_residual_contract_payload(payload: Mapping[str, Any]) -> None:
    expected_fields = {
        "version",
        "target",
        "capacity_kwh",
        "fold_schema",
        "training_label",
        "native_feature_columns",
        "prediction_context_columns",
        "prediction_context_artifacts",
        "external_candidates",
        "external_blocks",
        "external_lineage_artifacts",
        "excluded_features",
        "model_parameters",
        "weight_policy",
        "stages",
        "final_state",
        "run_ids",
        "artifact_run_budget",
        "fit_budget",
        "contract_sha256",
    }
    if set(payload) != expected_fields:
        raise ValueError("residual contract fields do not match the frozen schema")
    for field in (
        "version",
        "target",
        "fold_schema",
        "training_label",
        "final_state",
        "contract_sha256",
    ):
        _require_exact_type(payload.get(field), str, field)
    _require_exact_type(payload.get("capacity_kwh"), float, "capacity_kwh")
    for field in ("artifact_run_budget", "fit_budget"):
        _require_exact_type(payload.get(field), int, field)
    for field in (
        "native_feature_columns",
        "prediction_context_columns",
        "external_candidates",
        "excluded_features",
        "run_ids",
    ):
        _require_string_list(payload, field)
    for field in (
        "prediction_context_artifacts",
        "external_blocks",
        "external_lineage_artifacts",
        "model_parameters",
        "weight_policy",
        "stages",
    ):
        _require_exact_type(payload.get(field), dict, field)

    if payload["contract_sha256"] != residual_contract_sha256(payload):
        raise ValueError("residual contract SHA256 mismatch")
    if payload["contract_sha256"] != EXPECTED_RESIDUAL_CONTRACT_SHA256:
        raise ValueError("residual contract does not match the pinned payload")

    stages = payload["stages"]
    if set(stages) != {"F1", "F2", "F3"}:
        raise ValueError("residual contract stages must be exactly F1/F2/F3")
    for stage, row in stages.items():
        _require_exact_type(row, dict, f"stages.{stage}")
        if set(row) != {
            "state",
            "history_folds",
            "prediction_fold",
            "expected_fit_rows",
            "expected_prediction_rows",
        }:
            raise ValueError(f"residual contract stage {stage} schema mismatch")
        _require_exact_type(row["state"], str, f"stages.{stage}.state")
        _require_exact_type(
            row["history_folds"], list, f"stages.{stage}.history_folds"
        )
        if not all(type(value) is str for value in row["history_folds"]):
            raise ValueError(f"residual contract stage {stage} history is invalid")
        if row["prediction_fold"] is not None:
            _require_exact_type(
                row["prediction_fold"], str, f"stages.{stage}.prediction_fold"
            )
        for field in ("expected_fit_rows", "expected_prediction_rows"):
            _require_exact_type(row[field], int, f"stages.{stage}.{field}")


def load_residual_contract(path: Path) -> ResidualContract:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError("residual contract must be a JSON object")
    _validate_residual_contract_payload(payload)

    stages = payload["stages"]
    expected_rows = {
        stage: MappingProxyType(
            {
                "fit": int(row["expected_fit_rows"]),
                "prediction": int(row["expected_prediction_rows"]),
            }
        )
        for stage, row in stages.items()
    }
    return ResidualContract(
        version=payload["version"],
        target=payload["target"],
        capacity_kwh=payload["capacity_kwh"],
        fold_schema=payload["fold_schema"],
        training_label=payload["training_label"],
        native_feature_columns=tuple(payload["native_feature_columns"]),
        prediction_context_columns=tuple(payload["prediction_context_columns"]),
        prediction_context_artifacts=MappingProxyType(
            dict(payload["prediction_context_artifacts"])
        ),
        external_candidates=tuple(payload["external_candidates"]),
        external_blocks=MappingProxyType(
            {
                key: tuple(value)
                for key, value in payload["external_blocks"].items()
            }
        ),
        external_lineage_artifacts=MappingProxyType(
            dict(payload["external_lineage_artifacts"])
        ),
        excluded_features=tuple(payload["excluded_features"]),
        model_parameters=MappingProxyType(dict(payload["model_parameters"])),
        weight_policy=MappingProxyType(dict(payload["weight_policy"])),
        stage_history=MappingProxyType(
            {
                stage: tuple(row["history_folds"])
                for stage, row in stages.items()
            }
        ),
        stage_prediction_fold=MappingProxyType(
            {stage: row["prediction_fold"] for stage, row in stages.items()}
        ),
        stage_expected_rows=MappingProxyType(expected_rows),
        stage_states=MappingProxyType(
            {stage: row["state"] for stage, row in stages.items()}
        ),
        final_state=payload["final_state"],
        run_ids=tuple(payload["run_ids"]),
        artifact_run_budget=payload["artifact_run_budget"],
        fit_budget=payload["fit_budget"],
        contract_sha256=payload["contract_sha256"],
    )


def _external_block_options(contract: ResidualContract) -> set[tuple[str, ...]]:
    return {(), *(tuple(value) for value in contract.external_blocks.values())}


def _bundle_lineage_rows(bundle: object) -> list[dict[str, object]]:
    audit = getattr(bundle, "audit", None)
    if not isinstance(audit, Mapping):
        raise ValueError("residual feature bundle lacks audit metadata")
    raw = audit.get("g3a_feature_lineage", [])
    if not isinstance(raw, list) or not all(isinstance(row, Mapping) for row in raw):
        raise ValueError("residual feature bundle has invalid G3A lineage metadata")
    return [dict(row) for row in raw]


def residual_feature_columns(
    bundle: object,
    external_blocks: tuple[str, ...],
) -> tuple[str, ...]:
    contract = load_residual_contract(DEFAULT_RESIDUAL_CONTRACT_PATH)
    requested = tuple(str(block) for block in external_blocks)
    if requested not in _external_block_options(contract):
        raise ValueError("residual candidate does not match a frozen external block set")
    x_train = getattr(bundle, "x_train", {})
    x_test = getattr(bundle, "x_test", {})
    if contract.target not in x_train or contract.target not in x_test:
        raise ValueError("residual feature bundle lacks the frozen G3 frames")
    train = x_train[contract.target]
    test = x_test[contract.target]
    matched_prefix = (
        *contract.native_feature_columns,
        *contract.prediction_context_columns,
    )
    missing = [column for column in matched_prefix if column not in train]
    if missing:
        raise ValueError(f"residual feature bundle lacks frozen columns: {missing}")
    if any(column not in test for column in matched_prefix):
        raise ValueError("residual train/test matched columns differ")

    external: list[str] = []
    seen: set[str] = set()
    for row in _bundle_lineage_rows(bundle):
        block_id = str(row.get("block_id", ""))
        feature = str(row.get("feature", ""))
        if block_id not in requested or feature in contract.excluded_features:
            continue
        if not feature or feature in seen:
            raise ValueError("residual external lineage contains an invalid duplicate")
        if feature not in train or feature not in test:
            raise ValueError("residual external lineage feature is absent from bundle")
        lineage = str(row.get("source_lineage", ""))
        if not lineage.startswith("EXTERNAL|EXTERNAL:"):
            raise ValueError("residual external feature lacks explicit provenance")
        external.append(feature)
        seen.add(feature)
    if requested and not external:
        raise ValueError("residual frozen external block produced no physical features")
    columns = (*matched_prefix, *external)
    if len(columns) != len(set(columns)):
        raise ValueError("residual feature schema contains duplicate columns")
    return columns


def _native_source_lineage(feature: str, contract: ResidualContract) -> str:
    if feature in TIME_FEATURES:
        return "TIME"
    if feature in contract.prediction_context_columns:
        return "PREDICTION_CONTEXT"
    if feature.startswith("gfs_ldaps_") or feature == "forecast_disagreement_index":
        return "PREDICTION_CONTEXT"
    if feature.startswith("gfs_"):
        return "GFS"
    if feature.startswith("ldaps_"):
        return "LDAPS"
    raise ValueError(f"residual native feature lacks frozen lineage: {feature}")


def build_residual_feature_lineage(
    bundle: object,
    external_blocks: tuple[str, ...],
) -> pd.DataFrame:
    contract = load_residual_contract(DEFAULT_RESIDUAL_CONTRACT_PATH)
    columns = residual_feature_columns(bundle, external_blocks)
    train = getattr(bundle, "x_train")[contract.target]
    native_count = len(contract.native_feature_columns) + len(
        contract.prediction_context_columns
    )
    rows: list[dict[str, object]] = []
    for feature in columns[:native_count]:
        rows.append(
            {
                "target": contract.target,
                "feature": feature,
                "block_id": "",
                "source_id": "",
                "independence_family": "",
                "source_lineage": _native_source_lineage(feature, contract),
                "dtype": str(train[feature].dtype),
            }
        )
    by_feature = {
        str(row.get("feature")): row for row in _bundle_lineage_rows(bundle)
    }
    for feature in columns[native_count:]:
        source = by_feature[feature]
        rows.append(
            {
                "target": contract.target,
                "feature": feature,
                "block_id": str(source["block_id"]),
                "source_id": str(source["source_id"]),
                "independence_family": str(source["independence_family"]),
                "source_lineage": str(source["source_lineage"]),
                "dtype": str(train[feature].dtype),
            }
        )
    return pd.DataFrame(rows)


def _canonical_prediction_artifact(
    frame: pd.DataFrame,
    label: str,
    contract: ResidualContract,
) -> pd.DataFrame:
    required = {*OOF_KEYS, "actual", "prediction"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} prediction context is missing columns: {missing}")
    if not frame["target"].notna().all():
        raise ValueError(f"{label} prediction context has null targets")
    result = frame.loc[
        frame["target"].eq(contract.target),
        [*OOF_KEYS, "actual", "prediction"],
    ].copy()
    if result.empty:
        raise ValueError(f"{label} prediction context has no frozen G3 rows")
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    if result["forecast_kst_dtm"].isna().any():
        raise ValueError(f"{label} prediction context has null timestamps")
    if not result["target"].eq(contract.target).all():
        raise ValueError(f"{label} prediction context must be G3-only")
    if not result["fold_id"].notna().all() or not result["fold_id"].isin(
        G3_FOLDS
    ).all():
        raise ValueError(f"{label} prediction context has invalid folds")
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label} prediction context has duplicate keys")
    for column in ("actual", "prediction"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
        if not np.isfinite(result[column].to_numpy()).all():
            raise ValueError(f"{label} prediction context {column} must be finite")
    if result["actual"].lt(0.0).any():
        raise ValueError(f"{label} prediction context actual must be non-negative")
    if not result["prediction"].between(0.0, contract.capacity_kwh).all():
        raise ValueError(f"{label} prediction context must already be capacity clipped")
    return result.sort_values(list(OOF_KEYS), kind="stable").reset_index(drop=True)


def build_prediction_context(
    root: Path,
    contract: ResidualContract,
) -> pd.DataFrame:
    frames: dict[str, pd.DataFrame] = {}
    for role, relative in contract.prediction_context_artifacts.items():
        path = Path(root) / relative
        if not path.is_file():
            raise ValueError(f"missing {role} prediction context artifact: {path}")
        frames[role] = _canonical_prediction_artifact(
            pd.read_csv(path), role, contract
        )
    anchor = frames["anchor"]
    for role in ("cat", "xgb", "lgb"):
        frame = frames[role]
        if not anchor.loc[:, OOF_KEYS].equals(frame.loc[:, OOF_KEYS]):
            raise ValueError(f"{role} prediction context keys differ from anchor")
        if not np.array_equal(
            anchor["actual"].to_numpy(), frame["actual"].to_numpy()
        ):
            raise ValueError(f"{role} prediction context actual differs from anchor")

    result = anchor.loc[:, [*OOF_KEYS, "actual"]].copy()
    for role in ("anchor", "cat", "xgb", "lgb"):
        result[f"{role}_prediction_cf"] = (
            frames[role]["prediction"].to_numpy(dtype=float) / contract.capacity_kwh
        )
    family = result[
        ["cat_prediction_cf", "xgb_prediction_cf", "lgb_prediction_cf"]
    ].to_numpy(dtype=float)
    result["family_mean_cf"] = family.mean(axis=1)
    result["family_std_cf"] = family.std(axis=1, ddof=0)
    result["family_range_cf"] = family.max(axis=1) - family.min(axis=1)
    result["cat_minus_xgb_cf"] = (
        result["cat_prediction_cf"] - result["xgb_prediction_cf"]
    )
    result["cat_minus_lgb_cf"] = (
        result["cat_prediction_cf"] - result["lgb_prediction_cf"]
    )
    result["xgb_minus_lgb_cf"] = (
        result["xgb_prediction_cf"] - result["lgb_prediction_cf"]
    )
    result["anchor_minus_family_mean_cf"] = (
        result["anchor_prediction_cf"] - result["family_mean_cf"]
    )
    return result.loc[
        :, [*OOF_KEYS, "actual", *contract.prediction_context_columns]
    ]


def _stage_masks(
    frame: pd.DataFrame,
    stage: str,
    contract: ResidualContract,
) -> tuple[pd.Series, pd.Series]:
    history = contract.stage_history[stage]
    prediction_fold = contract.stage_prediction_fold[stage]
    fit_mask = frame["fold_id"].isin(history)
    prediction_mask = (
        pd.Series(False, index=frame.index)
        if prediction_fold is None
        else frame["fold_id"].eq(prediction_fold)
    )
    return fit_mask, prediction_mask


def stage_training_weights(
    frame: pd.DataFrame,
    stage: str,
    contract: ResidualContract,
) -> np.ndarray:
    if stage not in {"F2", "F3"}:
        raise ValueError("residual training weights exist only for F2/F3")
    fit_mask, _ = _stage_masks(frame, stage, contract)
    fit = frame.loc[fit_mask].sort_values(
        ["forecast_kst_dtm", "fold_id", "target"], kind="stable"
    )
    actual = pd.to_numeric(fit["actual"], errors="raise").astype(float)
    if actual.empty or not np.isfinite(actual.to_numpy()).all():
        raise ValueError("residual training actual history must be finite and non-empty")
    from weights_gbdt_v3 import WeightPolicy, fit_weight_policy

    policy = WeightPolicy(
        kind=str(contract.weight_policy["kind"]),
        alpha=float(contract.weight_policy["alpha"]),
        beta=float(contract.weight_policy["beta"]),
    )
    fitted = fit_weight_policy(actual, contract.target, policy)
    return np.ascontiguousarray(fitted.transform(actual, contract.target), dtype=np.float64)


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _frame_key_records(frame: pd.DataFrame) -> list[dict[str, str]]:
    keys = frame.loc[:, OOF_KEYS].copy()
    keys["forecast_kst_dtm"] = pd.to_datetime(
        keys["forecast_kst_dtm"]
    ).dt.strftime("%Y-%m-%d %H:%M:%S")
    return keys.to_dict(orient="records")


def consumed_feature_matrix_sha256(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> str:
    columns = [*OOF_KEYS, "actual", "anchor_prediction", *feature_columns]
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"consumed residual frame is missing columns: {missing}")
    canonical = frame.loc[:, columns].copy()
    canonical["forecast_kst_dtm"] = pd.to_datetime(
        canonical["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    canonical = canonical.sort_values(
        ["forecast_kst_dtm", "fold_id", "target"], kind="stable"
    ).reset_index(drop=True)
    schema = json.dumps(
        {
            "columns": [str(column) for column in canonical.columns],
            "dtypes": [str(dtype) for dtype in canonical.dtypes],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(schema)
    digest.update(
        pd.util.hash_pandas_object(canonical, index=False).to_numpy().tobytes()
    )
    return digest.hexdigest()


def _validate_residual_features(feature_columns: tuple[str, ...]) -> None:
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("residual feature columns must be unique")
    for feature in feature_columns:
        lowered = feature.lower()
        if any(token in lowered for token in FORBIDDEN_RESIDUAL_FEATURE_TOKENS):
            raise ValueError(f"forbidden residual inference feature: {feature}")


def fit_residual_stage(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    stage: str,
    contract: ResidualContract,
    *,
    enforce_expected_rows: bool = True,
) -> ResidualStageFit:
    if stage == "FINAL":
        raise ValueError(f"FINAL is disabled: {contract.final_state}")
    if stage not in {"F1", "F2", "F3"}:
        raise ValueError(f"unknown residual stage: {stage}")
    if stage == "F1":
        return ResidualStageFit(
            model=None,
            predictions=pd.DataFrame(),
            metadata={
                "stage": "F1",
                "state": contract.f1_state,
                "fit_rows": 0,
                "prediction_rows": 0,
                "promotable": False,
            },
        )
    _validate_residual_features(feature_columns)
    required = {*OOF_KEYS, "actual", "anchor_prediction", *feature_columns}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"residual stage frame is missing columns: {missing}")
    working = frame.copy()
    working["forecast_kst_dtm"] = pd.to_datetime(
        working["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    if working.duplicated(list(OOF_KEYS)).any():
        raise ValueError("residual stage frame has duplicate row keys")
    if not working["target"].notna().all() or not working["target"].eq(
        contract.target
    ).all():
        raise ValueError("residual stage frame must be G3-only")
    fit_mask, prediction_mask = _stage_masks(working, stage, contract)
    expected = contract.stage_expected_rows[stage]
    if enforce_expected_rows and (
        int(fit_mask.sum()) != expected["fit"]
        or int(prediction_mask.sum()) != expected["prediction"]
    ):
        raise ValueError(
            f"residual {stage} row counts differ from frozen contract: "
            f"fit={int(fit_mask.sum())}, prediction={int(prediction_mask.sum())}"
        )
    fit = working.loc[fit_mask].sort_values(
        ["forecast_kst_dtm", "fold_id", "target"], kind="stable"
    )
    prediction = working.loc[prediction_mask].sort_values(
        ["forecast_kst_dtm", "fold_id", "target"], kind="stable"
    )
    if fit.empty or prediction.empty:
        raise ValueError(f"residual {stage} requires non-empty fit and prediction rows")
    fit_max = fit["forecast_kst_dtm"].max()
    prediction_min = prediction["forecast_kst_dtm"].min()
    if not fit_max < prediction_min:
        raise ValueError(f"residual {stage} chronology is not strictly forward")
    x_fit = fit.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
    x_prediction = prediction.loc[:, feature_columns].apply(
        pd.to_numeric, errors="raise"
    )
    anchor_fit = pd.to_numeric(fit["anchor_prediction"], errors="raise").astype(float)
    actual_fit = pd.to_numeric(fit["actual"], errors="raise").astype(float)
    if not np.isfinite(anchor_fit.to_numpy()).all() or not np.isfinite(
        actual_fit.to_numpy()
    ).all():
        raise ValueError("residual fit target inputs must be finite")
    y_fit = (actual_fit - anchor_fit) / contract.capacity_kwh
    weights = stage_training_weights(working, stage, contract)
    if len(weights) != len(x_fit):
        raise ValueError("residual sample weights do not align to fit rows")

    import lightgbm as lgb

    parameters = dict(contract.model_parameters)
    model = lgb.LGBMRegressor(**parameters)
    model_fit_started = time.perf_counter()
    model.fit(x_fit, y_fit, sample_weight=weights)
    model_fit_elapsed = time.perf_counter() - model_fit_started
    prediction_started = time.perf_counter()
    delta_cf_raw = np.asarray(model.predict(x_prediction), dtype=float)
    prediction_elapsed = time.perf_counter() - prediction_started
    if not np.isfinite(delta_cf_raw).all():
        raise ValueError(f"residual {stage} produced non-finite predictions")
    anchor_prediction = pd.to_numeric(
        prediction["anchor_prediction"], errors="raise"
    ).to_numpy(dtype=float)
    corrected_raw = anchor_prediction + contract.capacity_kwh * delta_cf_raw
    corrected = np.clip(corrected_raw, 0.0, contract.capacity_kwh)
    predictions = prediction.loc[:, OOF_KEYS].copy()
    predictions["actual"] = pd.to_numeric(
        prediction["actual"], errors="raise"
    ).to_numpy(dtype=float)
    predictions["anchor_prediction"] = anchor_prediction
    predictions["delta_cf_raw"] = delta_cf_raw
    predictions["corrected_prediction_raw"] = corrected_raw
    predictions["prediction"] = corrected
    predictions["was_clipped"] = corrected != corrected_raw
    metadata: dict[str, object] = {
        "stage": stage,
        "state": contract.stage_states[stage],
        "history_folds": list(contract.stage_history[stage]),
        "prediction_fold": contract.stage_prediction_fold[stage],
        "fit_rows": len(fit),
        "prediction_rows": len(prediction),
        "fit_max_timestamp": fit_max.isoformat(),
        "prediction_min_timestamp": prediction_min.isoformat(),
        "early_stopping": False,
        "n_estimators": int(contract.model_parameters["n_estimators"]),
        "model_fit_elapsed_seconds": model_fit_elapsed,
        "prediction_elapsed_seconds": prediction_elapsed,
        "objective": str(contract.model_parameters["objective"]),
        "model_parameters": dict(contract.model_parameters),
        "weight_policy": dict(contract.weight_policy),
        "weight_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
        "training_row_fingerprint": _canonical_sha256(_frame_key_records(fit)),
        "prediction_row_fingerprint": _canonical_sha256(
            _frame_key_records(prediction)
        ),
        "clipped_rows": int(predictions["was_clipped"].sum()),
    }
    return ResidualStageFit(model=model, predictions=predictions, metadata=metadata)


def validate_survivors(
    survivors_path: Path,
    contract: ResidualContract,
) -> tuple[ResidualCandidate, ...]:
    payload = json.loads(Path(survivors_path).read_text(encoding="utf-8"))
    try:
        selection = payload["phase1a"]["selection"]
        survivors = selection["survivors"]
    except (KeyError, TypeError) as error:
        raise ValueError("residual survivors artifact has invalid schema") from error
    if type(survivors) is not list or survivors != list(contract.external_candidates):
        raise ValueError("residual survivors must exactly match the committed Phase 1A pair")
    if selection.get("selection_fold") != "G3-F1" or selection.get(
        "survivor_cap"
    ) != 2:
        raise ValueError("residual survivors must be frozen from G3-F1 under cap two")
    candidates = [ResidualCandidate(contract.run_ids[0], ())]
    for index, survivor in enumerate(survivors, start=1):
        candidates.append(
            ResidualCandidate(
                contract.run_ids[index], tuple(contract.external_blocks[survivor])
            )
        )
    return tuple(candidates)


def verify_residual_execution_contract(
    root: Path,
    residual_contract_sha256_value: str,
    candidate_catalog_sha256_value: str,
) -> dict[str, str]:
    root = Path(root).resolve()
    contract = load_residual_contract(
        root / "configs" / "gbdt_v8_residual_contract.json"
    )
    from v8_selective_external_rescue import load_v8_candidate_catalog

    catalog = load_v8_candidate_catalog(
        root / "configs" / "gbdt_v8_external_candidate_catalog.json"
    )
    if residual_contract_sha256_value != contract.contract_sha256:
        raise ValueError("residual execution contract hash does not match")
    if candidate_catalog_sha256_value != catalog.catalog_sha256:
        raise ValueError("residual execution candidate catalog hash does not match")
    return {
        "residual_contract_sha256": contract.contract_sha256,
        "candidate_catalog_sha256": catalog.catalog_sha256,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_name(
    candidate: ResidualCandidate,
    contract: ResidualContract,
) -> str | None:
    if not candidate.external_blocks:
        if candidate.run_id != contract.run_ids[0]:
            raise ValueError("base-only residual run_id differs from frozen contract")
        return None
    for index, name in enumerate(contract.external_candidates, start=1):
        if tuple(contract.external_blocks[name]) == candidate.external_blocks:
            if candidate.run_id != contract.run_ids[index]:
                raise ValueError("external residual run_id differs from frozen contract")
            return name
    raise ValueError("residual candidate external blocks are not frozen")


def build_base_feature_bundle(root: Path) -> object:
    from features_gbdt_v2 import build_feature_bundle

    return build_feature_bundle(Path(root) / "open", interpolate=False)


def _external_lineage_delta(
    root: Path,
    candidate_name: str,
    contract: ResidualContract,
) -> pd.DataFrame:
    path = Path(root) / contract.external_lineage_artifacts[candidate_name]
    if not path.is_file():
        raise ValueError(f"missing frozen external lineage artifact: {path}")
    lineage = pd.read_csv(path)
    required = {
        "feature",
        "block_id",
        "source_id",
        "independence_family",
        "source_lineage",
        "dtype",
    }
    missing = sorted(required.difference(lineage.columns))
    if missing:
        raise ValueError(f"frozen external lineage is missing columns: {missing}")
    result = lineage.loc[
        ~lineage["feature"].astype(str).isin(contract.excluded_features)
    ].copy()
    if result.empty or result["feature"].duplicated().any():
        raise ValueError("frozen external physical lineage is empty or duplicated")
    return result.reset_index(drop=True)


def prepare_residual_candidate_frame(
    root: Path,
    base_bundle: object,
    context: pd.DataFrame,
    candidate: ResidualCandidate,
    contract: ResidualContract,
) -> tuple[pd.DataFrame, tuple[str, ...], pd.DataFrame]:
    candidate_name = _candidate_name(candidate, contract)
    if candidate_name is None:
        candidate_bundle = base_bundle
        audit = getattr(candidate_bundle, "audit", {})
        if not isinstance(audit, Mapping):
            raise ValueError("base feature bundle lacks audit metadata")
        # The ordinary bundle has no external lineage; expose the empty G3A
        # lineage contract without copying its large feature matrices.
        from types import SimpleNamespace

        candidate_bundle = SimpleNamespace(
            base=getattr(base_bundle, "base"),
            x_train=getattr(base_bundle, "x_train"),
            x_test=getattr(base_bundle, "x_test"),
            audit={**dict(audit), "g3a_feature_lineage": []},
        )
    else:
        from external_features_gbdt_v6 import load_contract as load_external_contract
        from g3_external_version_a import G3ACandidate, build_g3a_bundle

        external_contract = load_external_contract(
            Path(root) / "configs" / "gbdt_v6_external_data_contract.json"
        )
        candidate_bundle = build_g3a_bundle(
            base_bundle,
            G3ACandidate(
                run_id=candidate.run_id,
                family="lightgbm",
                blocks=candidate.external_blocks,
            ),
            external_contract,
        )

    train = candidate_bundle.x_train[contract.target]
    base = candidate_bundle.base.train_df
    if len(train) != len(base) or "forecast_kst_dtm" not in base:
        raise ValueError("residual ordinary bundle row alignment is invalid")
    missing_native = [
        column for column in contract.native_feature_columns if column not in train
    ]
    if missing_native:
        raise ValueError(f"residual ordinary bundle lacks native features: {missing_native}")

    selected_external: list[str] = []
    for row in _bundle_lineage_rows(candidate_bundle):
        feature = str(row.get("feature", ""))
        if (
            str(row.get("block_id", "")) in candidate.external_blocks
            and feature not in contract.excluded_features
        ):
            selected_external.append(feature)
    if candidate_name is not None:
        expected_external = _external_lineage_delta(root, candidate_name, contract)
        if tuple(selected_external) != tuple(expected_external["feature"].astype(str)):
            raise ValueError(
                "residual external schema delta differs from frozen lineage order"
            )
        observed = pd.DataFrame(_bundle_lineage_rows(candidate_bundle))
        observed = observed.loc[
            observed["feature"].astype(str).isin(selected_external)
        ].reset_index(drop=True)
        for column in (
            "feature",
            "block_id",
            "source_id",
            "independence_family",
            "source_lineage",
            "dtype",
        ):
            if tuple(observed[column].astype(str)) != tuple(
                expected_external[column].astype(str)
            ):
                raise ValueError(
                    f"residual external lineage differs from frozen {column}"
                )

    source_columns = [*contract.native_feature_columns, *selected_external]
    source = train.loc[:, source_columns].copy()
    source.insert(
        0,
        "forecast_kst_dtm",
        pd.to_datetime(base["forecast_kst_dtm"], errors="raise").astype(
            "datetime64[ns]"
        ),
    )
    if source["forecast_kst_dtm"].duplicated().any():
        raise ValueError("residual ordinary bundle has duplicate timestamps")
    if contract.target not in base:
        raise ValueError("residual ordinary bundle lacks G3 labels")
    source["bundle_actual"] = pd.to_numeric(
        base[contract.target], errors="raise"
    ).astype(float)
    frame = context.merge(
        source,
        on="forecast_kst_dtm",
        how="inner",
        sort=False,
        validate="one_to_one",
    )
    if len(frame) != len(context):
        raise ValueError("residual feature/context keys are incomplete")
    if not np.array_equal(
        frame["actual"].to_numpy(dtype=float),
        frame["bundle_actual"].to_numpy(dtype=float),
    ):
        raise ValueError("residual bundle actual differs from aligned OOF actual")
    frame.drop(columns="bundle_actual", inplace=True)
    frame["anchor_prediction"] = (
        frame["anchor_prediction_cf"] * contract.capacity_kwh
    )
    if not np.allclose(
        frame["anchor_prediction"].to_numpy(dtype=float),
        frame["anchor_prediction_cf"].to_numpy(dtype=float)
        * contract.capacity_kwh,
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("residual anchor CF reconstruction failed")

    # Build the narrow residual view so the public schema/lineage functions
    # validate the exact matched prefix plus physical external delta.
    from types import SimpleNamespace

    residual_columns = [
        *contract.native_feature_columns,
        *contract.prediction_context_columns,
        *selected_external,
    ]
    residual_train = frame.loc[:, residual_columns].copy()
    view = SimpleNamespace(
        x_train={contract.target: residual_train},
        x_test={contract.target: residual_train.iloc[0:0].copy()},
        audit=getattr(candidate_bundle, "audit"),
    )
    feature_columns = residual_feature_columns(view, candidate.external_blocks)
    lineage = build_residual_feature_lineage(view, candidate.external_blocks)
    if tuple(lineage["feature"].astype(str)) != feature_columns:
        raise ValueError("residual lineage order does not match feature schema")
    output = frame.loc[
        :,
        [
            *OOF_KEYS,
            "actual",
            "anchor_prediction",
            *feature_columns,
        ],
    ].copy()
    return output, feature_columns, lineage


def residual_input_hashes(
    root: Path,
    contract: ResidualContract,
    survivors_path: Path,
) -> dict[str, str]:
    relative_paths = {
        "residual_contract": "configs/gbdt_v8_residual_contract.json",
        "hard_row_contract": "configs/gbdt_v8_hard_row_contract.json",
        "external_candidate_catalog": "configs/gbdt_v8_external_candidate_catalog.json",
        "external_data_contract": "configs/gbdt_v6_external_data_contract.json",
        "native_feature_schema_reference": NATIVE_SCHEMA_REFERENCE_RELATIVE_PATH,
        **{
            f"prediction_context_{role}": path
            for role, path in contract.prediction_context_artifacts.items()
        },
        **{
            f"external_lineage_{name}": path
            for name, path in contract.external_lineage_artifacts.items()
        },
    }
    result: dict[str, str] = {}
    for label, relative in relative_paths.items():
        path = Path(root) / relative
        if not path.is_file():
            raise ValueError(f"missing residual input artifact: {path}")
        result[label] = _file_sha256(path)
    result["survivors"] = _file_sha256(Path(survivors_path))
    return result


def _json_safe(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def _write_strict_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(
            _json_safe(dict(payload)),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _environment_payload(input_hashes: Mapping[str, str]) -> dict[str, object]:
    from train_gbdt_backbone_v3 import software_versions
    from validation_gbdt_v3 import fold_schema_fingerprint

    return {
        "software_versions": software_versions(),
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "input_hashes": dict(input_hashes),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }


def persist_residual_candidate(
    root: Path,
    candidate: ResidualCandidate,
    feature_columns: tuple[str, ...],
    lineage: pd.DataFrame,
    stage_results: Mapping[str, ResidualStageFit],
    contract: ResidualContract,
    *,
    input_hashes: Mapping[str, str],
) -> dict[str, Path]:
    if not stage_results or not set(stage_results).issubset({"F2", "F3"}):
        raise ValueError("residual artifact must contain F2 and/or F3 stage results")
    if tuple(lineage["feature"].astype(str)) != feature_columns:
        raise ValueError("residual artifact lineage does not match feature order")
    candidate_name = _candidate_name(candidate, contract)
    native_context_count = len(contract.native_feature_columns) + len(
        contract.prediction_context_columns
    )
    feature_schema_records = lineage.loc[
        :,
        ["feature", "dtype", "source_lineage", "block_id", "source_id"],
    ].to_dict(orient="records")
    feature_schema_hash = _canonical_sha256(feature_schema_records)
    native_context_schema_hash = _canonical_sha256(
        feature_schema_records[:native_context_count]
    )
    environment = _environment_payload(input_hashes)
    environment_fingerprint = _canonical_sha256(environment)

    artifact_parent = Path(root) / "reports" / "artifacts"
    artifact_parent.mkdir(parents=True, exist_ok=True)
    final_root = artifact_parent / candidate.run_id
    with tempfile.TemporaryDirectory(
        prefix=f".{candidate.run_id}_", dir=artifact_parent
    ) as temporary_name:
        temporary_root = Path(temporary_name)
        models = temporary_root / "models"
        models.mkdir(parents=True, exist_ok=True)
        stage_metadata: dict[str, object] = {}
        oof_rows: list[pd.DataFrame] = []
        metric_rows: list[dict[str, object]] = []
        from v8_selective_external_rescue import official_metrics_on_aligned_rows

        for stage in (item for item in ("F2", "F3") if item in stage_results):
            result = stage_results[stage]
            if result.model is None:
                raise ValueError(f"residual artifact {stage} lacks a fitted model")
            predictions = result.predictions.copy()
            predictions.insert(0, "run_id", candidate.run_id)
            predictions.insert(1, "stage", stage)
            oof_rows.append(predictions)
            stage_metadata[stage] = dict(result.metadata)
            booster = getattr(result.model, "booster_", None)
            if booster is None:
                raise ValueError(f"residual artifact {stage} is not a fitted LightGBM")
            booster.save_model(str(models / f"{contract.target}_{stage}.txt"))
            corrected_metrics = official_metrics_on_aligned_rows(
                predictions, "prediction"
            )
            anchor_metrics = official_metrics_on_aligned_rows(
                predictions, "anchor_prediction"
            )
            metric_rows.append(
                {
                    "run_id": candidate.run_id,
                    "stage": stage,
                    "fold_id": contract.stage_prediction_fold[stage],
                    "row_count": len(predictions),
                    "anchor_official_score": anchor_metrics["official_score"],
                    "corrected_official_score": corrected_metrics["official_score"],
                    "official_score_delta": corrected_metrics["official_score"]
                    - anchor_metrics["official_score"],
                    "anchor_one_minus_nmae": anchor_metrics[
                        "official_one_minus_nmae"
                    ],
                    "corrected_one_minus_nmae": corrected_metrics[
                        "official_one_minus_nmae"
                    ],
                    "anchor_ficr": anchor_metrics["official_ficr"],
                    "corrected_ficr": corrected_metrics["official_ficr"],
                }
            )

        oof = pd.concat(oof_rows, ignore_index=True).sort_values(
            ["stage", *OOF_KEYS], kind="stable"
        )
        if oof.duplicated(list(OOF_KEYS)).any():
            raise ValueError("residual artifact OOF keys are duplicated")
        oof.to_parquet(temporary_root / "oof_predictions.parquet", index=False)
        pd.DataFrame(metric_rows).to_csv(
            temporary_root / "fold_metrics.csv", index=False
        )
        lineage.to_csv(temporary_root / "feature_lineage.csv", index=False)
        pd.DataFrame({"feature": feature_columns}).to_csv(
            models / "feature_schema.csv", index=False
        )
        f1_status = {
            "stage": "F1",
            "state": contract.f1_state,
            "fit_rows": 0,
            "prediction_rows": 0,
            "promotable": False,
        }
        _write_strict_json(temporary_root / "f1_status.json", f1_status)
        config: dict[str, object] = {
            "version": "gbdt_v8_residual_artifact_v1",
            "run_id": candidate.run_id,
            "target": contract.target,
            "candidate_name": candidate_name or "base_only",
            "external_blocks": list(candidate.external_blocks),
            "contract_sha256": contract.contract_sha256,
            "model_parameters": dict(contract.model_parameters),
            "weight_policy": dict(contract.weight_policy),
            "feature_columns": list(feature_columns),
            "feature_schema_hash": feature_schema_hash,
            "native_context_schema_hash": native_context_schema_hash,
            "external_schema_delta": list(
                feature_columns[native_context_count:]
            ),
            "stage_metadata": stage_metadata,
            "input_hashes": dict(input_hashes),
            "environment": environment,
            "environment_fingerprint": environment_fingerprint,
            "f1_state": contract.f1_state,
            "final_state": contract.final_state,
            "artifact_run_count": 1,
            "fit_count": len(stage_results),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "submission_authorized": False,
        }
        _write_strict_json(temporary_root / "candidate_config.json", config)
        if final_root.exists():
            shutil.rmtree(final_root)
        Path(temporary_root).rename(final_root)

    return {
        "root": final_root,
        "oof": final_root / "oof_predictions.parquet",
        "metrics": final_root / "fold_metrics.csv",
        "config": final_root / "candidate_config.json",
        "lineage": final_root / "feature_lineage.csv",
        "models": final_root / "models",
        "f1_status": final_root / "f1_status.json",
    }


def _write_f1_unavailable(
    root: Path,
    candidate: ResidualCandidate,
    contract: ResidualContract,
) -> dict[str, Path]:
    _candidate_name(candidate, contract)
    artifact_root = Path(root) / "reports" / "artifacts" / candidate.run_id
    artifact_root.mkdir(parents=True, exist_ok=True)
    status = {
        "stage": "F1",
        "state": contract.f1_state,
        "fit_rows": 0,
        "prediction_rows": 0,
        "promotable": False,
    }
    path = artifact_root / "f1_status.json"
    _write_strict_json(path, status)
    return {"root": artifact_root, "stage_status": path}


def train_residual_candidate(
    candidate: ResidualCandidate,
    stage: str,
    root: Path,
) -> dict[str, Path]:
    root = Path(root).resolve()
    contract = load_residual_contract(
        root / "configs" / "gbdt_v8_residual_contract.json"
    )
    if stage == "FINAL":
        raise ValueError(f"FINAL is disabled: {contract.final_state}")
    if stage == "F1":
        return _write_f1_unavailable(root, candidate, contract)
    if stage not in {"F2", "F3"}:
        raise ValueError(f"unknown residual stage: {stage}")
    context = build_prediction_context(root, contract)
    base_bundle = build_base_feature_bundle(root)
    frame, feature_columns, lineage = prepare_residual_candidate_frame(
        root, base_bundle, context, candidate, contract
    )
    result = fit_residual_stage(frame, feature_columns, stage, contract)
    input_hashes = residual_input_hashes(
        root,
        contract,
        root / "reports" / "analysis_runs" / "gbdt_v8_integrity_audit.json",
    )
    input_hashes["consumed_residual_frame_sha256"] = (
        consumed_feature_matrix_sha256(frame, feature_columns)
    )
    return persist_residual_candidate(
        root,
        candidate,
        feature_columns,
        lineage,
        {stage: result},
        contract,
        input_hashes=input_hashes,
    )


def _assert_matched_prefix_parity(
    base_frame: pd.DataFrame,
    candidate_frame: pd.DataFrame,
    contract: ResidualContract,
) -> None:
    key_and_actual = [*OOF_KEYS, "actual", "anchor_prediction"]
    if not base_frame.loc[:, key_and_actual].equals(
        candidate_frame.loc[:, key_and_actual]
    ):
        raise ValueError("matched residual candidate row keys/actual/anchor differ")
    prefix = [
        *contract.native_feature_columns,
        *contract.prediction_context_columns,
    ]
    if tuple(base_frame[prefix].dtypes.astype(str)) != tuple(
        candidate_frame[prefix].dtypes.astype(str)
    ):
        raise ValueError("matched residual native/context dtypes differ")
    left = base_frame[prefix].to_numpy()
    right = candidate_frame[prefix].to_numpy()
    if not np.array_equal(left, right, equal_nan=True):
        raise ValueError("matched residual native/context matrices differ")


def run_residual_batch(
    root: Path,
    survivors_path: Path,
) -> list[dict[str, object]]:
    root = Path(root).resolve()
    survivors_path = Path(survivors_path).resolve()
    contract = load_residual_contract(
        root / "configs" / "gbdt_v8_residual_contract.json"
    )
    candidates = validate_survivors(survivors_path, contract)
    if len(candidates) != contract.artifact_run_budget:
        raise ValueError("residual artifact run count differs from frozen budget")
    batch_started = time.perf_counter()
    context = build_prediction_context(root, contract)
    base_bundle = build_base_feature_bundle(root)
    input_hashes = residual_input_hashes(root, contract, survivors_path)
    rows: list[dict[str, object]] = []
    base_frame: pd.DataFrame | None = None
    fit_count = 0
    for candidate in candidates:
        run_started = time.perf_counter()
        frame, feature_columns, lineage = prepare_residual_candidate_frame(
            root, base_bundle, context, candidate, contract
        )
        candidate_input_hashes = {
            **input_hashes,
            "consumed_residual_frame_sha256": consumed_feature_matrix_sha256(
                frame, feature_columns
            ),
        }
        if base_frame is None:
            base_frame = frame
        else:
            _assert_matched_prefix_parity(base_frame, frame, contract)
        stage_results: dict[str, ResidualStageFit] = {}
        for stage in ("F2", "F3"):
            stage_results[stage] = fit_residual_stage(
                frame, feature_columns, stage, contract
            )
            fit_count += 1
        paths = persist_residual_candidate(
            root,
            candidate,
            feature_columns,
            lineage,
            stage_results,
            contract,
            input_hashes=candidate_input_hashes,
        )
        row: dict[str, object] = {
            "run_id": candidate.run_id,
            "external_blocks": list(candidate.external_blocks),
            "artifact_root": str(paths["root"].relative_to(root)),
            "config_path": str(paths["config"].relative_to(root)),
            "config_sha256": _file_sha256(paths["config"]),
            "oof_path": str(paths["oof"].relative_to(root)),
            "oof_sha256": _file_sha256(paths["oof"]),
            "metrics_path": str(paths["metrics"].relative_to(root)),
            "metrics_sha256": _file_sha256(paths["metrics"]),
            "lineage_path": str(paths["lineage"].relative_to(root)),
            "lineage_sha256": _file_sha256(paths["lineage"]),
            "model_hashes": {
                path.name: _file_sha256(path)
                for path in sorted(paths["models"].glob("*.txt"))
            },
            "fit_count": 2,
            "elapsed_seconds": time.perf_counter() - run_started,
        }
        rows.append(row)
    if fit_count != contract.fit_budget:
        raise ValueError("residual fit count differs from frozen budget")
    manifest = {
        "version": "gbdt_v8_residual_pair_manifest_v1",
        "contract_sha256": contract.contract_sha256,
        "survivors_path": str(survivors_path.relative_to(root)),
        "survivors_sha256": _file_sha256(survivors_path),
        "artifact_run_count": len(rows),
        "fit_count": fit_count,
        "f1_state": contract.f1_state,
        "final_state": contract.final_state,
        "elapsed_seconds": time.perf_counter() - batch_started,
        "runs": rows,
    }
    analysis_root = root / "reports" / "analysis_runs"
    analysis_root.mkdir(parents=True, exist_ok=True)
    manifest_path = analysis_root / "gbdt_v8_residual_pair_manifest.json"
    _write_strict_json(manifest_path, manifest)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the three frozen V8 matched residual artifact runs."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--survivors",
        type=Path,
        default=Path("reports/analysis_runs/gbdt_v8_integrity_audit.json"),
    )
    parser.add_argument("--residual-contract-sha256", required=True)
    parser.add_argument("--candidate-catalog-sha256", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    verify_residual_execution_contract(
        root,
        args.residual_contract_sha256,
        args.candidate_catalog_sha256,
    )
    survivors_path = args.survivors
    if not survivors_path.is_absolute():
        survivors_path = root / survivors_path
    rows = run_residual_batch(root, survivors_path)
    print(
        json.dumps(
            {
                "artifact_run_count": len(rows),
                "fit_count": sum(int(row["fit_count"]) for row in rows),
                "runs": rows,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        flush=True,
    )


__all__ = [
    "EXPECTED_RESIDUAL_CONTRACT_SHA256",
    "ResidualContract",
    "ResidualCandidate",
    "ResidualStageFit",
    "build_prediction_context",
    "build_residual_feature_lineage",
    "consumed_feature_matrix_sha256",
    "fit_residual_stage",
    "load_residual_contract",
    "persist_residual_candidate",
    "prepare_residual_candidate_frame",
    "residual_feature_columns",
    "residual_contract_sha256",
    "run_residual_batch",
    "stage_training_weights",
    "train_residual_candidate",
    "validate_survivors",
    "verify_residual_execution_contract",
]


if __name__ == "__main__":
    main()

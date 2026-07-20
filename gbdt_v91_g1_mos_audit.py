from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from gbdt_v9 import canonical_sha256
from mos_gbdt_v9 import MOS_COLUMNS, predict_outer_mos
from validation_gbdt_v3 import FoldDefinition
from validation_gbdt_v3 import rolling_fold_definitions


TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")


@dataclass(frozen=True)
class MOSSourceAssignment:
    mode: str
    fold_id: str | None


@dataclass(frozen=True)
class G1MOSAuditContract:
    version: str
    consumer_target: str
    consumer_folds: tuple[str, ...]
    mos_columns: tuple[str, ...]
    source_map: Mapping[str, Mapping[str, MOSSourceAssignment]]
    mos_fit_budget: int
    generation_fit_budget: int
    selection_eligible: bool
    state: str
    config_sha256: str


def _exact_keys(payload: Mapping[str, object], expected: set[str], label: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} keys differ from the frozen contract")


def load_g1_mos_audit_contract(path: Path) -> G1MOSAuditContract:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError("G1 MOS audit contract must be an object")
    _exact_keys(
        payload,
        {
            "version",
            "consumer_target",
            "consumer_folds",
            "mos_columns",
            "source_map",
            "budgets",
            "fold_positive_rule",
            "selection_eligible",
            "state",
            "config_sha256",
        },
        "contract",
    )
    if payload["config_sha256"] != canonical_sha256(payload):
        raise ValueError("G1 MOS audit contract hash mismatch")
    _exact_keys(
        payload["budgets"],
        {
            "mos_auxiliary_fits",
            "generation_fits",
            "final_refits",
            "test_predictions",
            "submissions",
        },
        "budget",
    )
    _exact_keys(
        payload["fold_positive_rule"],
        {"official_score_delta_strict_min", "official_ficr_delta_strict_min"},
        "fold positive rule",
    )
    source_payload = payload["source_map"]
    if type(source_payload) is not dict or set(source_payload) != {"G12-F1", "G12-F2"}:
        raise ValueError("source map folds differ from the frozen contract")
    parsed: dict[str, Mapping[str, MOSSourceAssignment]] = {}
    for consumer_fold, assignments in source_payload.items():
        if type(assignments) is not dict or set(assignments) != set(TARGETS):
            raise ValueError("source map target keys differ from the frozen contract")
        target_map: dict[str, MOSSourceAssignment] = {}
        for target, raw in assignments.items():
            if type(raw) is not dict:
                raise ValueError("source assignment must be an object")
            _exact_keys(raw, {"mode", "fold_id"}, "source assignment")
            mode = raw["mode"]
            fold_id = raw["fold_id"]
            if mode not in {"model", "missing"}:
                raise ValueError("source assignment mode is invalid")
            if mode == "model" and not isinstance(fold_id, str):
                raise ValueError("model source assignment requires a fold")
            if mode == "missing" and fold_id is not None:
                raise ValueError("missing source assignment cannot name a fold")
            target_map[str(target)] = MOSSourceAssignment(str(mode), fold_id)
        parsed[str(consumer_fold)] = MappingProxyType(target_map)
    if parsed["G12-F1"]["kpx_group_3"] != MOSSourceAssignment("missing", None):
        raise ValueError("G1 F1 G3 MOS must remain unavailable")
    if parsed["G12-F2"]["kpx_group_3"] != MOSSourceAssignment("model", "G3-F1"):
        raise ValueError("G1 F2 G3 MOS must use G3-F1")
    budgets = payload["budgets"]
    if budgets != {
        "mos_auxiliary_fits": 20,
        "generation_fits": 2,
        "final_refits": 0,
        "test_predictions": 0,
        "submissions": 0,
    }:
        raise ValueError("G1 MOS audit budgets differ from 20+2 diagnostic fits")
    if (
        payload["version"] != "gbdt_v91_g1_mos_audit_contract_v1"
        or payload["consumer_target"] != "kpx_group_1"
        or payload["consumer_folds"] != ["G12-F1", "G12-F2"]
        or tuple(payload["mos_columns"]) != MOS_COLUMNS
        or payload["fold_positive_rule"]
        != {
            "official_score_delta_strict_min": 0.0,
            "official_ficr_delta_strict_min": 0.0,
        }
        or payload["selection_eligible"] is not False
        or payload["state"] != "DIAGNOSTIC_ONLY"
    ):
        raise ValueError("G1 MOS audit frozen fields differ")
    return G1MOSAuditContract(
        version=str(payload["version"]),
        consumer_target=str(payload["consumer_target"]),
        consumer_folds=tuple(map(str, payload["consumer_folds"])),
        mos_columns=tuple(map(str, payload["mos_columns"])),
        source_map=MappingProxyType(parsed),
        mos_fit_budget=int(budgets["mos_auxiliary_fits"]),
        generation_fit_budget=int(budgets["generation_fits"]),
        selection_eligible=bool(payload["selection_eligible"]),
        state=str(payload["state"]),
        config_sha256=str(payload["config_sha256"]),
    )


def source_assignments(
    contract: G1MOSAuditContract, consumer_fold: str
) -> Mapping[str, MOSSourceAssignment]:
    if not isinstance(contract, G1MOSAuditContract):
        raise TypeError("contract must be a G1MOSAuditContract")
    try:
        return contract.source_map[str(consumer_fold)]
    except KeyError as error:
        raise ValueError(f"unsupported G1 consumer fold: {consumer_fold}") from error


def planned_fit_requests(contract: G1MOSAuditContract) -> dict[str, Any]:
    if not isinstance(contract, G1MOSAuditContract):
        raise TypeError("contract must be a G1MOSAuditContract")
    artifacts = [
        {
            "consumer_fold": consumer_fold,
            "target": target,
            "fold_id": assignment.fold_id,
        }
        for consumer_fold in contract.consumer_folds
        for target, assignment in source_assignments(contract, consumer_fold).items()
        if assignment.mode == "model"
    ]
    fit_counts = {
        "mos_auxiliary": 4 * len(artifacts),
        "generation": len(contract.consumer_folds),
    }
    if fit_counts != {
        "mos_auxiliary": contract.mos_fit_budget,
        "generation": contract.generation_fit_budget,
    }:
        raise ValueError("planned fits differ from the frozen diagnostic budget")
    return {
        "fit_counts": fit_counts,
        "consumer_folds": list(contract.consumer_folds),
        "g3_source_folds": {
            fold: source_assignments(contract, fold)["kpx_group_3"].fold_id
            for fold in contract.consumer_folds
        },
        "mos_artifacts": artifacts,
    }


def _mos_pair(target: str) -> tuple[str, str]:
    if target not in TARGETS:
        raise ValueError(f"unknown MOS source target: {target}")
    return (
        f"mos_{target}_wind_speed_pred",
        f"mos_{target}_wind_speed_missing",
    )


def _artifact_inputs(bundle: Any, artifact: Any) -> pd.DataFrame:
    keys = bundle.base.train_df.loc[:, ["forecast_kst_dtm"]].copy(deep=True)
    matrix = bundle.x_train[artifact.target]
    if len(keys) != len(matrix) or not keys.index.equals(matrix.index):
        raise ValueError("MOS audit bundle key/index parity mismatch")
    columns = tuple(map(str, artifact.feature_columns))
    if not columns or not set(columns).issubset(matrix.columns):
        raise ValueError("MOS audit bundle lacks source artifact features")
    keys["forecast_kst_dtm"] = pd.to_datetime(
        keys["forecast_kst_dtm"], errors="raise"
    )
    if keys["forecast_kst_dtm"].duplicated().any():
        raise ValueError("MOS audit bundle contains duplicate timestamps")
    return pd.concat([keys, matrix.loc[:, list(columns)].copy(deep=True)], axis=1)


def align_mos_pair_for_consumer(
    bundle: Any,
    artifact: Any,
    consumer_fold: FoldDefinition,
    *,
    predict_fn: Callable[[Any, pd.DataFrame], pd.DataFrame] = predict_outer_mos,
) -> pd.DataFrame:
    if not isinstance(consumer_fold, FoldDefinition) or consumer_fold.target != "kpx_group_1":
        raise ValueError("MOS audit consumer must be a frozen G1 fold")
    if artifact.outer_fold.train_end > consumer_fold.valid_start:
        raise ValueError("MOS source history extends beyond consumer validation start")
    inputs = _artifact_inputs(bundle, artifact)
    timestamps = pd.to_datetime(inputs["forecast_kst_dtm"], errors="raise")
    pred_column, missing_column = _mos_pair(str(artifact.target))
    pair = pd.DataFrame(
        {
            pred_column: np.full(len(inputs), np.nan, dtype=float),
            missing_column: np.ones(len(inputs), dtype=float),
        },
        index=inputs.index,
    )
    safe = artifact.train_predictions.copy(deep=True)
    safe["forecast_kst_dtm"] = pd.to_datetime(
        safe["forecast_kst_dtm"], errors="raise"
    )
    if safe["forecast_kst_dtm"].duplicated().any():
        raise ValueError("MOS artifact train predictions contain duplicate timestamps")
    safe = safe.loc[
        safe["forecast_kst_dtm"].lt(consumer_fold.valid_start),
        ["forecast_kst_dtm", pred_column, missing_column],
    ].set_index("forecast_kst_dtm")
    keyed = pd.Index(timestamps)
    matched = keyed.isin(safe.index) & timestamps.lt(consumer_fold.valid_start)
    if matched.any():
        pair.loc[matched, [pred_column, missing_column]] = safe.loc[
            keyed[matched], [pred_column, missing_column]
        ].to_numpy()
    outer_mask = timestamps.ge(consumer_fold.valid_start) & timestamps.lt(
        consumer_fold.valid_end
    )
    if outer_mask.any():
        outer = predict_fn(artifact, inputs.loc[outer_mask])
        if list(outer.loc[:, [pred_column, missing_column]].columns) != [
            pred_column,
            missing_column,
        ]:
            raise ValueError("MOS outer prediction columns differ from the contract")
        pair.loc[outer_mask, [pred_column, missing_column]] = outer.loc[
            :, [pred_column, missing_column]
        ].to_numpy()
    return pair.astype(float)


def build_g1_mos_matrix(
    bundle: Any,
    artifacts: Mapping[str, Any],
    consumer_fold: FoldDefinition,
    contract: G1MOSAuditContract,
    *,
    predict_fn: Callable[[Any, pd.DataFrame], pd.DataFrame] = predict_outer_mos,
) -> pd.DataFrame:
    if consumer_fold.fold_id not in contract.consumer_folds:
        raise ValueError("consumer fold is outside the G1 MOS audit contract")
    assignments = source_assignments(contract, consumer_fold.fold_id)
    required_models = {
        target for target, assignment in assignments.items() if assignment.mode == "model"
    }
    if set(artifacts) != required_models:
        raise ValueError("MOS artifacts differ from the frozen consumer source map")
    index = bundle.base.train_df.index
    pairs: list[pd.DataFrame] = []
    for target in TARGETS:
        assignment = assignments[target]
        pred_column, missing_column = _mos_pair(target)
        if assignment.mode == "missing":
            pair = pd.DataFrame(
                {
                    pred_column: np.full(len(index), np.nan, dtype=float),
                    missing_column: np.ones(len(index), dtype=float),
                },
                index=index,
            )
        else:
            artifact = artifacts[target]
            if (
                artifact.target != target
                or artifact.outer_fold.fold_id != assignment.fold_id
            ):
                raise ValueError("MOS artifact differs from its frozen source assignment")
            pair = align_mos_pair_for_consumer(
                bundle,
                artifact,
                consumer_fold,
                predict_fn=predict_fn,
            )
        pairs.append(pair)
    result = pd.concat(pairs, axis=1).loc[:, list(contract.mos_columns)]
    if list(result.columns) != list(MOS_COLUMNS) or not result.index.equals(index):
        raise ValueError("G1 MOS audit matrix differs from the canonical six-column schema")
    return result.astype(float)


def _find_fold(fold_id: str, target: str) -> FoldDefinition:
    matches = [
        fold
        for fold in rolling_fold_definitions()
        if fold.fold_id == fold_id and fold.target == target
    ]
    if len(matches) != 1:
        raise ValueError(f"missing frozen fold {fold_id}/{target}")
    return matches[0]


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run_g1_mos_fold_audit(
    *,
    data_root: Path,
    contract_path: Path,
    output_root: Path,
    seed: int = 42,
) -> dict[str, Any]:
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"G1 MOS audit output already exists: {output_root}")
    contract = load_g1_mos_audit_contract(contract_path)
    plan = planned_fit_requests(contract)
    data_root = Path(data_root).resolve()
    staging = output_root.with_name(f".{output_root.name}.{os.getpid()}.tmp")
    if staging.exists():
        raise FileExistsError(f"G1 MOS audit staging already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        from analyze_gbdt_monthly_residual_diagnostics_v4 import (
            _load_scada_hourly_wind,
        )
        from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, build_feature_bundle
        from features_gbdt_v9 import (
            build_v9_bundle,
            materialize_v9_candidate_target_schema,
        )
        from gbdt_v9 import load_v9_mos_contract
        from mos_gbdt_v9 import (
            _cli_source_frame,
            build_mos_training_rows,
            fit_prequential_mos,
            write_mos_artifact,
        )
        import train_gbdt_v9 as trainer

        gate = trainer._load_training_gate(data_root)
        parent_candidate = gate.catalog.by_id("C5")
        native_schema = {
            target: materialize_v9_candidate_target_schema(
                gate.final_schema, "C0", target
            )
            for target in TARGET_COLS
        }
        native = trainer._prepare_native_v9_bundle(
            build_feature_bundle(data_root / "open"), native_schema
        )
        parent_bundle = build_v9_bundle(
            native,
            parent_candidate,
            trainer._load_external_source_frames(data_root),
            gate.source_manifest,
        )
        scada = _load_scada_hourly_wind(data_root / "open/train")
        mos_contract = load_v9_mos_contract(
            data_root / "configs/gbdt_v9_mos_contract.json"
        )
        if tuple(mos_contract.columns) != contract.mos_columns:
            raise ValueError("diagnostic MOS columns differ from canonical C6")
        labels = parent_bundle.base.train_df.loc[
            :, ["forecast_kst_dtm", *TARGET_COLS]
        ].copy()
        labels["forecast_kst_dtm"] = pd.to_datetime(
            labels["forecast_kst_dtm"], errors="raise"
        )
        generation_records: list[dict[str, Any]] = []
        mos_records: list[dict[str, Any]] = []
        actual_mos_fits = 0
        for consumer_fold_id in contract.consumer_folds:
            consumer_fold = _find_fold(consumer_fold_id, contract.consumer_target)
            assignments = source_assignments(contract, consumer_fold_id)
            artifacts: dict[str, Any] = {}
            for source_target, assignment in assignments.items():
                if assignment.mode == "missing":
                    continue
                source_fold = _find_fold(str(assignment.fold_id), source_target)
                source_labels = scada.loc[
                    scada["target"].eq(source_target),
                    ["forecast_kst_dtm", "scada_wind_speed"],
                ].rename(columns={"scada_wind_speed": source_target})
                rows = build_mos_training_rows(
                    _cli_source_frame(parent_bundle, source_target, "C5"),
                    source_labels,
                    source_fold,
                    mos_contract,
                )
                artifact = fit_prequential_mos(rows, source_target, mos_contract)
                directory = (
                    staging
                    / "mos_artifacts"
                    / consumer_fold_id
                    / source_target
                )
                write_mos_artifact(artifact, directory)
                artifacts[source_target] = artifact
                actual_mos_fits += int(artifact.fit_count)
                mos_records.append(
                    {
                        "consumer_fold": consumer_fold_id,
                        "target": source_target,
                        "source_fold": source_fold.fold_id,
                        "fit_count": int(artifact.fit_count),
                        "artifact_sha256": artifact.artifact_sha256,
                        "train_end": source_fold.train_end.isoformat(),
                        "consumer_valid_start": consumer_fold.valid_start.isoformat(),
                    }
                )
            mos_matrix = build_g1_mos_matrix(
                parent_bundle,
                artifacts,
                consumer_fold,
                contract,
            )
            parent_features = parent_bundle.x_train[contract.consumer_target]
            if set(contract.mos_columns).intersection(parent_features.columns):
                raise ValueError("C5 parent already contains MOS audit columns")
            augmented = pd.concat([parent_features, mos_matrix], axis=1)
            surface = gate.catalog.by_id("C0")
            train_mask, valid_mask = trainer.fit_row_masks(
                labels,
                consumer_fold,
                contract.consumer_target,
                surface,
            )
            selected_columns = list(augmented.columns)
            x_fit = trainer.coerce_numeric_frame(
                augmented.loc[train_mask, selected_columns]
            )
            x_valid = trainer.coerce_numeric_frame(
                augmented.loc[valid_mask, selected_columns]
            )
            y_fit = pd.to_numeric(
                labels.loc[train_mask, contract.consumer_target], errors="raise"
            )
            y_valid = pd.to_numeric(
                labels.loc[valid_mask, contract.consumer_target], errors="raise"
            )
            spec = trainer._v9_direct_lgb_spec("C6", seed=seed)
            fit_weights, valid_weights, normalization = trainer.fit_fold_weights(
                y_fit, y_valid, contract.consumer_target, spec.policy
            )
            model = trainer.fit_v9_weighted_model(
                spec=spec,
                target=contract.consumer_target,
                x_fit=x_fit,
                y_fit=y_fit / CAPACITY_KWH[contract.consumer_target],
                x_valid=x_valid,
                y_valid=y_valid / CAPACITY_KWH[contract.consumer_target],
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=np.asarray(fit_weights, dtype=float),
                sample_weight_valid=np.asarray(valid_weights, dtype=float),
            )
            prediction = trainer.clip_kwh(
                np.asarray(model.predict(x_valid), dtype=float)
                * CAPACITY_KWH[contract.consumer_target],
                contract.consumer_target,
                spec.clip_policy,
            )
            prediction_frame = pd.DataFrame(
                {
                    "target": contract.consumer_target,
                    "fold_id": consumer_fold.fold_id,
                    "forecast_kst_dtm": labels.loc[
                        valid_mask, "forecast_kst_dtm"
                    ].to_numpy(),
                    "actual": y_valid.to_numpy(dtype=float),
                    "prediction": prediction,
                    "capacity": float(CAPACITY_KWH[contract.consumer_target]),
                }
            )
            prediction_dir = staging / "predictions" / consumer_fold.fold_id
            prediction_dir.mkdir(parents=True, exist_ok=True)
            prediction_path = prediction_dir / "prediction.parquet"
            prediction_frame.to_parquet(prediction_path, index=False)
            model_dir = staging / "models" / consumer_fold.fold_id
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / "model.txt"
            getattr(model, "booster_", model).save_model(str(model_path))
            schema_path = model_dir / "feature_schema.csv"
            pd.DataFrame(
                {
                    "feature": selected_columns,
                    "dtype": augmented.dtypes.astype(str).tolist(),
                }
            ).to_csv(schema_path, index=False)
            generation_records.append(
                {
                    "consumer_fold": consumer_fold.fold_id,
                    "target": contract.consumer_target,
                    "fit_count": 1,
                    "fit_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "feature_count": len(selected_columns),
                    "normalization": float(normalization),
                    "prediction_path": prediction_path.relative_to(staging).as_posix(),
                    "prediction_sha256": _file_sha256(prediction_path),
                    "model_path": model_path.relative_to(staging).as_posix(),
                    "model_sha256": _file_sha256(model_path),
                    "schema_path": schema_path.relative_to(staging).as_posix(),
                    "schema_sha256": _file_sha256(schema_path),
                }
            )
        fit_counts = {
            "mos_auxiliary": actual_mos_fits,
            "generation": len(generation_records),
        }
        if fit_counts != plan["fit_counts"]:
            raise ValueError("executed fits differ from the frozen 20+2 budget")
        ledger: dict[str, Any] = {
            "version": "gbdt_v91_g1_mos_fold_audit_ledger_v1",
            "contract_sha256": contract.config_sha256,
            "state": "DIAGNOSTIC_ONLY",
            "selection_eligible": False,
            "data_root": str(data_root),
            "fit_counts": fit_counts,
            "consumer_folds": list(contract.consumer_folds),
            "g3_source_folds": plan["g3_source_folds"],
            "mos_artifacts": mos_records,
            "generation_artifacts": generation_records,
            "final_refits": 0,
            "test_predictions": 0,
            "submissions": 0,
        }
        ledger["config_sha256"] = canonical_sha256(ledger)
        _atomic_json(staging / "diagnostic_ledger.json", ledger)
        output_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, output_root)
        return ledger
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Run G1 fold-safe MOS audit")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_g1_mos_fold_audit(
        data_root=args.data_root,
        contract_path=args.contract,
        output_root=args.output_root,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

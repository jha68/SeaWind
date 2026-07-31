from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_evaluation import (
    compose_tabm_base_policy,
    evaluate_tabm_confirmation,
    evaluate_tabm_f1,
)


def _kst(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize("Asia/Seoul")
    return timestamps.dt.tz_convert("Asia/Seoul")


def _write_parquet_immutable(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        pd.testing.assert_frame_equal(
            pd.read_parquet(path),
            frame,
            check_dtype=True,
            check_like=False,
        )
        return
    frame.to_parquet(path, index=False)


def _evaluation_access(
    parent: pd.DataFrame, data_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    context = parent.loc[:, key].copy()
    context["capacity"] = context["target"].map(CAPACITY_KWH).astype(float)
    if context["capacity"].isna().any():
        raise ValueError("parent contains unknown target capacity")
    source = pd.read_csv(
        Path(data_root) / "train" / "train_labels.csv",
        encoding="utf-8-sig",
    ).rename(columns={"kst_dtm": "forecast_kst_dtm"})
    source["forecast_kst_dtm"] = _kst(source["forecast_kst_dtm"])
    label_parts = []
    for target in sorted(parent["target"].astype(str).unique()):
        if target not in source:
            raise ValueError(f"evaluation source lacks target: {target}")
        selected = source.loc[
            :, ["forecast_kst_dtm", target]
        ].rename(columns={target: "actual"})
        selected["target"] = target
        label_parts.append(selected)
    labels = pd.concat(label_parts, ignore_index=True)
    restricted = context.loc[:, key].merge(
        labels,
        on=["target", "forecast_kst_dtm"],
        how="left",
        validate="many_to_one",
    )
    if restricted["actual"].isna().any():
        raise ValueError("restricted evaluation label coverage is incomplete")
    capacity = context["capacity"].to_numpy(dtype=float)
    actual = restricted["actual"].to_numpy(dtype=float)
    restricted["is_official"] = actual >= 0.10 * capacity
    return context, restricted


def evaluate_f1(
    *,
    cycle_root: Path,
    config_path: Path,
    calibration_path: Path,
    data_root: Path,
) -> dict[str, object]:
    cycle_root = Path(cycle_root)
    sealed_batch_path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_005_f1_sealed.json"
    )
    batch = json.loads(sealed_batch_path.read_text(encoding="utf-8"))
    if (
        batch.get("stage_id") != "F1"
        or batch.get("batch_status") != "BATCH_SEALED"
        or len(batch.get("produced_artifact_ids", ())) != 2
    ):
        raise RuntimeError("F1 metrics require the complete sealed batch")
    calibration = json.loads(
        Path(calibration_path).read_text(encoding="utf-8")
    )
    if calibration.get("sealed") is not True:
        raise ValueError("F1 evaluator requires sealed gate calibration")
    config = load_tabm_base_config(config_path)
    parent_path = cycle_root / "predictions" / "sealed" / "parent_f1.parquet"
    candidate_path = (
        cycle_root / "predictions" / "sealed" / "tabm_f1_seed42.parquet"
    )
    parent_source = pd.read_parquet(parent_path)
    candidate_source = pd.read_parquet(candidate_path)
    context, restricted = _evaluation_access(parent_source, data_root)
    context_path = (
        cycle_root
        / "inference_context"
        / "authorized"
        / "tabm_f1_portfolio_context.parquet"
    )
    restricted_path = (
        cycle_root
        / "evaluation_labels"
        / "restricted"
        / "tabm_f1_portfolio_labels.parquet"
    )
    _write_parquet_immutable(context, context_path)
    _write_parquet_immutable(restricted, restricted_path)
    parent, candidate = compose_tabm_base_policy(
        parent_source,
        candidate_source,
        context,
        primary_target=config.target_scope[0],
    )
    parent_core_path = (
        cycle_root / "predictions" / "sealed" / "parent_f1_core.parquet"
    )
    candidate_policy_path = (
        cycle_root
        / "predictions"
        / "sealed"
        / "tabm_f1_full_policy.parquet"
    )
    _write_parquet_immutable(parent, parent_core_path)
    _write_parquet_immutable(candidate, candidate_policy_path)
    report, diagnostics = evaluate_tabm_f1(
        parent,
        candidate,
        context,
        restricted,
        screen_complete_days=config.screen_complete_days,
        calibration=SimpleNamespace(**calibration),
        diagnostic_graft_weights=config.diagnostic_graft_weights,
        primary_target=config.target_scope[0],
    )
    diagnostic_root = cycle_root / "diagnostics" / "tabm_f1"
    diagnostic_paths = {}
    for role, frame in diagnostics.items():
        path = diagnostic_root / f"{role}.parquet"
        _write_parquet_immutable(frame, path)
        diagnostic_paths[role] = path
    selection_unsigned = {
        "cycle_id": "cycle_005",
        "hypothesis_id": config.hypothesis_id,
        "lineage_id": config.lineage_id,
        "candidate_policy_id": "P1_tabm_base_8f30444b9343",
        "status": report["selection"]["status"],
        "target_scope": (
            list(config.target_scope)
            if report["selection"]["status"] == "SURVIVOR_FROZEN"
            else []
        ),
        "config_sha256": file_sha256(config_path),
        "f1_batch_sha256": file_sha256(sealed_batch_path),
        "candidate_prediction_sha256": file_sha256(candidate_path),
        "feature_schema_hash": (
            "6582e76be4e26329459c64b87b28c9b28af3c3946fbe967628ab049907644d85"
        ),
        "architecture": {
            "k": config.k,
            "n_blocks": config.n_blocks,
            "d_block": config.d_block,
            "dropout": config.dropout,
        },
        "seed_contract": config.seed_aggregation_contract,
        "stage1_metric_source": "G1_F1_ONLY",
        "diagnostic_grafts_selection_eligible": False,
    }
    selection = {
        **selection_unsigned,
        "frozen_policy_hash": hashlib.sha256(
            canonical_json_bytes(selection_unsigned)
        ).hexdigest(),
    }
    selection_path = (
        cycle_root / "contracts" / "tabm_f1_selection_contract.json"
    )
    atomic_write_json(selection_path, selection)
    report["artifact_hashes"] = {
        "sealed_batch": file_sha256(sealed_batch_path),
        "parent_component": file_sha256(parent_path),
        "candidate_component": file_sha256(candidate_path),
        "parent_full_policy": file_sha256(parent_core_path),
        "candidate_full_policy": file_sha256(candidate_policy_path),
        "authorized_context": file_sha256(context_path),
        "restricted_labels": file_sha256(restricted_path),
        "selection_contract": file_sha256(selection_path),
        **{
            f"diagnostic_{role}": file_sha256(path)
            for role, path in diagnostic_paths.items()
        },
    }
    metric_path = (
        cycle_root
        / "metrics"
        / "released"
        / "tabm_f1_discovery.json"
    )
    atomic_write_json(metric_path, report)
    released = {
        **batch,
        "batch_status": "METRICS_RELEASED",
        "metrics_released_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "metrics_hash": file_sha256(metric_path),
    }
    released["batch_release_hash"] = hashlib.sha256(
        canonical_json_bytes(released)
    ).hexdigest()
    atomic_write_json(
        sealed_batch_path.with_name("cycle_005_f1_released.json"),
        released,
    )
    return report


def evaluate_confirmation(
    *,
    cycle_root: Path,
    config_path: Path,
    data_root: Path,
    stage_id: str,
) -> dict[str, object]:
    stage_id = stage_id.upper()
    if stage_id not in {"F2", "F3"}:
        raise ValueError("confirmation stage must be F2 or F3")
    cycle_root = Path(cycle_root)
    stage_lower = stage_id.lower()
    sealed_batch_path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / f"cycle_005_{stage_lower}_sealed.json"
    )
    batch = json.loads(sealed_batch_path.read_text(encoding="utf-8"))
    if (
        batch.get("stage_id") != stage_id
        or batch.get("batch_status") != "BATCH_SEALED"
        or len(batch.get("produced_artifact_ids", ())) != 2
    ):
        raise RuntimeError(
            f"{stage_id} metrics require the complete sealed batch"
        )
    config = load_tabm_base_config(config_path)
    parent_path = (
        cycle_root
        / "predictions"
        / "sealed"
        / f"parent_{stage_lower}.parquet"
    )
    candidate_path = (
        cycle_root
        / "predictions"
        / "sealed"
        / f"tabm_{stage_lower}_seed42.parquet"
    )
    parent_source = pd.read_parquet(parent_path)
    candidate_source = pd.read_parquet(candidate_path)
    context, restricted = _evaluation_access(parent_source, data_root)
    context_path = (
        cycle_root
        / "inference_context"
        / "authorized"
        / f"tabm_{stage_lower}_portfolio_context.parquet"
    )
    restricted_path = (
        cycle_root
        / "evaluation_labels"
        / "restricted"
        / f"tabm_{stage_lower}_portfolio_labels.parquet"
    )
    _write_parquet_immutable(context, context_path)
    _write_parquet_immutable(restricted, restricted_path)
    parent, candidate = compose_tabm_base_policy(
        parent_source,
        candidate_source,
        context,
        primary_target=config.target_scope[0],
    )
    parent_core_path = (
        cycle_root
        / "predictions"
        / "sealed"
        / f"parent_{stage_lower}_core.parquet"
    )
    candidate_policy_path = (
        cycle_root
        / "predictions"
        / "sealed"
        / f"tabm_{stage_lower}_full_policy.parquet"
    )
    _write_parquet_immutable(parent, parent_core_path)
    _write_parquet_immutable(candidate, candidate_policy_path)
    report, diagnostics = evaluate_tabm_confirmation(
        parent,
        candidate,
        context,
        restricted,
        stage_id=stage_id,
        primary_target=config.target_scope[0],
    )
    diagnostic_root = (
        cycle_root / "diagnostics" / f"tabm_{stage_lower}"
    )
    diagnostic_paths = {}
    for role, frame in diagnostics.items():
        path = diagnostic_root / f"{role}.parquet"
        _write_parquet_immutable(frame, path)
        diagnostic_paths[role] = path
    report["artifact_hashes"] = {
        "sealed_batch": file_sha256(sealed_batch_path),
        "parent_component": file_sha256(parent_path),
        "candidate_component": file_sha256(candidate_path),
        "parent_full_policy": file_sha256(parent_core_path),
        "candidate_full_policy": file_sha256(candidate_policy_path),
        "authorized_context": file_sha256(context_path),
        "restricted_labels": file_sha256(restricted_path),
        **{
            f"diagnostic_{role}": file_sha256(path)
            for role, path in diagnostic_paths.items()
        },
    }
    metric_path = (
        cycle_root
        / "metrics"
        / "released"
        / f"tabm_{stage_lower}_confirmation.json"
    )
    atomic_write_json(metric_path, report)
    released = {
        **batch,
        "batch_status": "METRICS_RELEASED",
        "metrics_released_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "metrics_hash": file_sha256(metric_path),
    }
    released["batch_release_hash"] = hashlib.sha256(
        canonical_json_bytes(released)
    ).hexdigest()
    atomic_write_json(
        sealed_batch_path.with_name(
            f"cycle_005_{stage_lower}_released.json"
        ),
        released,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Release evaluator-only Cycle 5 TabM stage metrics."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("F1", "F2", "F3"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "F1":
        result = evaluate_f1(
            cycle_root=args.cycle_root,
            config_path=args.config,
            calibration_path=args.gate_calibration,
            data_root=args.data_root,
        )
    else:
        result = evaluate_confirmation(
            cycle_root=args.cycle_root,
            config_path=args.config,
            data_root=args.data_root,
            stage_id=args.stage,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from gbdt_v9 import V9Contract, canonical_sha256, load_v9_contract
from metrics_gbdt_v5 import summarize_official_metrics
from train_gbdt_v9 import CandidateArtifact, train_v9_candidate
from validation_gbdt_v3 import fold_schema_fingerprint


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
OOF_KEYS = ("target", "fold_id", FORECAST_TIME_COLUMN)
SURFACE_RUN_IDS = {
    "C0": "v9_lgb_native_replay",
    "C1": "v9_lgb_official_only_control",
}
REPLAY_LIMITS = {
    "correlation_min": 0.999,
    "score_abs_delta_max": 0.0005,
    "mean_absolute_delta_capacity_max": 0.001,
    "p99_absolute_delta_capacity_max": 0.005,
    "max_absolute_delta_capacity_max": 0.02,
    "volume_abs_shift_max": 0.005,
}


def _normalize_oof(
    frame: pd.DataFrame,
    label: str,
    *,
    require_f1: bool,
) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    required = {*OOF_KEYS, "actual", "prediction"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing OOF columns: {missing}")
    normalized = frame.copy()
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    )
    if normalized.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label} contains duplicate canonical OOF keys")
    if require_f1 and not normalized["fold_id"].astype(str).str.endswith("-F1").all():
        raise ValueError(f"{label} surface rows must contain only F1 folds")
    for column in ("actual", "prediction"):
        values = pd.to_numeric(normalized[column], errors="coerce").to_numpy(
            dtype=float
        )
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contains non-finite {column}")
        normalized[column] = values
    expected_capacity = normalized["target"].map(CAPACITY_KWH)
    if expected_capacity.isna().any():
        raise ValueError(f"{label} contains an unknown target")
    if "capacity" in normalized:
        capacity = pd.to_numeric(normalized["capacity"], errors="coerce")
        if not np.array_equal(
            capacity.to_numpy(dtype=float), expected_capacity.to_numpy(dtype=float)
        ):
            raise ValueError(f"{label} capacity differs from the frozen target capacity")
    normalized["capacity"] = expected_capacity.astype(float)
    if (
        normalized["prediction"].lt(0.0)
        | normalized["prediction"].gt(normalized["capacity"])
    ).any():
        raise ValueError(f"{label} prediction violates the capacity clip")
    normalized.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    normalized.reset_index(drop=True, inplace=True)
    return normalized


def _same_keys(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    return left.loc[:, OOF_KEYS].equals(right.loc[:, OOF_KEYS])


def _replay_failure(reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "version": "gbdt_v9_replay_parity_v1",
        "status": "FAIL",
        "compatibility_status": "FAIL",
        "classification": "NATIVE_REPLAY_FAILED",
        "exact_deterministic_status": "NOT_EVALUATED",
        "exact_thresholds": None,
        "closure_state": "CLOSED_NATIVE_REPLAY_FAILED",
        "failure_reason": reason,
        "metrics": extra.get("metrics", {}),
        "gates": extra.get("gates", {}),
    }


def _fold_schema_contract(config: Mapping[str, Any]) -> tuple[Any, Any]:
    return (
        config.get("fold_schema_version", config.get("fold_schema")),
        config.get("fold_schema_fingerprint"),
    )


def _native_hash_contract(config: Mapping[str, Any]) -> Any:
    return config.get("native_feature_hashes", config.get("feature_schema_hashes"))


def replay_parity(
    anchor_oof: pd.DataFrame,
    replay_oof: pd.DataFrame,
    anchor_config: Mapping[str, Any],
    replay_config: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(anchor_config, Mapping) or not isinstance(
        replay_config, Mapping
    ):
        raise TypeError("replay configs must be mappings")
    try:
        anchor = _normalize_oof(anchor_oof, "anchor replay", require_f1=False)
        replay = _normalize_oof(replay_oof, "V9 replay", require_f1=False)
    except (TypeError, ValueError) as error:
        return _replay_failure(str(error))
    if not _same_keys(anchor, replay):
        return _replay_failure("replay canonical OOF key parity failed")
    if not np.array_equal(
        anchor["actual"].to_numpy(dtype=float),
        replay["actual"].to_numpy(dtype=float),
    ):
        return _replay_failure("replay exact actual parity failed")
    if _fold_schema_contract(anchor_config) != _fold_schema_contract(replay_config):
        return _replay_failure("replay fold schema parity failed")
    if _native_hash_contract(anchor_config) != _native_hash_contract(replay_config):
        return _replay_failure("replay native feature hash parity failed")

    anchor_prediction = anchor["prediction"].to_numpy(dtype=float)
    replay_prediction = replay["prediction"].to_numpy(dtype=float)
    delta_kwh = replay_prediction - anchor_prediction
    absolute_capacity_delta = np.abs(delta_kwh) / anchor["capacity"].to_numpy(
        dtype=float
    )
    if np.array_equal(anchor_prediction, replay_prediction):
        correlation = 1.0
    else:
        correlation = float(np.corrcoef(anchor_prediction, replay_prediction)[0, 1])
    anchor_metrics = summarize_official_metrics(anchor)
    replay_metrics = summarize_official_metrics(replay)
    anchor_volume = float(anchor_prediction.sum())
    volume_shift = (
        float(replay_prediction.sum() / anchor_volume - 1.0)
        if anchor_volume != 0.0
        else float("inf")
    )
    metrics = {
        "correlation": correlation,
        "score_abs_delta": abs(
            float(replay_metrics["official_score"])
            - float(anchor_metrics["official_score"])
        ),
        "mean_absolute_delta_capacity": float(absolute_capacity_delta.mean()),
        "p99_absolute_delta_capacity": float(
            np.quantile(absolute_capacity_delta, 0.99)
        ),
        "max_absolute_delta_capacity": float(
            absolute_capacity_delta.max(initial=0.0)
        ),
        "volume_abs_shift": abs(volume_shift),
        "max_absolute_delta_kwh": float(np.abs(delta_kwh).max(initial=0.0)),
    }
    gates = {
        "correlation": bool(
            np.isfinite(metrics["correlation"])
            and metrics["correlation"] >= REPLAY_LIMITS["correlation_min"]
        ),
        "score_abs_delta": bool(
            np.isfinite(metrics["score_abs_delta"])
            and metrics["score_abs_delta"]
            <= REPLAY_LIMITS["score_abs_delta_max"]
        ),
        "mean_absolute_delta_capacity": bool(
            metrics["mean_absolute_delta_capacity"]
            <= REPLAY_LIMITS["mean_absolute_delta_capacity_max"]
        ),
        "p99_absolute_delta_capacity": bool(
            metrics["p99_absolute_delta_capacity"]
            <= REPLAY_LIMITS["p99_absolute_delta_capacity_max"]
        ),
        "max_absolute_delta_capacity": bool(
            metrics["max_absolute_delta_capacity"]
            <= REPLAY_LIMITS["max_absolute_delta_capacity_max"]
        ),
        "volume_abs_shift": bool(
            np.isfinite(metrics["volume_abs_shift"])
            and metrics["volume_abs_shift"]
            <= REPLAY_LIMITS["volume_abs_shift_max"]
        ),
    }
    if not all(gates.values()):
        return _replay_failure(
            "native replay compatibility threshold failed",
            metrics=metrics,
            gates=gates,
        )

    exact_thresholds = anchor_config.get("exact_replay_thresholds")
    if exact_thresholds is not None:
        if not isinstance(exact_thresholds, Mapping) or set(exact_thresholds) != {
            "prediction_atol_kwh"
        }:
            return _replay_failure("incumbent exact replay threshold contract is invalid")
        tolerance = float(exact_thresholds["prediction_atol_kwh"])
        if not np.isfinite(tolerance) or tolerance < 0:
            return _replay_failure("incumbent exact replay tolerance is invalid")
        if replay_config.get("exact_replay_thresholds") != exact_thresholds:
            return _replay_failure("exact replay threshold parity failed")
        exact = metrics["max_absolute_delta_kwh"] <= tolerance
        exact_payload: dict[str, float] | None = {
            "prediction_atol_kwh": tolerance
        }
    else:
        exact = bool(np.array_equal(anchor_prediction, replay_prediction))
        exact_payload = None
    return {
        "version": "gbdt_v9_replay_parity_v1",
        "status": "PASS",
        "compatibility_status": "PASS",
        "classification": (
            "EXACT_DETERMINISTIC_REPLAY" if exact else "COMPATIBILITY_REPLAY"
        ),
        "exact_deterministic_status": "PASS" if exact else "NOT_EXACT",
        "exact_thresholds": exact_payload,
        "closure_state": None,
        "failure_reason": None,
        "metrics": metrics,
        "gates": gates,
        "compatibility_limits": dict(REPLAY_LIMITS),
    }


def _surface_pair(
    c0_f1: pd.DataFrame, c1_f1: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    c0 = _normalize_oof(c0_f1, "C0 F1", require_f1=True)
    c1 = _normalize_oof(c1_f1, "C1 F1", require_f1=True)
    if not _same_keys(c0, c1):
        raise ValueError("C0/C1 canonical F1 key parity failed")
    if not np.array_equal(
        c0["actual"].to_numpy(dtype=float), c1["actual"].to_numpy(dtype=float)
    ):
        raise ValueError("C0/C1 actual parity failed")
    return c0, c1


def select_training_surface(
    c0_f1: pd.DataFrame,
    c1_f1: pd.DataFrame,
    contract: V9Contract,
) -> dict[str, Any]:
    if not isinstance(contract, V9Contract):
        raise TypeError("contract must be a loaded V9Contract")
    c0, c1 = _surface_pair(c0_f1, c1_f1)
    metrics = {
        "C0": summarize_official_metrics(c0),
        "C1": summarize_official_metrics(c1),
    }
    deltas = {
        "official_total": float(
            metrics["C1"]["official_score"] - metrics["C0"]["official_score"]
        ),
        "ficr": float(
            metrics["C1"]["official_ficr"] - metrics["C0"]["official_ficr"]
        ),
        "one_minus_nmae": float(
            metrics["C1"]["official_one_minus_nmae"]
            - metrics["C0"]["official_one_minus_nmae"]
        ),
    }
    target_deltas: dict[str, float] = {}
    for target in TARGET_COLS:
        left = c0.loc[c0["target"].eq(target)]
        right = c1.loc[c1["target"].eq(target)]
        if left.empty or right.empty:
            raise ValueError(f"surface decision lacks F1 rows for {target}")
        target_deltas[target] = float(
            summarize_official_metrics(right)["official_score"]
            - summarize_official_metrics(left)["official_score"]
        )
    control_volume = float(c0["prediction"].sum())
    if control_volume == 0.0:
        raise ValueError("C0 pooled prediction volume is zero")
    volume_ratio = float(c1["prediction"].sum() / control_volume)
    gate = contract.surface_gate
    gates = {
        "official_total": bool(deltas["official_total"] >= gate["total_min"]),
        "ficr": bool(deltas["ficr"] >= gate["ficr_min"]),
        "one_minus_nmae": bool(
            deltas["one_minus_nmae"] >= gate["one_minus_nmae_min"]
        ),
        "worst_target": bool(
            min(target_deltas.values()) >= gate["worst_target_min"]
        ),
        "volume": bool(abs(volume_ratio - 1.0) <= gate["volume_abs_max"]),
    }
    select_c1 = all(gates.values())
    decision: dict[str, Any] = {
        "version": "gbdt_v9_surface_decision_v1",
        "fold_schema": contract.fold_schema,
        "status": (
            "SELECT_C1_TRAINING_SURFACE"
            if select_c1
            else "RETAIN_C0_TRAINING_SURFACE"
        ),
        "selected_candidate_id": "C1" if select_c1 else "C0",
        "selected_run_id": SURFACE_RUN_IDS["C1" if select_c1 else "C0"],
        "selection_partition": "F1",
        "metric_combination": "POOLED_CANONICAL_ROWS",
        "metrics": metrics,
        "deltas": deltas,
        "target_deltas": target_deltas,
        "prediction_volume_ratio": volume_ratio,
        "gates": gates,
        "surface_gate": dict(gate),
        "contract_sha256": contract.config_sha256,
    }
    decision["config_sha256"] = canonical_sha256(decision)
    return decision


def _decision_payload(surface_decision: Mapping[str, Any] | Path) -> dict[str, Any]:
    if isinstance(surface_decision, (str, Path)):
        try:
            payload = json.loads(Path(surface_decision).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("invalid surface decision JSON") from error
    elif isinstance(surface_decision, Mapping):
        payload = dict(surface_decision)
    else:
        raise TypeError("surface decision must be a mapping or path")
    if payload.get("config_sha256") != canonical_sha256(payload):
        raise ValueError("surface decision canonical hash mismatch")
    return payload


def train_selected_surface_control(
    surface_decision: Mapping[str, Any] | Path,
    folds: Sequence[str],
    root: Path,
    output_root: Path,
) -> CandidateArtifact:
    decision = _decision_payload(surface_decision)
    if decision.get("status") == "CLOSED_NATIVE_REPLAY_FAILED":
        raise PermissionError("native replay failure seals later surface controls")
    candidate_id = decision.get("selected_candidate_id")
    run_id = decision.get("selected_run_id")
    if candidate_id not in SURFACE_RUN_IDS or SURFACE_RUN_IDS[candidate_id] != run_id:
        raise ValueError("surface decision does not select a frozen C0/C1 control")
    return train_v9_candidate(
        str(candidate_id),
        folds,
        final_refit=False,
        root=Path(root),
        output_root=Path(output_root),
    )


def _signature_hash(payload: Mapping[str, Any]) -> str:
    unsigned = dict(payload)
    unsigned.pop("artifact_signature", None)
    return canonical_sha256(unsigned)


def _read_partition(
    artifact_root: Path,
    candidate_id: str,
    target: str,
    partition: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    run_id = SURFACE_RUN_IDS[candidate_id]
    fold_id = f"G3-{partition}" if target == "kpx_group_3" else f"G12-{partition}"
    directory = Path(artifact_root) / f"gbdt_v9_{run_id}" / fold_id / target
    signature_path = directory / "artifact_signature.json"
    prediction_path = directory / "prediction.parquet"
    try:
        signature = json.loads(signature_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid V9 artifact signature: {signature_path}") from error
    if signature.get("artifact_signature") != _signature_hash(signature):
        raise ValueError(f"V9 artifact signature hash mismatch: {signature_path}")
    if (
        signature.get("candidate_id") != candidate_id
        or signature.get("run_id") != run_id
        or signature.get("target") != target
        or signature.get("fold_id") != fold_id
    ):
        raise ValueError("V9 artifact signature partition mismatch")
    return pd.read_parquet(prediction_path), signature


def _load_control_f1(
    artifact_root: Path, candidate_id: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    parts: list[pd.DataFrame] = []
    hashes: dict[str, str] = {}
    signatures: list[dict[str, Any]] = []
    for target in TARGET_COLS:
        frame, signature = _read_partition(
            artifact_root, candidate_id, target, "F1"
        )
        parts.append(frame)
        hashes[target] = str(signature["native_feature_hash"])
        signatures.append(signature)
    return pd.concat(parts, ignore_index=True), {
        "fold_schema_version": "rolling_3fold_v3_frozen",
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hashes": hashes,
        "artifact_signatures": [item["artifact_signature"] for item in signatures],
    }


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(encoded)
        temp = Path(handle.name)
    try:
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _run_surface_stage(root: Path, artifact_root: Path, report_dir: Path) -> dict[str, Any]:
    root = Path(root)
    contract = load_v9_contract(root / "configs/gbdt_v9_contract.json")
    c0, replay_config = _load_control_f1(artifact_root, "C0")
    c1, _ = _load_control_f1(artifact_root, "C1")
    anchor_path = (
        root
        / "open"
        / "lgb_spatial_l1_mixed_a225_b025_v3_models"
        / "oof_predictions.csv"
    )
    anchor = pd.read_csv(anchor_path, encoding="utf-8-sig")
    anchor = anchor.loc[anchor["fold_id"].astype(str).str.endswith("-F1")].copy()
    anchor_config = json.loads(
        (
            root
            / "open"
            / "lgb_spatial_l1_mixed_a225_b025_v3_models"
            / "candidate_config.json"
        ).read_text(encoding="utf-8")
    )
    replay = replay_parity(anchor, c0, anchor_config, replay_config)
    if replay["status"] != "PASS":
        decision: dict[str, Any] = {
            "version": "gbdt_v9_surface_decision_v1",
            "fold_schema": contract.fold_schema,
            "status": "CLOSED_NATIVE_REPLAY_FAILED",
            "selected_candidate_id": None,
            "selected_run_id": None,
            "replay": replay,
            "contract_sha256": contract.config_sha256,
        }
        decision["config_sha256"] = canonical_sha256(decision)
    else:
        decision = select_training_surface(c0, c1, contract)
        decision["replay"] = replay
        decision["config_sha256"] = canonical_sha256(decision)
    _atomic_json(decision, Path(report_dir) / "gbdt_v9_surface_decision.json")
    return decision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen V9 C0/C1 training surface"
    )
    parser.add_argument("--stage", choices=("surface",), required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("reports/artifacts")
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/analysis_runs")
    )
    args = parser.parse_args(argv)
    decision = _run_surface_stage(
        args.root, args.artifact_root, args.report_dir
    )
    print(
        json.dumps(
            {
                "status": decision["status"],
                "selected_run_id": decision.get("selected_run_id"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "replay_parity",
    "select_training_surface",
    "train_selected_surface_control",
]

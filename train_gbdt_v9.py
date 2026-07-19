from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from features_gbdt_v2 import (
    CAPACITY_KWH,
    TARGET_COLS,
    FeatureBundle,
    build_feature_bundle,
)
from features_gbdt_v9 import (
    build_v9_bundle,
    materialize_v9_candidate_target_schema,
)
from gbdt_v9 import (
    V9Candidate,
    V9Catalog,
    V9Contract,
    canonical_sha256,
    load_v9_catalog,
    load_v9_contract,
)
from metrics_gbdt_v5 import summarize_official_metrics
from train_gbdt_backbone_v3 import (
    actual_model_objective,
    feature_schema_hash,
    file_sha256,
    objective_matches,
    software_versions,
)
from train_gbdt_candidates_v2 import (
    best_iteration,
    clip_kwh,
    coerce_numeric_frame,
)
from train_gbdt_weight_sweep_v3 import (
    WeightSweepSpec,
    fit_fold_weights,
    fit_weighted_model,
)
from validation_gbdt_v3 import (
    FoldDefinition,
    fold_masks,
    fold_schema_fingerprint,
    oof_key_fingerprint,
    rolling_fold_definitions,
)
from weights_gbdt_v3 import WeightPolicy


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
TASK4_CANDIDATES = {
    "C0": "v9_lgb_native_replay",
    "C1": "v9_lgb_official_only_control",
}
FOLD_PARTITIONS = ("F1", "F2", "F3")


@dataclass(frozen=True)
class V9LGBSpec(WeightSweepSpec):
    seed: int = 42


@dataclass(frozen=True)
class FoldArtifact:
    candidate_id: str
    run_id: str
    fold_id: str
    target: str
    artifact_dir: Path
    prediction_path: Path
    signature_path: Path


@dataclass(frozen=True)
class CandidateArtifact:
    candidate_id: str
    run_id: str
    folds: tuple[FoldArtifact, ...]
    final_refit: bool = False


@dataclass(frozen=True)
class _TrainingGate:
    contract: V9Contract
    catalog: V9Catalog
    source_manifest: Mapping[str, Any]
    final_schema: Mapping[str, Any]


def _candidate_identity(
    candidate: V9Candidate | Mapping[str, Any] | str,
) -> tuple[str, str]:
    if isinstance(candidate, V9Candidate):
        identity = candidate.candidate_id, candidate.run_id
    elif isinstance(candidate, Mapping):
        identity = str(candidate.get("candidate_id", "")), str(
            candidate.get("run_id", "")
        )
    elif isinstance(candidate, str):
        if candidate in TASK4_CANDIDATES:
            identity = candidate, TASK4_CANDIDATES[candidate]
        else:
            matches = [
                (candidate_id, run_id)
                for candidate_id, run_id in TASK4_CANDIDATES.items()
                if run_id == candidate
            ]
            identity = matches[0] if len(matches) == 1 else ("", "")
    else:
        identity = "", ""
    if TASK4_CANDIDATES.get(identity[0]) != identity[1]:
        raise ValueError("Task 4 supports only the frozen C0/C1 candidates")
    return identity


def v9_lgb_spec(
    candidate: V9Candidate | Mapping[str, Any] | str,
    seed: int = 42,
) -> WeightSweepSpec:
    candidate_id, run_id = _candidate_identity(candidate)
    if type(seed) is not int or seed < 0:
        raise ValueError("V9 LightGBM seed must be a nonnegative integer")
    return V9LGBSpec(
        run_id=run_id,
        run_name=(
            "GBDT V9 native LightGBM replay"
            if candidate_id == "C0"
            else "GBDT V9 official-only fit-row control"
        ),
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
        reference_run_id=None,
        regularization_profile="default",
        clip_policy="capacity",
        seed=seed,
    )


def fit_row_masks(
    labels: pd.DataFrame,
    fold: FoldDefinition,
    target: str,
    surface: V9Candidate | Mapping[str, Any] | str,
) -> tuple[pd.Series, pd.Series]:
    if not isinstance(labels, pd.DataFrame):
        raise TypeError("labels must be a DataFrame")
    if not isinstance(fold, FoldDefinition) or target != fold.target:
        raise ValueError("target must equal the explicit frozen fold target")
    if FORECAST_TIME_COLUMN not in labels or target not in labels:
        raise ValueError("labels lack the fold timestamp or target")
    candidate_id, _ = _candidate_identity(surface)
    normalized = labels.copy()
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    )
    train_mask, valid_mask = fold_masks(normalized, fold)
    if candidate_id == "C1":
        train_mask = train_mask & normalized[target].ge(0.10 * CAPACITY_KWH[target])
    return train_mask.astype(bool), valid_mask.astype(bool)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}: {path}") from error
    if type(payload) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _load_training_gate(root: Path) -> _TrainingGate:
    root = Path(root)
    config_dir = root / "configs"
    contract = load_v9_contract(config_dir / "gbdt_v9_contract.json")
    catalog = load_v9_catalog(
        config_dir / "gbdt_v9_candidate_catalog.json", contract
    )
    source = _read_json(
        config_dir / "gbdt_v9_feature_manifest.json", "source allowlist manifest"
    )
    if source.get("manifest_kind") != "SOURCE_ALLOWLIST_MANIFEST":
        raise ValueError("source manifest kind is not SOURCE_ALLOWLIST_MANIFEST")
    if source.get("config_sha256") != canonical_sha256(source):
        raise ValueError("source manifest self-hash mismatch")
    final = _read_json(
        config_dir / "gbdt_v9_final_feature_schema.json",
        "final candidate schema",
    )
    if final.get("manifest_kind") != "FINAL_CANDIDATE_SCHEMA":
        raise ValueError("final schema kind is not FINAL_CANDIDATE_SCHEMA")
    if final.get("gate_state") != "PASS":
        raise ValueError("final candidate schema gate is not PASS")
    if final.get("config_sha256") != canonical_sha256(final):
        raise ValueError("final candidate schema self-hash mismatch")
    if final.get("source_allowlist_manifest_sha256") != source.get(
        "config_sha256"
    ):
        raise ValueError("final schema/source manifest hash reference mismatch")
    # The public materializer validates every factorized definition, all C0-C5
    # references, the cumulative lattice, and the frozen Task 2 source hash.
    for target in TARGET_COLS:
        materialize_v9_candidate_target_schema(final, "C0", target)
    return _TrainingGate(
        contract=contract,
        catalog=catalog,
        source_manifest=source,
        final_schema=final,
    )


def _validate_candidate(
    candidate: V9Candidate | Mapping[str, Any] | str,
    gate: _TrainingGate,
) -> V9Candidate:
    candidate_id, run_id = _candidate_identity(candidate)
    frozen = gate.catalog.by_id(candidate_id)
    if frozen.run_id != run_id or TASK4_CANDIDATES.get(candidate_id) != run_id:
        raise ValueError("C0/C1 candidate differs from the frozen catalog")
    return frozen


def _validate_bundle_schema(
    bundle: FeatureBundle,
    candidate: V9Candidate,
    target: str,
    gate: _TrainingGate,
) -> list[dict[str, Any]]:
    if not isinstance(bundle, FeatureBundle):
        raise TypeError("bundle must be a FeatureBundle")
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    schema = materialize_v9_candidate_target_schema(
        gate.final_schema, candidate.candidate_id, target
    )
    columns = [str(row["feature"]) for row in schema]
    train = bundle.x_train.get(target)
    test = bundle.x_test.get(target)
    if not isinstance(train, pd.DataFrame) or not isinstance(test, pd.DataFrame):
        raise ValueError(f"bundle lacks train/test matrices for {target}")
    if list(train.columns) != columns or list(test.columns) != columns:
        raise ValueError("bundle selected column order differs from final schema")
    expected_dtypes = [str(row["dtype"]) for row in schema]
    if train.dtypes.astype(str).tolist() != expected_dtypes or test.dtypes.astype(
        str
    ).tolist() != expected_dtypes:
        raise ValueError("bundle dtype schema differs from final schema")
    if bundle.feature_columns.get(target) != columns:
        raise ValueError("bundle feature_columns differs from final schema")
    labels = bundle.base.train_df
    sample = bundle.base.test_df
    if len(train) != len(labels) or len(test) != len(sample):
        raise ValueError("bundle feature/key row parity mismatch")
    if not train.index.equals(labels.index) or not test.index.equals(sample.index):
        raise ValueError("bundle ordered feature/key index parity mismatch")
    audit = bundle.audit.get("v9") if isinstance(bundle.audit, Mapping) else None
    if not isinstance(audit, Mapping):
        raise ValueError("bundle lacks V9 materialization audit")
    if (
        audit.get("candidate_id") != candidate.candidate_id
        or audit.get("run_id") != candidate.run_id
        or audit.get("source_manifest_sha256")
        != gate.source_manifest.get("config_sha256")
    ):
        raise ValueError("bundle V9 candidate/source manifest audit mismatch")
    lineage = audit.get("lineage", {}).get(target)
    membership = audit.get("block_membership", {}).get(target)
    if not isinstance(lineage, Mapping) or not isinstance(membership, Mapping):
        raise ValueError("bundle lacks ordered lineage/block audit")
    for row in schema:
        column = str(row["feature"])
        if list(map(str, lineage.get(column, ()))) != list(row["source_lineage"]):
            raise ValueError(f"bundle source lineage differs for {column}")
        if membership.get(column) != row["block_id"]:
            raise ValueError(f"bundle block membership differs for {column}")
    target_schema = next(
        item for item in gate.final_schema["candidates"] if item["candidate_id"] == candidate.candidate_id
    )["targets"][target]
    if audit.get("schema_hashes", {}).get(target) != target_schema["schema_hash"]:
        raise ValueError("bundle final feature schema hash mismatch")
    return schema


def _fingerprint_rows(
    labels: pd.DataFrame,
    mask: pd.Series,
    target: str,
    fold_id: str,
) -> str:
    part = labels.loc[mask, [FORECAST_TIME_COLUMN, target]].copy()
    part[FORECAST_TIME_COLUMN] = pd.to_datetime(
        part[FORECAST_TIME_COLUMN], errors="raise"
    ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    records = [
        {
            "target": target,
            "fold_id": fold_id,
            FORECAST_TIME_COLUMN: row[FORECAST_TIME_COLUMN],
            "actual": float(row[target]),
        }
        for row in part.to_dict("records")
    ]
    return canonical_sha256({"rows": records})


def _code_hashes() -> dict[str, str]:
    paths = (
        Path(__file__),
        Path(__file__).with_name("gbdt_v9.py"),
        Path(__file__).with_name("features_gbdt_v9.py"),
        Path(__file__).with_name("train_gbdt_weight_sweep_v3.py"),
        Path(__file__).with_name("validation_gbdt_v3.py"),
    )
    return {path.name: file_sha256(path) for path in paths}


def _signature_hash(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("artifact_signature", None)
    return canonical_sha256(canonical)


def _default_model_saver(model: Any, path: Path) -> None:
    booster = getattr(model, "booster_", None)
    if booster is None or not callable(getattr(booster, "save_model", None)):
        raise ValueError("trained LightGBM model lacks a saveable booster")
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))


def _artifact_dir(output_root: Path, run_id: str, fold_id: str, target: str) -> Path:
    return Path(output_root) / f"gbdt_v9_{run_id}" / fold_id / target


def train_v9_fold(
    candidate: V9Candidate | Mapping[str, Any] | str,
    target: str,
    fold: FoldDefinition,
    bundle: FeatureBundle,
    output_root: Path,
    *,
    root: Path = Path("."),
    fit_model_fn: Callable[..., Any] = fit_weighted_model,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    model_saver_fn: Callable[[Any, Path], None] = _default_model_saver,
) -> FoldArtifact:
    gate = _load_training_gate(Path(root))
    frozen_candidate = _validate_candidate(candidate, gate)
    if not isinstance(fold, FoldDefinition) or fold.target != target:
        raise ValueError("training requires an explicit matching frozen fold")
    partition = fold.fold_id.rsplit("-", 1)[-1]
    if partition not in FOLD_PARTITIONS:
        raise ValueError("fold ID must end in F1, F2, or F3")
    schema = _validate_bundle_schema(bundle, frozen_candidate, target, gate)
    destination = _artifact_dir(
        output_root, frozen_candidate.run_id, fold.fold_id, target
    )
    if destination.exists():
        raise FileExistsError(f"V9 fold artifact already exists: {destination}")

    labels = bundle.base.train_df.loc[:, [FORECAST_TIME_COLUMN, *TARGET_COLS]].copy()
    labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
        labels[FORECAST_TIME_COLUMN], errors="raise"
    )
    train_mask, valid_mask = fit_row_masks(
        labels, fold, target, frozen_candidate
    )
    if not train_mask.any() or not valid_mask.any():
        raise ValueError(f"{target}/{fold.fold_id} has an empty fit/valid partition")
    x_train = bundle.x_train[target]
    selected_columns = [str(row["feature"]) for row in schema]
    x_fit = coerce_numeric_frame(x_train.loc[train_mask, selected_columns])
    x_valid = coerce_numeric_frame(x_train.loc[valid_mask, selected_columns])
    y_fit = pd.to_numeric(labels.loc[train_mask, target], errors="raise")
    y_valid = pd.to_numeric(labels.loc[valid_mask, target], errors="raise")
    spec = v9_lgb_spec(frozen_candidate)
    fit_weights, valid_weights, normalization = fit_weights_fn(
        y_fit, y_valid, target, spec.policy
    )
    fit_weights = np.asarray(fit_weights, dtype=float)
    valid_weights = np.asarray(valid_weights, dtype=float)
    if (
        fit_weights.shape != (len(y_fit),)
        or valid_weights.shape != (len(y_valid),)
        or not np.isfinite(fit_weights).all()
        or not np.isfinite(valid_weights).all()
        or not np.isclose(fit_weights.mean(), 1.0, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("fold weights must be finite and train-mean-normalized to 1")
    model = fit_model_fn(
        spec=spec,
        target=target,
        x_fit=x_fit,
        y_fit=y_fit / CAPACITY_KWH[target],
        x_valid=x_valid,
        y_valid=y_valid / CAPACITY_KWH[target],
        n_estimators=spec.max_estimators,
        early_stopping=True,
        sample_weight_fit=fit_weights,
        sample_weight_valid=valid_weights,
    )
    actual_objective = actual_model_objective(model, spec.family)
    if not objective_matches(spec.objective, actual_objective, spec.family):
        raise ValueError(
            f"{target}/{fold.fold_id} objective mismatch: {actual_objective}"
        )
    prediction_cf = np.asarray(model.predict(x_valid), dtype=float)
    if prediction_cf.shape != (len(x_valid),) or not np.isfinite(
        prediction_cf
    ).all():
        raise ValueError("fold model produced invalid predictions")
    prediction = clip_kwh(
        prediction_cf * CAPACITY_KWH[target], target, spec.clip_policy
    )
    prediction_frame = pd.DataFrame(
        {
            "target": target,
            "fold_id": fold.fold_id,
            FORECAST_TIME_COLUMN: labels.loc[
                valid_mask, FORECAST_TIME_COLUMN
            ].to_numpy(),
            "actual": y_valid.to_numpy(dtype=float),
            "prediction": prediction,
            "capacity": float(CAPACITY_KWH[target]),
        }
    )
    validation_keys = prediction_frame.loc[
        :, ["target", "fold_id", FORECAST_TIME_COLUMN]
    ]
    target_schema = next(
        item
        for item in gate.final_schema["candidates"]
        if item["candidate_id"] == frozen_candidate.candidate_id
    )["targets"][target]
    signature: dict[str, Any] = {
        "candidate_id": frozen_candidate.candidate_id,
        "run_id": frozen_candidate.run_id,
        "fold_id": fold.fold_id,
        "target": target,
        "contract_sha256": gate.contract.config_sha256,
        "catalog_sha256": gate.catalog.config_sha256,
        "fold_schema": gate.contract.fold_schema,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "source_manifest_sha256": gate.source_manifest["config_sha256"],
        "final_candidate_schema_sha256": gate.final_schema["config_sha256"],
        "code_hashes": _code_hashes(),
        "software_versions": software_versions(),
        "training_row_fingerprint": _fingerprint_rows(
            labels, train_mask, target, fold.fold_id
        ),
        "validation_key_fingerprint": oof_key_fingerprint(validation_keys),
        "selected_columns": selected_columns,
        "objective": actual_objective,
        "seed": spec.seed,
        "clipping_policy": spec.clip_policy,
        "native_feature_hash": feature_schema_hash(selected_columns),
        "final_feature_schema_hash": target_schema["schema_hash"],
    }
    signature["artifact_signature"] = _signature_hash(signature)
    metrics = {
        "version": "gbdt_v9_fold_metrics_v1",
        "candidate_id": frozen_candidate.candidate_id,
        "run_id": frozen_candidate.run_id,
        "fold_id": fold.fold_id,
        "target": target,
        "fit_rows": int(train_mask.sum()),
        "validation_rows": int(valid_mask.sum()),
        "best_iteration": int(best_iteration(model, spec.max_estimators)),
        "train_weight_normalization_mean": float(normalization),
        **summarize_official_metrics(prediction_frame),
    }
    schema_frame = pd.DataFrame(schema).loc[
        :, ["position", "feature", "dtype", "source_lineage", "block_id"]
    ]
    schema_frame["source_lineage"] = schema_frame["source_lineage"].map(
        lambda values: json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    )

    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target}.", suffix=".tmp", dir=parent)
    )
    try:
        prediction_frame.to_parquet(staging / "prediction.parquet", index=False)
        (staging / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        schema_frame.to_csv(staging / "feature_schema.csv", index=False)
        model_dir = staging / "model"
        model_dir.mkdir()
        model_saver_fn(model, model_dir / "model.txt")
        (staging / "artifact_signature.json").write_text(
            json.dumps(signature, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        expected = {
            "prediction.parquet",
            "metrics.json",
            "feature_schema.csv",
            "model",
            "artifact_signature.json",
        }
        if {path.name for path in staging.iterdir()} != expected:
            raise ValueError("staged V9 fold artifact set mismatch")
        if not (model_dir / "model.txt").is_file():
            raise ValueError("staged V9 fold artifact lacks model/model.txt")
        if destination.exists():
            raise FileExistsError(
                f"V9 fold artifact appeared during staging: {destination}"
            )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return FoldArtifact(
        candidate_id=frozen_candidate.candidate_id,
        run_id=frozen_candidate.run_id,
        fold_id=fold.fold_id,
        target=target,
        artifact_dir=destination,
        prediction_path=destination / "prediction.parquet",
        signature_path=destination / "artifact_signature.json",
    )


def _normalize_partitions(folds: Sequence[str]) -> tuple[str, ...]:
    if isinstance(folds, (str, bytes)) or not isinstance(folds, Sequence) or not folds:
        raise ValueError("training requires explicit fold partitions")
    normalized = tuple(str(fold).upper() for fold in folds)
    if len(normalized) != len(set(normalized)) or any(
        fold not in FOLD_PARTITIONS for fold in normalized
    ):
        raise ValueError("folds must be unique explicit F1, F2, or F3 partitions")
    return normalized


def train_v9_candidate(
    candidate_id: str,
    folds: Sequence[str],
    final_refit: bool = False,
    *,
    root: Path = Path("."),
    output_root: Path | None = None,
    bundle: FeatureBundle | None = None,
    fit_model_fn: Callable[..., Any] = fit_weighted_model,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    model_saver_fn: Callable[[Any, Path], None] = _default_model_saver,
) -> CandidateArtifact:
    partitions = _normalize_partitions(folds)
    if final_refit:
        raise PermissionError("final refit is forbidden before promotion authorization")
    gate = _load_training_gate(Path(root))
    candidate = _validate_candidate(candidate_id, gate)
    if bundle is None:
        native = build_feature_bundle(Path(root) / "open")
        bundle = build_v9_bundle(native, candidate, {}, gate.source_manifest)
    selected_folds = [
        fold
        for fold in rolling_fold_definitions()
        if fold.fold_id.rsplit("-", 1)[-1] in partitions
    ]
    if len(selected_folds) != 3 * len(partitions):
        raise ValueError("explicit fold partition did not resolve to three targets")
    artifact_root = (
        Path(output_root)
        if output_root is not None
        else Path(root) / "reports" / "artifacts"
    )
    artifacts = tuple(
        train_v9_fold(
            candidate,
            fold.target,
            fold,
            bundle,
            artifact_root,
            root=root,
            fit_model_fn=fit_model_fn,
            fit_weights_fn=fit_weights_fn,
            model_saver_fn=model_saver_fn,
        )
        for fold in selected_folds
    )
    return CandidateArtifact(
        candidate_id=candidate.candidate_id,
        run_id=candidate.run_id,
        folds=artifacts,
        final_refit=False,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train explicit C0/C1 V9 LightGBM outer-fold controls"
    )
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--folds", nargs="+", required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-root", type=Path, default=Path("reports/artifacts")
    )
    parser.add_argument("--final-refit", action="store_true")
    args = parser.parse_args(argv)
    for candidate_id in args.candidates:
        artifact = train_v9_candidate(
            candidate_id,
            args.folds,
            final_refit=args.final_refit,
            root=args.root,
            output_root=args.output_root,
        )
        print(
            json.dumps(
                {
                    "candidate_id": artifact.candidate_id,
                    "run_id": artifact.run_id,
                    "fold_artifacts": len(artifact.folds),
                    "final_refit": artifact.final_refit,
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CandidateArtifact",
    "FoldArtifact",
    "V9LGBSpec",
    "fit_row_masks",
    "train_v9_candidate",
    "train_v9_fold",
    "v9_lgb_spec",
]

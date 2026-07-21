from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import catboost
import numpy as np
import pandas as pd
import sklearn
import xgboost
from catboost import CatBoostRegressor, Pool
from xgboost import XGBRegressor

from accelerator_config import catboost_accelerator_params, xgboost_accelerator_params
from features_gbdt_v2 import CAPACITY_KWH
from features_gbdt_v92 import SharedV92Inputs, build_v92_bundle, materialize_shared_v92_inputs
from gbdt_v92 import (
    FamilySpec,
    V92Candidate,
    canonical_sha256,
    complete_fit,
    file_sha256,
    load_family_manifest,
    load_v92_catalog,
    load_v92_contract,
    reserve_fit,
)
from metrics_gbdt_v5 import summarize_official_metrics
from train_gbdt_candidates_v2 import best_iteration, clip_kwh
from validation_gbdt_v3 import canonical_sha256 as v3_canonical_sha256
from validation_gbdt_v3 import fold_masks, rolling_fold_definitions
from weights_gbdt_v3 import WeightPolicy, fit_weight_policy


TARGET = "kpx_group_1"
FOLD_ALIAS = {"F1": "G12-F1", "F2": "G12-F2", "F3": "G12-F3"}
ARTIFACT_ROOT = Path("reports/artifacts/gbdt_v92_generation")
LEDGER_PATH = Path("reports/artifacts/gbdt_v92_execution_ledger.json")
REPLAY_REPORT = Path("reports/analysis_runs/gbdt_v92_replay_parity.csv")


@dataclass(frozen=True)
class V92FoldArtifact:
    run_id: str
    family: str
    package: str
    fold_id: str
    seed: int
    prediction_path: Path
    model_path: Path
    signature: str


def make_v92_model(spec: FamilySpec, seed: int) -> CatBoostRegressor | XGBRegressor:
    if not isinstance(spec, FamilySpec):
        raise TypeError("spec must be a frozen V9.2 FamilySpec")
    if seed not in {42, 137}:
        raise ValueError("V9.2 permits only seed 42 or 137")
    if spec.family == "catboost":
        return CatBoostRegressor(
            loss_function=spec.objective,
            eval_metric="MAE",
            iterations=spec.max_estimators,
            learning_rate=spec.learning_rate,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
            depth=6,
            l2_leaf_reg=7.0,
            od_type="Iter",
            od_wait=80,
            **catboost_accelerator_params(),
        )
    if spec.family == "xgboost":
        return XGBRegressor(
            objective=spec.objective,
            eval_metric="mae",
            n_estimators=spec.max_estimators,
            learning_rate=spec.learning_rate,
            subsample=0.9,
            reg_alpha=0.05,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            early_stopping_rounds=80,
            verbosity=0,
            max_depth=6,
            min_child_weight=6.0,
            reg_lambda=2.0,
            colsample_bytree=0.85,
            **xgboost_accelerator_params(),
        )
    raise ValueError("V9.2 trains only CatBoost and XGBoost")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _candidate(root: Path, run_id: str, seed: int) -> tuple[V92Candidate, FamilySpec]:
    contract = load_v92_contract(root / "configs/gbdt_v92_contract.json")
    catalog = load_v92_catalog(root / "configs/gbdt_v92_candidate_catalog.json", contract)
    matches = [row for row in catalog if row.run_id == run_id]
    if len(matches) != 1:
        raise ValueError(f"run ID is outside the frozen V9.2 catalog: {run_id}")
    candidate = matches[0]
    if candidate.seed != seed:
        raise ValueError("requested seed does not match the frozen run ID")
    families = load_family_manifest(root / "configs/gbdt_v92_family_manifest.json", contract)
    return candidate, families[candidate.family]


def _fold_definition(fold_id: str):
    if fold_id not in FOLD_ALIAS:
        raise ValueError("V9.2 only accepts F1, F2, or F3")
    matches = [
        fold for fold in rolling_fold_definitions()
        if fold.target == TARGET and fold.fold_id == FOLD_ALIAS[fold_id]
    ]
    if len(matches) != 1:
        raise ValueError("frozen G1 fold definition is missing")
    return matches[0]


def training_row_fingerprint(labels: pd.DataFrame, mask: pd.Series) -> str:
    part = labels.loc[mask, ["forecast_kst_dtm", TARGET]].copy()
    part["forecast_kst_dtm"] = pd.to_datetime(part["forecast_kst_dtm"], errors="raise").dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    return canonical_sha256({"target": TARGET, "rows": part.to_dict(orient="records")})


def _software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "catboost": catboost.__version__,
        "xgboost": xgboost.__version__,
    }


def _fit_fold_weights(
    train_actual: pd.Series,
    valid_actual: pd.Series,
    policy: WeightPolicy,
) -> tuple[np.ndarray, np.ndarray, float]:
    fitted = fit_weight_policy(train_actual, TARGET, policy)
    return (
        fitted.transform(train_actual, TARGET),
        fitted.transform(valid_actual, TARGET),
        fitted.normalization_mean,
    )


def _artifact_dir(root: Path, run_id: str, fold_id: str) -> Path:
    return root / ARTIFACT_ROOT / run_id / fold_id


def _model_path(directory: Path, family: str) -> Path:
    return directory / ("model.cbm" if family == "catboost" else "model.json")


def _load_completed_artifact(root: Path, run_id: str, fold_id: str) -> V92FoldArtifact | None:
    manifest_path = _artifact_dir(root, run_id, fold_id) / "manifest.json"
    if not manifest_path.exists():
        return None
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    prediction = manifest_path.parent / payload["prediction_file"]
    model = manifest_path.parent / payload["model_file"]
    schema = manifest_path.parent / payload["feature_schema_file"]
    expected = {
        "prediction_sha256": file_sha256(prediction),
        "model_sha256": file_sha256(model),
        "feature_schema_sha256": file_sha256(schema),
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError(f"V9.2 completed artifact hash mismatch: {manifest_path}")
    signature_payload = {key: value for key, value in payload.items() if key not in {"signature", "config_sha256"}}
    if payload.get("signature") != canonical_sha256(signature_payload):
        raise ValueError(f"V9.2 completed artifact signature mismatch: {manifest_path}")
    return V92FoldArtifact(
        run_id=payload["run_id"],
        family=payload["family"],
        package=payload["package"],
        fold_id=payload["fold_id"],
        seed=int(payload["seed"]),
        prediction_path=prediction,
        model_path=model,
        signature=payload["signature"],
    )


def _assert_package_authorized(root: Path, candidate: V92Candidate, fold_id: str) -> None:
    if candidate.package == "Native":
        return
    if fold_id != "F1":
        raise PermissionError("Phase 0-2 authorizes package training on F1 only")
    if not (root / REPLAY_REPORT).exists():
        raise PermissionError("package training requires a completed replay gate")
    replay = pd.read_csv(root / REPLAY_REPORT, encoding="utf-8-sig")
    aggregate = replay.loc[
        replay["family"].eq(candidate.family) & replay["scope"].eq("aggregate")
    ]
    if len(aggregate) != 1 or aggregate.iloc[0]["replay_state"] not in {
        "EXACT_REPLAY", "COMPATIBILITY_REPLAY"
    }:
        raise PermissionError(f"{candidate.family} replay gate is not open")


def train_v92_fold(
    root: Path,
    run_id: str,
    fold_id: str,
    seed: int,
    *,
    data_root: Path | None = None,
    shared: SharedV92Inputs | None = None,
) -> V92FoldArtifact:
    checkout = Path(root).resolve()
    data = Path(data_root or "/config/workspace/SeaWind").resolve()
    candidate, family_spec = _candidate(checkout, run_id, seed)
    if fold_id not in candidate.allowed_folds:
        raise PermissionError("run ID is not authorized for the requested fold")
    _assert_package_authorized(checkout, candidate, fold_id)
    completed = _load_completed_artifact(checkout, run_id, fold_id)
    if completed is not None:
        return completed

    bundle = build_v92_bundle(
        checkout,
        data,
        candidate.family,
        candidate.package,
        fold_id,
        shared=shared,
    )
    labels = bundle.base.train_df.loc[:, ["forecast_kst_dtm", TARGET]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"], errors="raise")
    fold = _fold_definition(fold_id)
    train_mask, valid_mask = fold_masks(labels, fold)
    if not train_mask.any() or not valid_mask.any():
        raise ValueError("V9.2 fold has no train or validation rows")
    x_train = bundle.x_train[TARGET]
    if not x_train.index.equals(labels.index):
        raise ValueError("V9.2 feature/label row identity mismatch")
    feature_hash = v3_canonical_sha256(list(x_train.columns))
    expected_native = family_spec.native_feature_count + {"Native": 0, "C5": 142, "C6": 148}[candidate.package]
    if len(x_train.columns) != expected_native:
        raise ValueError("V9.2 fitted feature count mismatch")

    y_fit_kwh = labels.loc[train_mask, TARGET]
    y_valid_kwh = labels.loc[valid_mask, TARGET]
    fit_weights, valid_weights, normalization_mean = _fit_fold_weights(
        y_fit_kwh,
        y_valid_kwh,
        WeightPolicy(kind=family_spec.weight_kind, alpha=family_spec.alpha),
    )
    model = make_v92_model(family_spec, seed)
    reservation = reserve_fit(checkout / LEDGER_PATH, run_id, fold_id, seed)
    try:
        if candidate.family == "catboost":
            validation_pool = Pool(
                x_train.loc[valid_mask],
                label=y_valid_kwh / CAPACITY_KWH[TARGET],
                weight=valid_weights,
            )
            model.fit(
                x_train.loc[train_mask],
                y_fit_kwh / CAPACITY_KWH[TARGET],
                sample_weight=fit_weights,
                eval_set=validation_pool,
                use_best_model=True,
                verbose=False,
            )
        else:
            model.fit(
                x_train.loc[train_mask],
                y_fit_kwh / CAPACITY_KWH[TARGET],
                sample_weight=fit_weights,
                eval_set=[(x_train.loc[valid_mask], y_valid_kwh / CAPACITY_KWH[TARGET])],
                sample_weight_eval_set=[valid_weights],
                verbose=False,
            )
        pred_cf_raw = np.asarray(model.predict(x_train.loc[valid_mask]), dtype=float)
        pred_raw = pred_cf_raw * CAPACITY_KWH[TARGET]
        prediction = clip_kwh(pred_raw, TARGET, family_spec.clip_policy)
        if not np.isfinite(prediction).all():
            raise ValueError("V9.2 validation prediction contains non-finite values")

        prediction_frame = pd.DataFrame(
            {
                "target": TARGET,
                "fold_id": fold.fold_id,
                "forecast_kst_dtm": labels.loc[valid_mask, "forecast_kst_dtm"].to_numpy(),
                "actual": y_valid_kwh.to_numpy(dtype=float),
                "prediction": prediction,
                "prediction_raw": pred_raw,
                "prediction_cf_raw": pred_cf_raw,
            }
        )
        if prediction_frame.duplicated(["target", "fold_id", "forecast_kst_dtm"]).any():
            raise ValueError("V9.2 fold prediction keys are not unique")
        metrics = summarize_official_metrics(prediction_frame)
        directory = _artifact_dir(checkout, run_id, fold_id)
        directory.mkdir(parents=True, exist_ok=True)
        prediction_path = directory / "predictions.parquet"
        schema_path = directory / "feature_schema.csv"
        metrics_path = directory / "metrics.json"
        model_path = _model_path(directory, candidate.family)
        prediction_frame.to_parquet(prediction_path, index=False)
        pd.Series(x_train.columns, name="feature").to_csv(schema_path, index=False, encoding="utf-8-sig")
        if candidate.family == "catboost":
            model.save_model(str(model_path))
        else:
            model.save_model(str(model_path))
        metric_payload = {
            **metrics,
            "best_iteration": int(best_iteration(model, family_spec.max_estimators)),
            "train_rows": int(train_mask.sum()),
            "valid_rows": int(valid_mask.sum()),
            "train_weight_normalization_mean": float(normalization_mean),
            "weighted_eval_mae_cf": float(
                np.average(
                    np.abs(pred_cf_raw - y_valid_kwh.to_numpy(dtype=float) / CAPACITY_KWH[TARGET]),
                    weights=valid_weights,
                )
            ),
        }
        _atomic_json(metrics_path, metric_payload)
        manifest_payload: dict[str, Any] = {
            "version": "gbdt_v92_fold_artifact_v1",
            "run_id": run_id,
            "family": candidate.family,
            "package": candidate.package,
            "fold_id": fold_id,
            "canonical_fold_id": fold.fold_id,
            "seed": seed,
            "target": TARGET,
            "feature_count": len(x_train.columns),
            "feature_schema_hash": feature_hash,
            "native_feature_schema_hash": family_spec.native_feature_hash,
            "training_row_fingerprint": training_row_fingerprint(labels, train_mask),
            "validation_row_fingerprint": training_row_fingerprint(labels, valid_mask),
            "prediction_file": prediction_path.name,
            "model_file": model_path.name,
            "feature_schema_file": schema_path.name,
            "metrics_file": metrics_path.name,
            "prediction_sha256": file_sha256(prediction_path),
            "model_sha256": file_sha256(model_path),
            "feature_schema_sha256": file_sha256(schema_path),
            "metrics_sha256": file_sha256(metrics_path),
            "best_iteration": metric_payload["best_iteration"],
            "clipping_count": int(np.count_nonzero(~np.isclose(prediction, pred_raw, rtol=0.0, atol=0.0))),
            "software_versions": _software_versions(),
            "submission_authorized": False,
            "final_refit_performed": False,
        }
        signature = canonical_sha256(manifest_payload)
        manifest_payload["signature"] = signature
        manifest_payload["config_sha256"] = canonical_sha256(manifest_payload)
        _atomic_json(directory / "manifest.json", manifest_payload)
        complete_fit(checkout / LEDGER_PATH, reservation, signature)
        return V92FoldArtifact(
            run_id=run_id,
            family=candidate.family,
            package=candidate.package,
            fold_id=fold_id,
            seed=seed,
            prediction_path=prediction_path,
            model_path=model_path,
            signature=signature,
        )
    except Exception as error:
        failure_signature = hashlib.sha256(f"{type(error).__name__}:{error}".encode("utf-8")).hexdigest()
        complete_fit(checkout / LEDGER_PATH, reservation, failure_signature, status="FAILED")
        raise


def _expand_authorized_selection(root: Path, selection_path: Path, folds: Sequence[str], seed: int) -> list[str]:
    payload = json.loads(selection_path.read_text(encoding="utf-8"))
    if seed == 42 and list(folds) == ["F2"]:
        opened = set(payload.get("opened_families", []))
        contract = load_v92_contract(root / "configs/gbdt_v92_contract.json")
        catalog = load_v92_catalog(root / "configs/gbdt_v92_candidate_catalog.json", contract)
        return [row.run_id for row in catalog if row.seed == 42 and row.package in {"C5", "C6"} and row.family in opened]
    raise PermissionError("authorized-selection is outside the implemented Phase 0-2 boundary")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train frozen G1-only V9.2 fold artifacts")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/config/workspace/SeaWind"))
    parser.add_argument("--run-ids", nargs="*")
    parser.add_argument("--authorized-selection", type=Path)
    parser.add_argument("--folds", nargs="+", required=True, choices=("F1", "F2", "F3"))
    parser.add_argument("--seed", type=int, required=True, choices=(42, 137))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if bool(args.run_ids) == bool(args.authorized_selection):
        parser.error("provide exactly one of --run-ids or --authorized-selection")
    run_ids = list(args.run_ids or _expand_authorized_selection(root, args.authorized_selection, args.folds, args.seed))
    rows = []
    for run_id in run_ids:
        for fold_id in args.folds:
            artifact = train_v92_fold(
                root,
                run_id,
                fold_id,
                args.seed,
                data_root=args.data_root,
                shared=None,
            )
            rows.append({**asdict(artifact), "prediction_path": str(artifact.prediction_path), "model_path": str(artifact.model_path)})
            print(json.dumps(rows[-1], ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "V92FoldArtifact", "make_v92_model", "train_v92_fold", "training_row_fingerprint",
]

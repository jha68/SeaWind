from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import catboost
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost

from features_gbdt_v2 import CAPACITY_KWH, DATA_DIR, TARGET_COLS, build_feature_bundle, read_csv
from report_results import build_dashboard, create_run_report
from train_gbdt_candidates_v2 import (
    CandidateSpec as V2CandidateSpec,
    aggregate_target_metrics,
    best_iteration,
    clip_kwh,
    coerce_numeric_frame,
    fit_model,
    metrics_from_predictions,
    make_model,
    prediction_frame,
    save_model,
    select_feature_frame,
)
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    assert_oof_keys,
    canonical_sha256,
    expected_oof_keys,
    fold_masks,
    fold_plan_frame,
    fold_schema_fingerprint,
    official_group_metrics,
    oof_key_fingerprint,
    rolling_fold_definitions,
)


REPORT_DIR = Path("reports")
ANALYSIS_DIR = REPORT_DIR / "analysis_runs"
RANDOM_STATE = 42
GENERATION_ALPHA = 1.85
EPS = 1e-9


@dataclass(frozen=True)
class BackboneSpec:
    run_id: str
    run_name: str
    family: str
    objective: str
    feature_family: str
    max_estimators: int
    learning_rate: float
    generation_alpha: float = GENERATION_ALPHA
    regularization_profile: str = "default"
    clip_policy: str = "capacity"

    def model_spec(self) -> V2CandidateSpec:
        return V2CandidateSpec(
            run_id=self.run_id,
            run_name=self.run_name,
            family=self.family,
            objective=self.objective,
            model_version=self.run_id,
            max_estimators=self.max_estimators,
            learning_rate=self.learning_rate,
            feature_family=self.feature_family,
            clip_policy=self.clip_policy,
            sample_weight_policy=f"generation_alpha_{self.generation_alpha:.2f}",
            regularization_profile=self.regularization_profile,
        )


CANDIDATES: dict[str, BackboneSpec] = {
    "lgb_spatial_full_genw_a185_v3": BackboneSpec(
        run_id="lgb_spatial_full_genw_a185_v3",
        run_name="LightGBM Spatial Full Generation-Weighted A1.85 V3",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full",
        max_estimators=1400,
        learning_rate=0.035,
    ),
    "lgb_spatial_full_hardened_genw_a185_v3": BackboneSpec(
        run_id="lgb_spatial_full_hardened_genw_a185_v3",
        run_name="LightGBM Spatial Full Hardened Generation-Weighted A1.85 V3",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
    ),
    "lgb_spatial_core_genw_a185_v3": BackboneSpec(
        run_id="lgb_spatial_core_genw_a185_v3",
        run_name="LightGBM Spatial Core Generation-Weighted A1.85 V3 Control",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_core",
        max_estimators=1400,
        learning_rate=0.035,
    ),
    "lgb_gfs_plus_disagreement_genw_a185_v3": BackboneSpec(
        run_id="lgb_gfs_plus_disagreement_genw_a185_v3",
        run_name="LightGBM GFS Plus Disagreement Generation-Weighted A1.85 V3 Control",
        family="lightgbm",
        objective="regression_l1",
        feature_family="gfs_plus_disagreement",
        max_estimators=1400,
        learning_rate=0.035,
    ),
    "cat_spatial_full_genw_a185_v3": BackboneSpec(
        run_id="cat_spatial_full_genw_a185_v3",
        run_name="CatBoost Spatial Full Generation-Weighted A1.85 V3",
        family="catboost",
        objective="MAE",
        feature_family="spatial_full",
        max_estimators=900,
        learning_rate=0.04,
    ),
    "cat_spatial_full_hardened_genw_a185_v3": BackboneSpec(
        run_id="cat_spatial_full_hardened_genw_a185_v3",
        run_name="CatBoost Spatial Full Hardened Generation-Weighted A1.85 V3",
        family="catboost",
        objective="MAE",
        feature_family="spatial_full_hardened",
        max_estimators=900,
        learning_rate=0.04,
    ),
    "cat_spatial_core_genw_a185_v4_control": BackboneSpec(
        run_id="cat_spatial_core_genw_a185_v4_control",
        run_name="CatBoost Spatial Core Generation-Weighted A1.85 V4 Control",
        family="catboost",
        objective="MAE",
        feature_family="spatial_core",
        max_estimators=900,
        learning_rate=0.04,
    ),
    "xgb_spatial_full_genw_a185_v3": BackboneSpec(
        run_id="xgb_spatial_full_genw_a185_v3",
        run_name="XGBoost Spatial Full Generation-Weighted A1.85 V3",
        family="xgboost",
        objective="reg:absoluteerror",
        feature_family="spatial_full",
        max_estimators=1000,
        learning_rate=0.04,
    ),
    "xgb_spatial_full_hardened_genw_a185_v3": BackboneSpec(
        run_id="xgb_spatial_full_hardened_genw_a185_v3",
        run_name="XGBoost Spatial Full Hardened Generation-Weighted A1.85 V3",
        family="xgboost",
        objective="reg:absoluteerror",
        feature_family="spatial_full_hardened",
        max_estimators=1000,
        learning_rate=0.04,
    ),
    "xgb_spatial_core_genw_a185_v4_control": BackboneSpec(
        run_id="xgb_spatial_core_genw_a185_v4_control",
        run_name="XGBoost Spatial Core Generation-Weighted A1.85 V4 Control",
        family="xgboost",
        objective="reg:absoluteerror",
        feature_family="spatial_core",
        max_estimators=1000,
        learning_rate=0.04,
    ),
}


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "catboost": catboost.__version__,
        "xgboost": xgboost.__version__,
    }


def training_code_hashes() -> dict[str, str]:
    paths = [
        Path(__file__),
        Path("features_gbdt_v2.py"),
        Path("train_gbdt_candidates_v2.py"),
        Path("validation_gbdt_v3.py"),
        Path("accelerator_config.py"),
    ]
    return {str(path): file_sha256(path) for path in paths}


def feature_schema_hash(columns: list[str]) -> str:
    return canonical_sha256(columns)


def generation_weights(actual: pd.Series | np.ndarray, target: str, alpha: float) -> np.ndarray:
    values = np.asarray(actual, dtype=float)
    cf = np.clip(values / CAPACITY_KWH[target], 0.0, 1.0)
    raw = 1.0 + alpha * cf
    mean = float(np.mean(raw))
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError(f"Invalid generation weight mean for {target}: {mean}")
    return (raw / mean).astype(float)


def actual_model_objective(model: Any, family: str) -> str:
    if family == "lightgbm":
        return str(model.booster_.params.get("objective"))
    if family == "catboost":
        return str(model.get_all_params().get("loss_function"))
    if family == "xgboost":
        return str(model.get_xgb_params().get("objective"))
    return "unknown"


def objective_matches(expected: str, actual: str, family: str) -> bool:
    if family == "lightgbm":
        aliases = {
            "regression_l1": {"regression_l1", "l1", "absolute"},
            "regression": {"regression", "regression_l2", "l2"},
            "huber": {"huber"},
        }
        return actual in aliases.get(expected, {expected})
    return expected.lower() == actual.lower()


def expected_feature_hashes(bundle: Any, feature_family: str) -> tuple[dict[str, str], dict[str, int]]:
    hashes = {}
    counts = {}
    for target in TARGET_COLS:
        columns = list(select_feature_frame(bundle.x_train[target], feature_family).columns)
        hashes[target] = feature_schema_hash(columns)
        counts[target] = len(columns)
    return hashes, counts


def candidate_signature(spec: BackboneSpec, bundle: Any) -> tuple[str, dict[str, Any]]:
    feature_hashes, feature_counts = expected_feature_hashes(bundle, spec.feature_family)
    payload = {
        "candidate": asdict(spec),
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hashes": feature_hashes,
        "feature_counts": feature_counts,
        "random_state": RANDOM_STATE,
        "software_versions": software_versions(),
        "training_code_hashes": training_code_hashes(),
    }
    return canonical_sha256(payload), payload


def strict_config_matches(path: Path, signature: str) -> bool:
    if not path.exists():
        return False
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return config.get("artifact_signature") == signature


def candidate_paths(spec: BackboneSpec, output_root: Path) -> dict[str, Path]:
    model_dir = output_root / f"{spec.run_id}_models"
    return {
        "model_dir": model_dir,
        "submit": output_root / f"{spec.run_id}_submit.csv",
        "oof": model_dir / "oof_predictions.csv",
        "validation_predictions": model_dir / "validation_predictions.csv",
        "fold_metrics": model_dir / "fold_metrics.csv",
        "validation_metrics": model_dir / "validation_metrics.csv",
        "config": model_dir / "candidate_config.json",
    }


def candidate_description(spec: BackboneSpec, validation_metrics: pd.DataFrame, fold_metrics: pd.DataFrame) -> str:
    robust = float(fold_metrics["official_score"].mean() - 0.3 * fold_metrics["official_score"].std(ddof=0))
    return f"""이 run은 GBDT v3 Spatial backbone paired validation 후보입니다.

핵심 설정:
- family: `{spec.family}`
- objective: `{spec.objective}`
- feature backbone: `{spec.feature_family}`
- generation weight: `1 + {spec.generation_alpha:.2f} * capacity_factor`, fold-train 평균 1로 정규화
- validation: `{FOLD_SCHEMA_VERSION}` target별 rolling 3-fold
- target: capacity factor
- 최종 모델: 사용 가능한 전체 label로 재학습
- clip: `{spec.clip_policy}`

로컬 OOF 요약:
- 평균 target score: {float(validation_metrics['official_score'].mean()):.6f}
- 평균 MAE: {float(validation_metrics['mae'].mean()):.2f} kWh
- fold robust score: {robust:.6f}

이 값은 hidden test 점수가 아니며 Spatial full backbone 채택 여부를 판정하기 위한 local rolling OOF 결과입니다.
"""


def load_candidate_result(spec: BackboneSpec, paths: dict[str, Path]) -> dict[str, Any]:
    validation_metrics = pd.read_csv(paths["validation_metrics"], encoding="utf-8-sig")
    fold_metrics = pd.read_csv(paths["fold_metrics"], encoding="utf-8-sig")
    run = create_run_report(
        prediction_path=paths["submit"],
        run_id=spec.run_id,
        run_name=spec.run_name,
        validation_metrics_path=paths["validation_metrics"],
        validation_predictions_path=paths["validation_predictions"],
        model_name=spec.run_name,
        model_version=spec.run_id,
        model_description=candidate_description(spec, validation_metrics, fold_metrics),
    )
    return {
        "run": run,
        "validation_metrics": validation_metrics,
        "fold_metrics": fold_metrics,
        "paths": {key: str(value) for key, value in paths.items()},
    }


def train_candidate(spec: BackboneSpec, bundle: Any, output_root: Path) -> dict[str, Any]:
    paths = candidate_paths(spec, output_root)
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    signature, signature_payload = candidate_signature(spec, bundle)
    required = [
        paths["submit"],
        paths["oof"],
        paths["validation_predictions"],
        paths["fold_metrics"],
        paths["validation_metrics"],
        paths["config"],
    ]
    if all(path.exists() for path in required) and strict_config_matches(paths["config"], signature):
        print(f"{spec.run_id}: reusing strict-signature artifact", flush=True)
        return load_candidate_result(spec, paths)

    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    sample_submission = read_csv(DATA_DIR / "sample_submission.csv")
    expected_keys = expected_oof_keys(labels)
    expected_key_hash = oof_key_fingerprint(expected_keys)
    model_spec = spec.model_spec()
    oof_rows: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, Any]] = []
    final_predictions = sample_submission[["forecast_id", "forecast_kst_dtm"]].copy()
    raw_final_predictions = sample_submission[["forecast_id", "forecast_kst_dtm"]].copy()
    final_n_estimators: dict[str, int] = {}
    selected_columns: dict[str, list[str]] = {}
    actual_objectives: dict[str, str] = {}

    for target in TARGET_COLS:
        x_train = select_feature_frame(bundle.x_train[target], spec.feature_family)
        x_test = coerce_numeric_frame(bundle.x_test[target].loc[:, x_train.columns])
        selected_columns[target] = list(x_train.columns)
        target_iterations: list[int] = []

        for fold in [item for item in rolling_fold_definitions() if item.target == target]:
            train_mask, valid_mask = fold_masks(labels, fold)
            y_fit_kwh = labels.loc[train_mask, target]
            y_valid_kwh = labels.loc[valid_mask, target]
            model = fit_model(
                model_spec,
                target,
                x_train.loc[train_mask],
                y_fit_kwh / CAPACITY_KWH[target],
                x_train.loc[valid_mask],
                y_valid_kwh / CAPACITY_KWH[target],
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=generation_weights(y_fit_kwh, target, spec.generation_alpha),
                sample_weight_valid=generation_weights(y_valid_kwh, target, spec.generation_alpha),
            )
            actual_objective = actual_model_objective(model, spec.family)
            if not objective_matches(spec.objective, actual_objective, spec.family):
                raise ValueError(
                    f"{spec.run_id} {target} {fold.fold_id}: objective mismatch "
                    f"expected={spec.objective} actual={actual_objective}"
                )
            actual_objectives[target] = actual_objective
            iteration = best_iteration(model, spec.max_estimators)
            target_iterations.append(iteration)
            pred_cf_raw = np.asarray(model.predict(x_train.loc[valid_mask]), dtype=float)
            pred_raw = pred_cf_raw * CAPACITY_KWH[target]
            pred = clip_kwh(pred_raw, target, spec.clip_policy)
            frame = prediction_frame(
                labels,
                target,
                valid_mask,
                pred,
                fold.fold_id,
                pred_raw_kwh=pred_raw,
                pred_cf_raw=pred_cf_raw,
            )
            oof_rows.append(frame)
            metrics = metrics_from_predictions(target, frame)
            fold_metric_rows.append(
                {
                    "candidate": spec.run_id,
                    "target": target,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": int(iteration),
                    "weighted_eval_mae_cf": float(
                        np.average(
                            np.abs(pred_cf_raw - y_valid_kwh.to_numpy(dtype=float) / CAPACITY_KWH[target]),
                            weights=generation_weights(y_valid_kwh, target, spec.generation_alpha),
                        )
                    ),
                    "one_minus_nmae": metrics["official_one_minus_nmae"],
                    "ficr": metrics["official_ficr"],
                    **metrics,
                }
            )
            print(
                f"{spec.run_id} {target} {fold.fold_id}: "
                f"score={metrics['official_score']:.6f} mae={metrics['mae']:.1f} iter={iteration}",
                flush=True,
            )

        final_iteration = max(80, int(np.median(target_iterations)))
        final_n_estimators[target] = final_iteration
        full_mask = labels[target].notna()
        final_y_kwh = labels.loc[full_mask, target]
        final_model = fit_model(
            model_spec,
            target,
            x_train.loc[full_mask],
            final_y_kwh / CAPACITY_KWH[target],
            None,
            None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=generation_weights(final_y_kwh, target, spec.generation_alpha),
        )
        final_objective = actual_model_objective(final_model, spec.family)
        if not objective_matches(spec.objective, final_objective, spec.family):
            raise ValueError(f"{spec.run_id} {target}: final objective mismatch {final_objective}")
        pred_test_cf = np.asarray(final_model.predict(x_test), dtype=float)
        pred_test_raw = pred_test_cf * CAPACITY_KWH[target]
        final_predictions[target] = clip_kwh(pred_test_raw, target, spec.clip_policy)
        raw_final_predictions[target] = pred_test_raw
        save_model(final_model, model_spec, paths["model_dir"] / target)

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(["target", "fold_id", "forecast_kst_dtm"])
    assert_oof_keys(oof, expected_keys)
    actual_key_hash = oof_key_fingerprint(oof)
    if actual_key_hash != expected_key_hash:
        raise ValueError(f"{spec.run_id}: OOF fingerprint mismatch")
    fold_metrics = pd.DataFrame(fold_metric_rows)
    validation_metrics = aggregate_target_metrics(fold_metrics, oof, final_n_estimators)

    oof.to_csv(paths["oof"], index=False, encoding="utf-8-sig")
    oof.to_csv(paths["validation_predictions"], index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(paths["fold_metrics"], index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(paths["validation_metrics"], index=False, encoding="utf-8-sig")
    final_predictions.to_csv(paths["submit"], index=False, encoding="utf-8-sig")
    raw_final_predictions.to_csv(paths["model_dir"] / "test_raw_predictions.csv", index=False, encoding="utf-8-sig")
    for target, columns in selected_columns.items():
        pd.Series(columns, name="feature").to_csv(
            paths["model_dir"] / f"feature_schema_{target}.csv", index=False, encoding="utf-8-sig"
        )

    if final_predictions[TARGET_COLS].isna().any().any():
        raise ValueError(f"{spec.run_id}: submission contains NaN")
    for target in TARGET_COLS:
        if (final_predictions[target] < -EPS).any() or (final_predictions[target] > CAPACITY_KWH[target] + EPS).any():
            raise ValueError(f"{spec.run_id}: prediction outside capacity clip for {target}")

    config = {
        **signature_payload,
        "artifact_signature": signature,
        "run_id": spec.run_id,
        "git_commit": git_commit(),
        "oof_key_fingerprint": actual_key_hash,
        "actual_model_objectives": actual_objectives,
        "final_n_estimators": final_n_estimators,
        "created_at_utc": utc_now_string(),
    }
    paths["config"].write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return load_candidate_result(spec, paths)


def legacy_protocol_rows(expected_keys: pd.DataFrame) -> list[dict[str, Any]]:
    run_ids = [
        "lgb_spatial_l1_v2",
        "lgb_spatial_l1_v2_hardened",
        "cat_spatial_mae_v2",
        "cat_spatial_mae_v2_hardened",
        "xgb_spatial_abs_v2",
        "xgb_spatial_abs_v2_hardened",
    ]
    expected_hash = oof_key_fingerprint(expected_keys)
    rows = []
    for run_id in run_ids:
        model_dir = DATA_DIR / f"{run_id}_models"
        oof_path = model_dir / "oof_predictions.csv"
        config_path = model_dir / "candidate_config.json"
        row: dict[str, Any] = {"run_id": run_id, "oof_exists": oof_path.exists(), "config_exists": config_path.exists()}
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            row["declared_fold_schema"] = config.get("fold_schema_version")
            row["declared_objective"] = config.get("objective")
        else:
            row["declared_fold_schema"] = None
            row["declared_objective"] = None
        if oof_path.exists():
            oof = pd.read_csv(oof_path, encoding="utf-8-sig")
            row["oof_rows"] = int(len(oof))
            row["oof_key_fingerprint"] = oof_key_fingerprint(oof)
            row["oof_key_match"] = row["oof_key_fingerprint"] == expected_hash
        else:
            row["oof_rows"] = 0
            row["oof_key_fingerprint"] = None
            row["oof_key_match"] = False
        rows.append(row)
    return rows


def write_analysis_run(run: dict[str, Any], report_text: str) -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"{run['run_id']}_report_ko.md"
    report_path.write_text(report_text, encoding="utf-8")
    run["report_path"] = str(report_path)
    run["report_ko_path"] = str(report_path)
    run["report_markdown"] = report_text
    run["report_markdown_ko"] = report_text
    run_path = ANALYSIS_DIR / f"{run['run_id']}.json"
    run["run_json_path"] = str(run_path)
    run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run_integrity_audit(bundle: Any) -> dict[str, Any]:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    fold_plan = fold_plan_frame(labels)
    expected_keys = expected_oof_keys(labels)
    expected_hash = oof_key_fingerprint(expected_keys)
    fold_plan_path = ANALYSIS_DIR / "gbdt_v3_integrity_fold_plan.csv"
    protocol_path = ANALYSIS_DIR / "gbdt_v3_integrity_legacy_protocol.csv"
    objective_path = ANALYSIS_DIR / "gbdt_v3_integrity_objective_audit.csv"
    artifact_dir = REPORT_DIR / "analysis_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    feature_audit_path = artifact_dir / "gbdt_v3_integrity_feature_audit.json"
    fold_plan.to_csv(fold_plan_path, index=False, encoding="utf-8-sig")
    protocol_rows = legacy_protocol_rows(expected_keys)
    pd.DataFrame(protocol_rows).to_csv(protocol_path, index=False, encoding="utf-8-sig")
    feature_audit_path.write_text(json.dumps(bundle.audit, ensure_ascii=False, indent=2), encoding="utf-8")

    target = "kpx_group_1"
    fold = next(item for item in rolling_fold_definitions() if item.target == target and item.fold_id == "G12-F1")
    train_mask, valid_mask = fold_masks(labels, fold)
    x_train = select_feature_frame(bundle.x_train[target], "spatial_full_hardened")
    objective_rows = []
    predictions = {}
    audit_specs = [
        ("lgb_spatial_l2_audit_v3", "regression", None),
        ("lgb_spatial_huber_default_audit_v3", "huber", None),
        ("lgb_spatial_huber_a020_audit_v3", "huber", 0.20),
    ]
    for run_id, objective, huber_alpha in audit_specs:
        spec = V2CandidateSpec(
            run_id=run_id,
            run_name=run_id,
            family="lightgbm",
            objective=objective,
            model_version=run_id,
            max_estimators=500,
            learning_rate=0.035,
            feature_family="spatial_full_hardened",
        )
        if huber_alpha is None:
            model = fit_model(
                spec,
                target,
                x_train.loc[train_mask],
                labels.loc[train_mask, target] / CAPACITY_KWH[target],
                x_train.loc[valid_mask],
                labels.loc[valid_mask, target] / CAPACITY_KWH[target],
                n_estimators=500,
                early_stopping=True,
            )
        else:
            model = make_model(spec, target, n_estimators=500, early_stopping=True)
            model.set_params(alpha=huber_alpha)
            model.fit(
                x_train.loc[train_mask],
                labels.loc[train_mask, target] / CAPACITY_KWH[target],
                eval_set=[
                    (
                        x_train.loc[valid_mask],
                        labels.loc[valid_mask, target] / CAPACITY_KWH[target],
                    )
                ],
                eval_metric="mae",
                callbacks=[lightgbm.early_stopping(80, verbose=False)],
            )
        actual_objective = actual_model_objective(model, "lightgbm")
        pred = np.asarray(model.predict(x_train.loc[valid_mask]), dtype=np.float64)
        prediction_key = objective if huber_alpha is None else f"{objective}_alpha_{huber_alpha:.2f}"
        predictions[prediction_key] = pred
        metrics = official_group_metrics(
            target,
            labels.loc[valid_mask, target].to_numpy(dtype=float),
            clip_kwh(pred * CAPACITY_KWH[target], target),
        )
        objective_rows.append(
            {
                "candidate": run_id,
                "family": "lightgbm",
                "feature_family": "spatial_full_hardened",
                "objective": objective,
                "objective_parameters": "default" if huber_alpha is None else f"alpha={huber_alpha:.2f}",
                "actual_objective": actual_objective,
                "objective_match": objective_matches(objective, actual_objective, "lightgbm"),
                "prediction_sha256": bytes_sha256(pred.tobytes()),
                "tree_sha256": bytes_sha256(model.booster_.model_to_string().encode("utf-8")),
                "best_iteration": int(best_iteration(model, 500)),
                "mean_score": float(metrics["official_score"]),
                "fold_robust_score": float(metrics["official_score"]),
                "mean_mae": float(metrics["mae"]),
                "fold_score_std": 0.0,
                "clip_policy": "capacity",
            }
        )

    objective_df = pd.DataFrame(objective_rows)
    default_max_abs_diff = float(np.max(np.abs(predictions["regression"] - predictions["huber"])))
    corrected_max_abs_diff = float(
        np.max(np.abs(predictions["regression"] - predictions["huber_alpha_0.20"]))
    )
    corrected_prediction_differs = objective_df.loc[
        objective_df["candidate"].isin(["lgb_spatial_l2_audit_v3", "lgb_spatial_huber_a020_audit_v3"]),
        "prediction_sha256",
    ].nunique() == 2
    trees_differ = objective_df["tree_sha256"].nunique() >= 2
    objective_passed = bool(
        objective_df["objective_match"].all()
        and corrected_prediction_differs
        and trees_differ
        and corrected_max_abs_diff > 0.0
    )
    objective_df["l2_default_huber_max_abs_prediction_diff"] = default_max_abs_diff
    objective_df["l2_corrected_huber_max_abs_prediction_diff"] = corrected_max_abs_diff
    objective_df.to_csv(objective_path, index=False, encoding="utf-8-sig")

    hardening_passed = all(bool(item["passed"]) for item in bundle.audit.get("hardening_checks", []))
    protocol_passed = all(bool(item["oof_key_match"]) for item in protocol_rows)
    integrity_passed = bool(objective_passed and hardening_passed and protocol_passed)
    summary = {
        "passed": integrity_passed,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "expected_oof_rows": int(len(expected_keys)),
        "expected_oof_key_fingerprint": expected_hash,
        "legacy_protocol_passed": protocol_passed,
        "feature_hardening_passed": hardening_passed,
        "objective_audit_passed": objective_passed,
        "l2_default_huber_max_abs_prediction_diff": default_max_abs_diff,
        "l2_corrected_huber_max_abs_prediction_diff": corrected_max_abs_diff,
    }
    report = "\n".join(
        [
            "# GBDT V3 Phase 0 무결성 감사",
            "",
            "## 결론",
            f"- 전체 gate: `{'PASS' if integrity_passed else 'FAIL'}`",
            f"- fold schema: `{FOLD_SCHEMA_VERSION}`",
            f"- expected OOF rows: `{len(expected_keys)}`",
            f"- legacy 6개 후보 OOF key 일치: `{'PASS' if protocol_passed else 'FAIL'}`",
            f"- feature hardening checks: `{'PASS' if hardening_passed else 'FAIL'}`",
            f"- LightGBM objective 경로와 corrected Huber 분리: `{'PASS' if objective_passed else 'FAIL'}`",
            f"- L2/default Huber 최대 prediction 차이: `{default_max_abs_diff:.10f}`",
            f"- L2/Huber alpha=0.20 최대 prediction 차이: `{corrected_max_abs_diff:.10f}`",
            "",
            "## Objective 감사",
            "| candidate | expected | parameters | actual | match | prediction hash | tree hash | best iteration |",
            "|---|---|---|---|---|---|---|---:|",
            *[
                f"| {row['candidate']} | {row['objective']} | {row['objective_parameters']} | {row['actual_objective']} | "
                f"{row['objective_match']} | {row['prediction_sha256'][:12]} | {row['tree_sha256'][:12]} | "
                f"{row['best_iteration']} |"
                for row in objective_rows
            ],
            "",
            "## 해석",
            "- 기존 v2 L2/default Huber가 동일한 원인은 capacity-factor residual 범위에서 기본 Huber alpha=0.9가 L2처럼 동작했기 때문입니다.",
            "- alpha=0.20 Huber가 L2와 다른 prediction을 생성하는지 확인해 objective 전달 경로를 검증했습니다.",
            "- 기존 default Huber artifact는 diversity 후보로 재사용하지 않습니다.",
            "- 모든 신규 후보는 동일 OOF key fingerprint와 strict artifact signature를 만족해야 재사용됩니다.",
            "- 보고서의 검증 설명은 candidate config에서 생성하며 단일 2024 holdout 고정 문구를 사용하지 않습니다.",
            "",
        ]
    )
    run = {
        "run_id": "gbdt_v3_integrity_audit",
        "run_name": "GBDT V3 Phase 0 무결성 감사",
        "run_type": "analysis",
        "analysis_type": "gbdt_candidates_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": "V3 학습 전 fold, OOF key, feature hardening, objective 전달 경로를 검증했습니다.",
        "summary": {"best_candidate": objective_rows[0]["candidate"], **summary},
        "summary_cards": [
            {"label": "Gate", "value": "PASS" if integrity_passed else "FAIL", "note": "Phase 0", "format": "text"},
            {"label": "OOF Rows", "value": int(len(expected_keys)), "note": FOLD_SCHEMA_VERSION, "format": "number"},
            {"label": "Protocol", "value": "PASS" if protocol_passed else "FAIL", "note": "legacy key audit", "format": "text"},
            {"label": "L2/Huber", "value": "DISTINCT" if objective_passed else "FAIL", "note": "forced retrain", "format": "text"},
        ],
        "candidate_summary": objective_rows,
        "fold_metrics": [],
        "integrity_summary": summary,
        "artifacts": {
            "fold_plan_csv_path": str(fold_plan_path),
            "legacy_protocol_csv_path": str(protocol_path),
            "objective_audit_csv_path": str(objective_path),
            "feature_audit_json_path": str(feature_audit_path),
        },
    }
    write_analysis_run(run, report)
    build_dashboard()
    if not integrity_passed:
        raise RuntimeError(f"Phase 0 integrity audit failed: {summary}")
    return summary


def summarize_candidate(result: dict[str, Any]) -> dict[str, Any]:
    run_id = result["run"]["run_id"]
    spec = CANDIDATES[run_id]
    validation_metrics = result["validation_metrics"]
    fold_metrics = result["fold_metrics"]
    return {
        "candidate": run_id,
        "family": spec.family,
        "feature_family": spec.feature_family,
        "objective": spec.objective,
        "clip_policy": spec.clip_policy,
        "generation_alpha": spec.generation_alpha,
        "feature_count": int(
            json.loads(Path(result["paths"]["config"]).read_text(encoding="utf-8"))["feature_counts"]["kpx_group_1"]
        ),
        "mean_score": float(validation_metrics["official_score"].mean()),
        "mean_mae": float(validation_metrics["mae"].mean()),
        "fold_score_mean": float(fold_metrics["official_score"].mean()),
        "fold_score_std": float(fold_metrics["official_score"].std(ddof=0)),
        "fold_robust_score": float(
            fold_metrics["official_score"].mean() - 0.3 * fold_metrics["official_score"].std(ddof=0)
        ),
        "submit_path": result["paths"]["submit"],
        "oof_predictions_path": result["paths"]["oof"],
    }


def target_robust_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        run_id = result["run"]["run_id"]
        spec = CANDIDATES[run_id]
        fold_metrics = result["fold_metrics"]
        for target in TARGET_COLS:
            part = fold_metrics[fold_metrics["target"].eq(target)]
            rows.append(
                {
                    "candidate": run_id,
                    "family": spec.family,
                    "feature_family": spec.feature_family,
                    "target": target,
                    "score_mean": float(part["official_score"].mean()),
                    "score_std": float(part["official_score"].std(ddof=0)),
                    "robust_score": float(part["official_score"].mean() - 0.3 * part["official_score"].std(ddof=0)),
                }
            )
    return rows


def uniform_reference_rows() -> list[dict[str, Any]]:
    refs = {
        "lgb_spatial_l1_v2": ("lightgbm", "spatial_full"),
        "lgb_spatial_l1_v2_hardened": ("lightgbm", "spatial_full_hardened"),
        "lgb_spatial_core_l1_v2": ("lightgbm", "spatial_core"),
        "lgb_gfs_plus_disagreement_l1_v2": ("lightgbm", "gfs_plus_disagreement"),
        "cat_spatial_mae_v2": ("catboost", "spatial_full"),
        "cat_spatial_mae_v2_hardened": ("catboost", "spatial_full_hardened"),
        "xgb_spatial_abs_v2": ("xgboost", "spatial_full"),
        "xgb_spatial_abs_v2_hardened": ("xgboost", "spatial_full_hardened"),
    }
    rows = []
    for run_id, (family, feature_family) in refs.items():
        fold_path = DATA_DIR / f"{run_id}_models" / "fold_metrics.csv"
        metric_path = DATA_DIR / f"{run_id}_models" / "validation_metrics.csv"
        if not fold_path.exists() or not metric_path.exists():
            continue
        folds = pd.read_csv(fold_path, encoding="utf-8-sig")
        metrics = pd.read_csv(metric_path, encoding="utf-8-sig")
        rows.append(
            {
                "candidate": run_id,
                "family": family,
                "feature_family": feature_family,
                "mean_score": float(metrics["official_score"].mean()),
                "mean_mae": float(metrics["mae"].mean()),
                "fold_score_std": float(folds["official_score"].std(ddof=0)),
                "fold_robust_score": float(folds["official_score"].mean() - 0.3 * folds["official_score"].std(ddof=0)),
            }
        )
    return rows


def select_backbone_decisions(
    summary: pd.DataFrame,
    families: tuple[str, ...] = ("lightgbm", "catboost", "xgboost"),
) -> list[dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    full_families = {"spatial_full", "spatial_full_hardened"}
    for family in families:
        part = summary[summary["family"].eq(family)].sort_values("fold_robust_score", ascending=False)
        full = part[part["feature_family"].isin(full_families)]
        controls = part[~part["feature_family"].isin(full_families)]
        if part.empty or full.empty:
            decisions.append(
                {
                    "family": family,
                    "winner": None if part.empty else str(part.iloc[0]["candidate"]),
                    "selected_backbone": None,
                    "best_full_robust": None,
                    "best_control": None if controls.empty else str(controls.iloc[0]["candidate"]),
                    "best_control_robust": None if controls.empty else float(controls.iloc[0]["fold_robust_score"]),
                    "delta_full_vs_control": None,
                    "spatial_full_supported": False,
                    "gate_status": "INCOMPLETE",
                }
            )
            continue
        winner = part.iloc[0]
        best_full = full.iloc[0]
        best_control = None if controls.empty else controls.iloc[0]
        delta_vs_control = (
            None
            if best_control is None
            else float(best_full["fold_robust_score"] - best_control["fold_robust_score"])
        )
        gate_status = "INCOMPLETE" if best_control is None else ("PASS" if delta_vs_control >= -0.0005 else "FAIL")
        decisions.append(
            {
                "family": family,
                "winner": str(winner["candidate"]),
                "selected_backbone": str(best_full["feature_family"]),
                "best_full_robust": float(best_full["fold_robust_score"]),
                "best_control": None if best_control is None else str(best_control["candidate"]),
                "best_control_robust": None if best_control is None else float(best_control["fold_robust_score"]),
                "delta_full_vs_control": delta_vs_control,
                "spatial_full_supported": gate_status == "PASS",
                "gate_status": gate_status,
            }
        )
    return decisions


def create_backbone_summary(results: list[dict[str, Any]], integrity: dict[str, Any]) -> dict[str, Any]:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = [summarize_candidate(result) for result in results]
    summary = pd.DataFrame(summary_rows).sort_values("fold_robust_score", ascending=False)
    folds = pd.concat([result["fold_metrics"] for result in results], ignore_index=True)
    target_rows = target_robust_rows(results)
    target_df = pd.DataFrame(target_rows)
    reference_df = pd.DataFrame(uniform_reference_rows())

    decisions = select_backbone_decisions(summary)
    overall_supported = bool(all(row["gate_status"] == "PASS" for row in decisions))
    overall_status = "PASS" if overall_supported else (
        "INCOMPLETE" if any(row["gate_status"] == "INCOMPLETE" for row in decisions) else "FAIL"
    )
    best = summary.iloc[0]

    summary_path = ANALYSIS_DIR / "gbdt_v3_backbone_gate_summary.csv"
    fold_path = ANALYSIS_DIR / "gbdt_v3_backbone_gate_fold_metrics.csv"
    target_path = ANALYSIS_DIR / "gbdt_v3_backbone_gate_target_robust.csv"
    decision_path = ANALYSIS_DIR / "gbdt_v3_backbone_gate_decisions.csv"
    reference_path = ANALYSIS_DIR / "gbdt_v3_backbone_gate_uniform_references.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    folds.to_csv(fold_path, index=False, encoding="utf-8-sig")
    target_df.to_csv(target_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(decisions).to_csv(decision_path, index=False, encoding="utf-8-sig")
    reference_df.to_csv(reference_path, index=False, encoding="utf-8-sig")

    lines = [
        "# GBDT V3 Spatial Full Backbone 검정",
        "",
        "## 결론",
        f"- Spatial full 공통 backbone gate: `{overall_status}`",
        f"- 비교 조건: generation weighting `alpha={GENERATION_ALPHA:.2f}`, 동일 rolling 3-fold",
        f"- 최고 후보: `{best['candidate']}`",
        f"- 최고 robust score: `{best['fold_robust_score']:.6f}`",
        "",
        "## 후보 결과",
        "| candidate | family | backbone | features | mean score | robust score | mean MAE | fold std |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        lines.append(
            f"| {row['candidate']} | {row['family']} | {row['feature_family']} | {row['feature_count']} | "
            f"{row['mean_score']:.6f} | {row['fold_robust_score']:.6f} | {row['mean_mae']:.2f} | "
            f"{row['fold_score_std']:.6f} |"
        )
    lines.extend(["", "## Family별 결정", "| family | selected backbone | best full robust | control | delta | gate |", "|---|---|---:|---|---:|---|"])
    for row in decisions:
        control = row["best_control"] or "N/A"
        delta = "N/A" if row["delta_full_vs_control"] is None else f"{row['delta_full_vs_control']:.6f}"
        lines.append(
            f"| {row['family']} | {row['selected_backbone'] or 'N/A'} | "
            f"{'N/A' if row['best_full_robust'] is None else format(row['best_full_robust'], '.6f')} | "
            f"{control} | {delta} | {row['gate_status']} |"
        )
    lines.extend(
        [
            "",
            "## 판정 방법",
            "- LightGBM은 Spatial full/basic, hardened와 spatial-core, GFS+disagreement control을 같은 weighting으로 비교했습니다.",
            "- CatBoost와 XGBoost도 full/basic, hardened와 spatial-core control을 같은 weighting으로 비교했습니다.",
            "- 기존 uniform-weight 결과는 참고표로만 저장했고 gate 판정은 새 generation-weighted OOF를 사용했습니다.",
            "- control이 full보다 0.0005를 초과해 우세하면 공통 backbone을 강제하지 않습니다.",
            "",
            "## 다음 단계",
            "- PASS이면 family별 선택된 Spatial full schema를 v3 weighting sweep의 고정 backbone으로 사용합니다.",
            "- target별 결과가 다르면 Group 3 단계에서 target-specific schema를 다시 비교합니다.",
            "- 이 결과는 hidden test 점수가 아닙니다.",
            "",
        ]
    )
    report = "\n".join(lines)
    run = {
        "run_id": "gbdt_v3_backbone_gate",
        "run_name": "GBDT V3 Spatial Full Backbone 검정",
        "run_type": "analysis",
        "analysis_type": "gbdt_candidates_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": "동일 generation weighting과 rolling OOF에서 Spatial full backbone을 paired comparison했습니다.",
        "summary": {
            "candidate_count": int(len(summary)),
            "best_candidate": str(best["candidate"]),
            "best_robust_score": float(best["fold_robust_score"]),
            "best_mean_score": float(best["mean_score"]),
            "best_mean_mae": float(best["mean_mae"]),
            "spatial_full_supported": overall_supported,
        },
        "summary_cards": [
            {"label": "Backbone Gate", "value": overall_status, "note": "Spatial full", "format": "text"},
            {"label": "Candidates", "value": int(len(summary)), "note": "paired OOF", "format": "number"},
            {"label": "Best", "value": str(best["candidate"]), "note": "robust score", "format": "text"},
            {"label": "Best Robust", "value": float(best["fold_robust_score"]), "note": "mean - 0.3*std", "format": "number"},
        ],
        "candidate_summary": summary.to_dict(orient="records"),
        "fold_metrics": folds.to_dict(orient="records"),
        "target_robust": target_rows,
        "backbone_decisions": decisions,
        "integrity_summary": integrity,
        "uniform_reference": reference_df.to_dict(orient="records"),
        "artifacts": {
            "candidate_summary_csv_path": str(summary_path),
            "fold_metrics_csv_path": str(fold_path),
            "target_robust_csv_path": str(target_path),
            "decision_csv_path": str(decision_path),
            "uniform_reference_csv_path": str(reference_path),
        },
    }
    write_analysis_run(run, report)
    return run


def parse_candidates(value: str) -> list[str]:
    if value == "all":
        return list(CANDIDATES)
    selected = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in selected if item not in CANDIDATES]
    if unknown:
        raise ValueError(f"Unknown candidates: {unknown}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GBDT v3 Phase 0 and Spatial full backbone gate.")
    parser.add_argument("--candidates", default="all", help="'all' or comma-separated v3 candidate ids")
    parser.add_argument("--output-root", default=str(DATA_DIR))
    parser.add_argument("--skip-integrity-audit", action="store_true")
    parser.add_argument("--audit-only", action="store_true", help="Run Phase 0 integrity audit without candidates")
    parser.add_argument("--summary-only", action="store_true", help="Rebuild the gate summary from saved candidates")
    args = parser.parse_args()

    selected = parse_candidates(args.candidates)
    if args.summary_only:
        results = [load_candidate_result(CANDIDATES[candidate], candidate_paths(CANDIDATES[candidate], Path(args.output_root))) for candidate in selected]
        integrity_path = ANALYSIS_DIR / "gbdt_v3_integrity_audit.json"
        if not integrity_path.exists():
            raise FileNotFoundError(f"Missing local integrity audit: {integrity_path}")
        integrity_run = json.loads(integrity_path.read_text(encoding="utf-8"))
        create_backbone_summary(results, integrity_run["integrity_summary"])
        build_dashboard()
        print(json.dumps({"summary_candidates": selected}, ensure_ascii=False), flush=True)
        return

    print("Building shared GBDT v2 feature bundle for v3 audit...", flush=True)
    bundle = build_feature_bundle(DATA_DIR, interpolate=False)
    integrity = (
        {"passed": True, "skipped": True, "reason": "explicit --skip-integrity-audit"}
        if args.skip_integrity_audit
        else run_integrity_audit(bundle)
    )
    if args.audit_only:
        print(json.dumps({"integrity": integrity, "trained_candidates": []}, ensure_ascii=False), flush=True)
        return
    results = []
    for candidate in selected:
        print(f"Training backbone candidate: {candidate}", flush=True)
        results.append(train_candidate(CANDIDATES[candidate], bundle, Path(args.output_root)))
    create_backbone_summary(results, integrity)
    build_dashboard()
    print(json.dumps({"integrity": integrity, "trained_candidates": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

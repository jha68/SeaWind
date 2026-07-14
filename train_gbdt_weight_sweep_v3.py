from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from catboost import Pool

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, build_feature_bundle, read_csv
from report_results import build_dashboard, create_run_report, json_safe as report_json_safe
from train_gbdt_backbone_v3 import (
    actual_model_objective,
    file_sha256,
    git_commit,
    objective_matches,
    software_versions,
)
from train_gbdt_candidates_v2 import (
    CandidateSpec as V2CandidateSpec,
    aggregate_target_metrics,
    best_iteration,
    clip_kwh,
    coerce_numeric_frame,
    fit_model,
    make_model,
    metrics_from_predictions,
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
    fold_schema_fingerprint,
    oof_key_fingerprint,
    rolling_fold_definitions,
)
from weights_gbdt_v3 import WeightPolicy, fit_weight_policy


V2_GENERATION_ANCHOR_ROBUST = 0.584187
DATA_DIR = Path("open")
REPORT_DIR = Path("reports")
ANALYSIS_DIR = REPORT_DIR / "analysis_runs"
RANDOM_STATE = 42
EPS = 1e-9


@dataclass(frozen=True)
class WeightSweepSpec:
    run_id: str
    run_name: str
    family: str
    objective: str
    feature_family: str
    max_estimators: int
    learning_rate: float
    policy: WeightPolicy
    reference_run_id: str | None = None
    regularization_profile: str = "default"
    clip_policy: str = "capacity"

    def weight_policy_name(self) -> str:
        if self.policy.kind == "generation":
            return f"generation_alpha_{self.policy.alpha:.2f}"
        if self.policy.kind == "official":
            return f"official_beta_{self.policy.beta:.2f}"
        return f"mixed_alpha_{self.policy.alpha:.2f}_beta_{self.policy.beta:.2f}"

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
            sample_weight_policy=self.weight_policy_name(),
            regularization_profile=self.regularization_profile,
        )


def _alpha_token(alpha: float) -> str:
    return f"{int(round(alpha * 100)):03d}"


def _beta_token(beta: float) -> str:
    return f"{int(round(beta * 100)):03d}"


def _generation_spec(family: str, alpha: float) -> WeightSweepSpec:
    settings = {
        "lightgbm": ("lgb", "LightGBM", "regression_l1", "spatial_full_hardened", 1400, 0.035, "spatial_l1"),
        "catboost": ("cat", "CatBoost", "MAE", "spatial_full", 900, 0.04, "spatial_mae"),
        "xgboost": ("xgb", "XGBoost", "reg:absoluteerror", "spatial_full", 1000, 0.04, "spatial_abs"),
    }
    prefix, label, objective, feature_family, max_estimators, learning_rate, model_token = settings[family]
    reference_ids = {
        "lightgbm": "lgb_spatial_full_hardened_genw_a185_v3",
        "catboost": "cat_spatial_full_genw_a185_v3",
        "xgboost": "xgb_spatial_full_genw_a185_v3",
    }
    token = _alpha_token(alpha)
    reference_run_id = reference_ids[family] if family != "catboost" and np.isclose(alpha, 1.85) else None
    return WeightSweepSpec(
        run_id=reference_run_id or f"{prefix}_{model_token}_genw_a{token}_v3",
        run_name=f"{label} {model_token} Generation Weight A{alpha:.2f} V3",
        family=family,
        objective=objective,
        feature_family=feature_family,
        max_estimators=max_estimators,
        learning_rate=learning_rate,
        policy=WeightPolicy(kind="generation", alpha=alpha),
        reference_run_id=reference_run_id,
    )


def _official_spec(beta: float) -> WeightSweepSpec:
    token = _beta_token(beta)
    return WeightSweepSpec(
        run_id=f"lgb_spatial_l1_official_b{token}_v3",
        run_name=f"LightGBM Spatial L1 Official Focus B{beta:.2f} V3",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="official", beta=beta),
    )


def _mixed_spec(alpha: float, beta: float) -> WeightSweepSpec:
    return WeightSweepSpec(
        run_id=f"lgb_spatial_l1_mixed_a{_alpha_token(alpha)}_b{_beta_token(beta)}_v3",
        run_name=f"LightGBM Spatial L1 Mixed Weight A{alpha:.2f} B{beta:.2f} V3",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=alpha, beta=beta),
    )


def coarse_candidate_specs() -> list[WeightSweepSpec]:
    specs = [
        *[_generation_spec("lightgbm", alpha) for alpha in (0.50, 1.00, 1.50, 1.85, 2.25)],
        *[_official_spec(beta) for beta in (0.10, 0.25, 0.50)],
        *[_generation_spec("catboost", alpha) for alpha in (1.00, 1.50, 1.85, 2.25)],
        *[_generation_spec("xgboost", alpha) for alpha in (1.00, 1.50, 1.85, 2.25)],
    ]
    if len({spec.run_id for spec in specs}) != len(specs):
        raise ValueError("Duplicate Phase 1 candidate run id")
    return specs


def fine_generation_specs(best_alpha: float) -> list[WeightSweepSpec]:
    return [_generation_spec("lightgbm", alpha) for alpha in (best_alpha - 0.25, best_alpha, best_alpha + 0.25)]


def mixed_candidate_specs(best_alpha: float, second_alpha: float) -> list[WeightSweepSpec]:
    specs = [
        _mixed_spec(best_alpha, 0.50),
        _mixed_spec(best_alpha, 0.25),
        _mixed_spec(second_alpha, 0.50),
    ]
    unique = unique_specs(specs)
    if len(unique) != len(specs):
        raise ValueError("Mixed candidate specs must have unique semantic keys")
    return unique


def robust_score(values: Iterable[float]) -> float:
    scores = np.asarray(list(values), dtype=float)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Robust score requires finite fold scores")
    return float(scores.mean() - 0.3 * scores.std(ddof=0))


def fit_fold_weights(
    train_actual: pd.Series | np.ndarray,
    valid_actual: pd.Series | np.ndarray,
    target: str,
    policy: WeightPolicy,
) -> tuple[np.ndarray, np.ndarray, float]:
    fitted = fit_weight_policy(train_actual, target, policy)
    return (
        fitted.transform(train_actual, target),
        fitted.transform(valid_actual, target),
        fitted.normalization_mean,
    )


def catboost_eval_pool(
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    sample_weight_valid: np.ndarray,
) -> Pool:
    return Pool(x_valid, label=y_valid, weight=sample_weight_valid)


def fit_weighted_model(
    spec: WeightSweepSpec,
    target: str,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_valid: pd.DataFrame | None,
    y_valid: pd.Series | None,
    n_estimators: int,
    early_stopping: bool,
    sample_weight_fit: np.ndarray,
    sample_weight_valid: np.ndarray | None = None,
) -> Any:
    model_spec = spec.model_spec()
    if spec.family != "catboost":
        return fit_model(
            model_spec,
            target,
            x_fit,
            y_fit,
            x_valid,
            y_valid,
            n_estimators=n_estimators,
            early_stopping=early_stopping,
            sample_weight_fit=sample_weight_fit,
            sample_weight_valid=sample_weight_valid,
        )
    model = make_model(model_spec, target, n_estimators=n_estimators, early_stopping=early_stopping)
    eval_set = None
    if early_stopping and x_valid is not None and y_valid is not None:
        if sample_weight_valid is None:
            raise ValueError("CatBoost weighted early stopping requires validation weights")
        eval_set = catboost_eval_pool(x_valid, y_valid, sample_weight_valid)
    model.fit(
        x_fit,
        y_fit,
        sample_weight=sample_weight_fit,
        eval_set=eval_set,
        use_best_model=eval_set is not None,
        verbose=False,
    )
    return model


def candidate_paths(spec: WeightSweepSpec, output_root: Path = DATA_DIR) -> dict[str, Path]:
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


def validate_reference_artifact(
    spec: WeightSweepSpec,
    output_root: Path = DATA_DIR,
) -> dict[str, Path]:
    if spec.reference_run_id is None or spec.run_id != spec.reference_run_id:
        raise ValueError(f"{spec.run_id} is not a reference candidate")
    paths = candidate_paths(spec, output_root)
    required = [
        paths["submit"],
        paths["oof"],
        paths["validation_predictions"],
        paths["fold_metrics"],
        paths["validation_metrics"],
        paths["config"],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing reference artifacts for {spec.run_id}: {missing}")
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    candidate = config.get("candidate", {})
    expected = {
        "run_id": spec.run_id,
        "family": spec.family,
        "objective": spec.objective,
        "feature_family": spec.feature_family,
        "generation_alpha": spec.policy.alpha,
    }
    mismatches = {
        key: (candidate.get(key), value)
        for key, value in expected.items()
        if candidate.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Reference config mismatch for {spec.run_id}: {mismatches}")
    if config.get("fold_schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError(f"Reference fold schema mismatch for {spec.run_id}")
    if config.get("fold_schema_fingerprint") != fold_schema_fingerprint():
        raise ValueError(f"Reference fold fingerprint mismatch for {spec.run_id}")
    oof = pd.read_csv(paths["oof"], encoding="utf-8-sig")
    if config.get("oof_key_fingerprint") != oof_key_fingerprint(oof):
        raise ValueError(f"Reference OOF fingerprint mismatch for {spec.run_id}")
    return paths


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def training_code_hashes() -> dict[str, str]:
    paths = [
        Path(__file__),
        Path("weights_gbdt_v3.py"),
        Path("features_gbdt_v2.py"),
        Path("train_gbdt_candidates_v2.py"),
        Path("validation_gbdt_v3.py"),
        Path("accelerator_config.py"),
    ]
    return {str(path): file_sha256(path) for path in paths}


def expected_feature_hashes(bundle: Any, feature_family: str) -> tuple[dict[str, str], dict[str, int]]:
    hashes: dict[str, str] = {}
    counts: dict[str, int] = {}
    for target in TARGET_COLS:
        columns = list(select_feature_frame(bundle.x_train[target], feature_family).columns)
        hashes[target] = canonical_sha256(columns)
        counts[target] = len(columns)
    return hashes, counts


def candidate_signature(spec: WeightSweepSpec, bundle: Any) -> tuple[str, dict[str, Any]]:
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


def policy_description(policy: WeightPolicy) -> str:
    if policy.kind == "generation":
        return f"generation `1 + {policy.alpha:.2f} * capacity_factor`"
    if policy.kind == "official":
        return f"official-focus `beta={policy.beta:.2f}`"
    return f"mixed generation `alpha={policy.alpha:.2f}` x official-focus `beta={policy.beta:.2f}`"


def candidate_description(
    spec: WeightSweepSpec,
    validation_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> str:
    score = robust_score(fold_metrics["official_score"])
    return f"""이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `{spec.family}` / `{spec.objective}`
- feature backbone: `{spec.feature_family}`
- sample weight: {policy_description(spec.policy)}
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `{FOLD_SCHEMA_VERSION}` target별 rolling 3-fold
- clip: `{spec.clip_policy}`

로컬 OOF 요약:
- 평균 target score: {float(validation_metrics['official_score'].mean()):.6f}
- 평균 MAE: {float(validation_metrics['mae'].mean()):.2f} kWh
- fold robust score: {score:.6f}

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.
"""


def load_candidate_result(spec: WeightSweepSpec, paths: dict[str, Path], reused_reference: bool = False) -> dict[str, Any]:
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
        "spec": spec,
        "run": run,
        "validation_metrics": validation_metrics,
        "fold_metrics": fold_metrics,
        "paths": {key: str(value) for key, value in paths.items()},
        "reused_reference": reused_reference,
    }


def train_candidate(spec: WeightSweepSpec, bundle: Any, output_root: Path = DATA_DIR) -> dict[str, Any]:
    if spec.reference_run_id is not None:
        paths = validate_reference_artifact(spec, output_root)
        print(f"{spec.run_id}: reusing validated Phase 0.5 reference artifact", flush=True)
        return load_candidate_result(spec, paths, reused_reference=True)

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
    oof_rows: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, Any]] = []
    final_predictions = sample_submission[["forecast_id", "forecast_kst_dtm"]].copy()
    raw_final_predictions = sample_submission[["forecast_id", "forecast_kst_dtm"]].copy()
    final_n_estimators: dict[str, int] = {}
    final_weight_normalization: dict[str, float] = {}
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
            fit_weights, valid_weights, normalization_mean = fit_fold_weights(
                y_fit_kwh,
                y_valid_kwh,
                target,
                spec.policy,
            )
            model = fit_weighted_model(
                spec=spec,
                target=target,
                x_fit=x_train.loc[train_mask],
                y_fit=y_fit_kwh / CAPACITY_KWH[target],
                x_valid=x_train.loc[valid_mask],
                y_valid=y_valid_kwh / CAPACITY_KWH[target],
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=fit_weights,
                sample_weight_valid=valid_weights,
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
                    "weight_kind": spec.policy.kind,
                    "weight_alpha": spec.policy.alpha,
                    "weight_beta": spec.policy.beta,
                    "train_weight_normalization_mean": normalization_mean,
                    "weighted_eval_mae_cf": float(
                        np.average(
                            np.abs(pred_cf_raw - y_valid_kwh.to_numpy(dtype=float) / CAPACITY_KWH[target]),
                            weights=valid_weights,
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
        fitted_final_policy = fit_weight_policy(final_y_kwh, target, spec.policy)
        final_weight_normalization[target] = fitted_final_policy.normalization_mean
        final_model = fit_weighted_model(
            spec=spec,
            target=target,
            x_fit=x_train.loc[full_mask],
            y_fit=final_y_kwh / CAPACITY_KWH[target],
            x_valid=None,
            y_valid=None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=fitted_final_policy.transform(final_y_kwh, target),
        )
        final_objective = actual_model_objective(final_model, spec.family)
        if not objective_matches(spec.objective, final_objective, spec.family):
            raise ValueError(f"{spec.run_id} {target}: final objective mismatch {final_objective}")
        pred_test_cf = np.asarray(final_model.predict(x_test), dtype=float)
        pred_test_raw = pred_test_cf * CAPACITY_KWH[target]
        final_predictions[target] = clip_kwh(pred_test_raw, target, spec.clip_policy)
        raw_final_predictions[target] = pred_test_raw
        save_model(final_model, spec.model_spec(), paths["model_dir"] / target)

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
            paths["model_dir"] / f"feature_schema_{target}.csv",
            index=False,
            encoding="utf-8-sig",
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
        "final_weight_normalization_mean": final_weight_normalization,
        "weighted_early_stopping": True,
        "unweighted_official_model_selection": True,
        "created_at_utc": utc_now_string(),
    }
    paths["config"].write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return load_candidate_result(spec, paths)


def select_generation_winners(summary: pd.DataFrame) -> dict[str, dict[str, Any]]:
    generation = summary.loc[summary["weight_kind"].eq("generation")]
    winners: dict[str, dict[str, Any]] = {}
    for family, part in generation.groupby("family", sort=False):
        row = part.sort_values(["robust_score", "candidate"], ascending=[False, True]).iloc[0]
        winners[str(family)] = row.to_dict()
    return winners


def ordered_winner_families(winners: dict[str, dict[str, Any]]) -> list[str]:
    return [family for family in ("lightgbm", "catboost", "xgboost") if family in winners]


def select_distribution_anchors(summary: pd.DataFrame) -> dict[str, str]:
    anchors: dict[str, str] = {}
    for family, part in summary.groupby("family", sort=False):
        generation = part.loc[part["weight_kind"].eq("generation")]
        alpha185 = generation.loc[np.isclose(pd.to_numeric(generation["alpha"], errors="coerce"), 1.85)]
        if not alpha185.empty:
            anchor = alpha185.iloc[0]
        elif not generation.empty:
            anchor = generation.iloc[0]
        else:
            anchor = part.iloc[0]
        anchors[str(family)] = str(anchor["candidate"])
    return anchors


def fine_sweep_allowed(best_robust: float, anchor_robust: float = V2_GENERATION_ANCHOR_ROBUST) -> bool:
    return bool(best_robust >= anchor_robust)


def build_distribution_audit(
    distribution: pd.DataFrame,
    family_anchors: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for row in distribution.to_dict(orient="records"):
        family = str(row["family"])
        anchor_id = family_anchors[family]
        anchor_mask = distribution["candidate"].eq(anchor_id) & distribution["target"].eq(row["target"])
        for key in ("scope", "month"):
            if key not in distribution.columns:
                continue
            value = row.get(key)
            anchor_mask &= distribution[key].isna() if pd.isna(value) else distribution[key].eq(value)
        anchor_rows = distribution.loc[anchor_mask]
        if len(anchor_rows) != 1:
            raise ValueError(f"Missing unique distribution anchor {anchor_id} for {row['target']}")
        anchor_sum = float(anchor_rows.iloc[0]["prediction_sum"])
        shift = float(row["prediction_sum"] / anchor_sum - 1.0) if anchor_sum else np.nan
        rows.append(
            {
                **row,
                "anchor_candidate": anchor_id,
                "anchor_prediction_sum": anchor_sum,
                "prediction_sum_delta_pct": shift,
                "volume_shift_warning": bool(np.isfinite(shift) and abs(shift) >= 0.05 - 1e-12),
            }
        )
    return pd.DataFrame(rows)


def summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    spec: WeightSweepSpec = result["spec"]
    validation_metrics = result["validation_metrics"]
    fold_metrics = result["fold_metrics"]
    return {
        "candidate": spec.run_id,
        "family": spec.family,
        "objective": spec.objective,
        "feature_family": spec.feature_family,
        "weight_kind": spec.policy.kind,
        "alpha": spec.policy.alpha,
        "beta": spec.policy.beta,
        "mean_score": float(validation_metrics["official_score"].mean()),
        "robust_score": robust_score(fold_metrics["official_score"]),
        "fold_score_std": float(fold_metrics["official_score"].std(ddof=0)),
        "mean_one_minus_nmae": float(validation_metrics["official_one_minus_nmae"].mean()),
        "mean_ficr": float(validation_metrics["official_ficr"].mean()),
        "mean_mae": float(validation_metrics["mae"].mean()),
        "reused_reference": bool(result["reused_reference"]),
        "submit_path": result["paths"]["submit"],
        "oof_predictions_path": result["paths"]["oof"],
    }


def target_robust_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        spec: WeightSweepSpec = result["spec"]
        folds = result["fold_metrics"]
        for target in TARGET_COLS:
            part = folds.loc[folds["target"].eq(target)]
            rows.append(
                {
                    "candidate": spec.run_id,
                    "family": spec.family,
                    "weight_kind": spec.policy.kind,
                    "alpha": spec.policy.alpha,
                    "beta": spec.policy.beta,
                    "target": target,
                    "score_mean": float(part["official_score"].mean()),
                    "score_std": float(part["official_score"].std(ddof=0)),
                    "robust_score": robust_score(part["official_score"]),
                }
            )
    return rows


def distribution_rows(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in results:
        spec: WeightSweepSpec = result["spec"]
        submit = read_csv(Path(result["paths"]["submit"]))
        submit["forecast_kst_dtm"] = pd.to_datetime(submit["forecast_kst_dtm"])
        oof = pd.read_csv(result["paths"]["oof"], encoding="utf-8-sig")
        bias_by_target = (
            oof.assign(bias=lambda frame: frame["prediction"] - frame["actual"])
            .groupby("target")["bias"]
            .mean()
            .to_dict()
        )
        total_values = submit[TARGET_COLS].to_numpy(dtype=float).ravel()
        rows.append(
            {
                "candidate": spec.run_id,
                "family": spec.family,
                "weight_kind": spec.policy.kind,
                "alpha": spec.policy.alpha,
                "beta": spec.policy.beta,
                "scope": "overall_total",
                "target": "__all__",
                "month": None,
                "prediction_sum": float(submit[TARGET_COLS].sum().sum()),
                "prediction_mean_cf": float(
                    np.mean(
                        np.concatenate(
                            [submit[target].to_numpy(dtype=float) / CAPACITY_KWH[target] for target in TARGET_COLS]
                        )
                    )
                ),
                "prediction_p95": float(np.quantile(total_values, 0.95)),
                "prediction_p99": float(np.quantile(total_values, 0.99)),
                "near_capacity_ratio": float(
                    np.mean(
                        np.concatenate(
                            [
                                submit[target].to_numpy(dtype=float) >= 0.95 * CAPACITY_KWH[target]
                                for target in TARGET_COLS
                            ]
                        )
                    )
                ),
                "validation_bias": float(np.mean(list(bias_by_target.values()))),
            }
        )
        for target in TARGET_COLS:
            values = submit[target].to_numpy(dtype=float)
            rows.append(
                {
                    "candidate": spec.run_id,
                    "family": spec.family,
                    "weight_kind": spec.policy.kind,
                    "alpha": spec.policy.alpha,
                    "beta": spec.policy.beta,
                    "scope": "overall_target",
                    "target": target,
                    "month": None,
                    "prediction_sum": float(values.sum()),
                    "prediction_mean_cf": float(np.mean(values / CAPACITY_KWH[target])),
                    "prediction_p95": float(np.quantile(values, 0.95)),
                    "prediction_p99": float(np.quantile(values, 0.99)),
                    "near_capacity_ratio": float(np.mean(values >= 0.95 * CAPACITY_KWH[target])),
                    "validation_bias": float(bias_by_target[target]),
                }
            )
            monthly = submit.groupby(submit["forecast_kst_dtm"].dt.month)[target].agg(["sum", "mean"])
            for month, month_row in monthly.iterrows():
                rows.append(
                    {
                        "candidate": spec.run_id,
                        "family": spec.family,
                        "weight_kind": spec.policy.kind,
                        "alpha": spec.policy.alpha,
                        "beta": spec.policy.beta,
                        "scope": "monthly_target",
                        "target": target,
                        "month": int(month),
                        "prediction_sum": float(month_row["sum"]),
                        "prediction_mean_cf": float(month_row["mean"] / CAPACITY_KWH[target]),
                        "prediction_p95": None,
                        "prediction_p99": None,
                        "near_capacity_ratio": None,
                        "validation_bias": float(bias_by_target[target]),
                    }
                )
    return pd.DataFrame(rows)


def json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    safe = frame.astype(object).where(pd.notna(frame), None)
    return safe.to_dict(orient="records")


def json_safe_payload(value: Any) -> Any:
    return report_json_safe(value)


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
    safe_run = json_safe_payload(run)
    run_path.write_text(json.dumps(safe_run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def create_weight_sweep_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("Cannot summarize an empty weight sweep")
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    deduplicated = {result["spec"].run_id: result for result in results}
    results = list(deduplicated.values())
    summary = pd.DataFrame([summarize_result(result) for result in results]).sort_values(
        ["robust_score", "candidate"], ascending=[False, True]
    )
    winners = select_generation_winners(summary)
    family_anchors = select_distribution_anchors(summary)
    distribution = distribution_rows(results)
    distribution_audit = build_distribution_audit(distribution, family_anchors)
    target_df = pd.DataFrame(target_robust_rows(results))
    fold_df = pd.concat(
        [result["fold_metrics"].assign(candidate=result["spec"].run_id) for result in results],
        ignore_index=True,
    )

    summary_path = ANALYSIS_DIR / "gbdt_v3_weight_sweep_summary.csv"
    distribution_path = ANALYSIS_DIR / "gbdt_v3_weight_distribution_audit.csv"
    target_path = ANALYSIS_DIR / "gbdt_v3_weight_sweep_target_robust.csv"
    fold_path = ANALYSIS_DIR / "gbdt_v3_weight_sweep_fold_metrics.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    distribution_audit.to_csv(distribution_path, index=False, encoding="utf-8-sig")
    target_df.to_csv(target_path, index=False, encoding="utf-8-sig")
    fold_df.to_csv(fold_path, index=False, encoding="utf-8-sig")

    best = summary.iloc[0]
    lgb_generation = summary.loc[
        summary["family"].eq("lightgbm") & summary["weight_kind"].eq("generation")
    ].sort_values("robust_score", ascending=False)
    lgb_best_robust = None if lgb_generation.empty else float(lgb_generation.iloc[0]["robust_score"])
    fine_gate = False if lgb_best_robust is None else fine_sweep_allowed(lgb_best_robust)
    warnings = distribution_audit.loc[
        distribution_audit["scope"].eq("overall_total") & distribution_audit["volume_shift_warning"].eq(True)
    ]

    lines = [
        "# GBDT V3 Phase 1 Sample Weighting 최적화",
        "",
        "## 결론",
        f"- 비교 후보: `{len(summary)}`개",
        f"- 전체 최고 후보: `{best['candidate']}`",
        f"- 최고 robust score: `{best['robust_score']:.6f}`",
        f"- LightGBM fine sweep gate: `{'PASS' if fine_gate else 'SKIP'}` (v2 anchor `{V2_GENERATION_ANCHOR_ROBUST:.6f}`)",
        "- CatBoost는 기존 alpha=1.85 artifact가 validation weight를 사용하지 않아 Phase 1에서 새 run id로 재학습했습니다.",
        "",
        "## Family별 Generation Weight 결정",
        "| family | candidate | alpha | mean score | robust score | 1-nMAE | FiCR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for family in ordered_winner_families(winners):
        row = winners[family]
        lines.append(
            f"| {family} | {row['candidate']} | {row['alpha']:.2f} | {row['mean_score']:.6f} | "
            f"{row['robust_score']:.6f} | {row['mean_one_minus_nmae']:.6f} | {row['mean_ficr']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 전체 후보",
            "| candidate | family | policy | alpha | beta | mean score | robust score | mean MAE | volume warning |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    warned_ids = set(warnings["candidate"].astype(str))
    for row in summary.to_dict(orient="records"):
        alpha = "-" if pd.isna(row["alpha"]) else f"{row['alpha']:.2f}"
        beta = "-" if pd.isna(row["beta"]) else f"{row['beta']:.2f}"
        lines.append(
            f"| {row['candidate']} | {row['family']} | {row['weight_kind']} | {alpha} | {beta} | "
            f"{row['mean_score']:.6f} | {row['robust_score']:.6f} | {row['mean_mae']:.2f} | "
            f"{'WARN' if row['candidate'] in warned_ids else 'OK'} |"
        )
    lines.extend(
        [
            "",
            "## 판정 원칙",
            "- feature와 hyperparameter는 family별 확정 Spatial full backbone으로 고정했습니다.",
            "- early stopping은 weighted MAE, 후보 선택은 unweighted official robust score를 사용했습니다.",
            "- 모든 validation weight는 fold-train normalization mean을 재사용했습니다.",
            "- alpha=1.85 대비 test 총예측량이 5% 이상 이동한 후보는 분포 경고로 표시했습니다.",
            "- 이 결과는 hidden test 점수가 아닙니다.",
            "",
        ]
    )
    report = "\n".join(lines)
    run = {
        "run_id": "gbdt_v3_weight_sweep",
        "run_name": "GBDT V3 Phase 1 Sample Weighting 최적화",
        "run_type": "analysis",
        "analysis_type": "gbdt_candidates_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": "Spatial backbone을 고정하고 generation, official-focus, mixed sample weight를 rolling OOF로 비교했습니다.",
        "summary": {
            "candidate_count": int(len(summary)),
            "best_candidate": str(best["candidate"]),
            "best_robust_score": float(best["robust_score"]),
            "best_mean_score": float(best["mean_score"]),
            "lightgbm_fine_sweep_gate": bool(fine_gate),
            "volume_warning_count": int(len(warnings)),
            "family_best_generation": winners,
        },
        "summary_cards": [
            {"label": "Candidates", "value": int(len(summary)), "note": "Phase 1", "format": "number"},
            {"label": "Best", "value": str(best["candidate"]), "note": "robust score", "format": "text"},
            {"label": "Best Robust", "value": float(best["robust_score"]), "note": "mean - 0.3*std", "format": "number"},
            {"label": "Volume Warnings", "value": int(len(warnings)), "note": ">=5%", "format": "number"},
        ],
        "candidate_summary": json_records(summary),
        "target_robust": json_records(target_df),
        "fold_metrics": json_records(fold_df),
        "candidate_specs": [asdict(result["spec"]) for result in results],
        "artifacts": {
            "candidate_summary_csv_path": str(summary_path),
            "distribution_audit_csv_path": str(distribution_path),
            "target_robust_csv_path": str(target_path),
            "fold_metrics_csv_path": str(fold_path),
        },
    }
    write_analysis_run(run, report)
    build_dashboard()
    return run


def spec_semantic_key(spec: WeightSweepSpec) -> tuple[Any, ...]:
    alpha = None if spec.policy.alpha is None else round(float(spec.policy.alpha), 12)
    beta = None if spec.policy.beta is None else round(float(spec.policy.beta), 12)
    return (
        spec.family,
        "__all__",
        spec.feature_family,
        spec.objective,
        spec.policy.kind,
        alpha,
        beta,
    )


def unique_specs(specs: Iterable[WeightSweepSpec]) -> list[WeightSweepSpec]:
    unique: dict[tuple[Any, ...], WeightSweepSpec] = {}
    for spec in specs:
        unique.setdefault(spec_semantic_key(spec), spec)
    return list(unique.values())


def select_top_generation_alphas(summary: pd.DataFrame) -> tuple[float, float]:
    required = {"candidate", "alpha", "robust_score"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"Generation summary missing columns: {sorted(missing)}")
    ranked = (
        summary.drop_duplicates("candidate")
        .sort_values("robust_score", ascending=False)
        .drop_duplicates("alpha")
    )
    if len(ranked) < 2:
        raise ValueError("At least two unique generation alpha values are required")
    best_alpha = float(ranked.iloc[0]["alpha"])
    second_alpha = float(ranked.iloc[1]["alpha"])
    if np.isclose(best_alpha, second_alpha):
        raise AssertionError("best_alpha and second_alpha must differ")
    return best_alpha, second_alpha


def train_specs(
    specs: Iterable[WeightSweepSpec],
    bundle: Any,
    output_root: Path,
    existing_results: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    existing_keys = {
        spec_semantic_key(result["spec"])
        for result in existing_results
        if isinstance(result.get("spec"), WeightSweepSpec)
    }
    results = []
    for spec in unique_specs(specs):
        if spec_semantic_key(spec) in existing_keys:
            print(f"Skipping semantic duplicate weight candidate: {spec.run_id}", flush=True)
            continue
        print(f"Training weight candidate: {spec.run_id}", flush=True)
        results.append(train_candidate(spec, bundle, output_root))
    return results


def spec_from_dict(payload: dict[str, Any]) -> WeightSweepSpec:
    values = dict(payload)
    values["policy"] = WeightPolicy(**values["policy"])
    return WeightSweepSpec(**values)


def load_summary_results(output_root: Path) -> list[dict[str, Any]]:
    run_path = ANALYSIS_DIR / "gbdt_v3_weight_sweep.json"
    if not run_path.exists():
        raise FileNotFoundError(f"Missing weight sweep analysis: {run_path}")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    results = []
    for payload in run.get("candidate_specs", []):
        spec = spec_from_dict(payload)
        paths = validate_reference_artifact(spec, output_root) if spec.reference_run_id else candidate_paths(spec, output_root)
        results.append(load_candidate_result(spec, paths, reused_reference=bool(spec.reference_run_id)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GBDT v3 Phase 1 sample-weight sweep.")
    parser.add_argument("--stage", choices=["coarse", "fine", "all"], default="all")
    parser.add_argument("--candidates", help="Comma-separated coarse candidate ids")
    parser.add_argument("--output-root", default=str(DATA_DIR))
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    output_root = Path(args.output_root)

    if args.summary_only:
        create_weight_sweep_summary(load_summary_results(output_root))
        print(json.dumps({"summary_only": True}, ensure_ascii=False), flush=True)
        return

    print("Building shared Spatial full feature bundle for Phase 1...", flush=True)
    bundle = build_feature_bundle(DATA_DIR, interpolate=False)
    coarse_specs = coarse_candidate_specs()
    if args.candidates:
        catalog = {spec.run_id: spec for spec in coarse_specs}
        selected_ids = [item.strip() for item in args.candidates.split(",") if item.strip()]
        unknown = [item for item in selected_ids if item not in catalog]
        if unknown:
            raise ValueError(f"Unknown coarse candidates: {unknown}")
        results = train_specs([catalog[item] for item in selected_ids], bundle, output_root)
        create_weight_sweep_summary(results)
        return

    results = train_specs(coarse_specs, bundle, output_root)
    if args.stage in {"fine", "all"}:
        coarse_summary = pd.DataFrame([summarize_result(result) for result in results])
        lgb_generation = coarse_summary.loc[
            coarse_summary["family"].eq("lightgbm") & coarse_summary["weight_kind"].eq("generation")
        ].sort_values("robust_score", ascending=False)
        best_alpha = float(lgb_generation.iloc[0]["alpha"])
        if fine_sweep_allowed(float(lgb_generation.iloc[0]["robust_score"])):
            results.extend(train_specs(fine_generation_specs(best_alpha), bundle, output_root, existing_results=results))
            refined_summary = pd.DataFrame([summarize_result(result) for result in results]).drop_duplicates("candidate")
            lgb_generation = refined_summary.loc[
                refined_summary["family"].eq("lightgbm") & refined_summary["weight_kind"].eq("generation")
            ].sort_values("robust_score", ascending=False).drop_duplicates("alpha")
        best_alpha, second_alpha = select_top_generation_alphas(lgb_generation)
        results.extend(
            train_specs(
                mixed_candidate_specs(best_alpha, second_alpha),
                bundle,
                output_root,
                existing_results=results,
            )
        )

    run = create_weight_sweep_summary(results)
    print(
        json.dumps(
            {
                "candidate_count": run["summary"]["candidate_count"],
                "best_candidate": run["summary"]["best_candidate"],
                "best_robust_score": run["summary"]["best_robust_score"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

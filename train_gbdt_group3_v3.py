from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, DATA_DIR, TARGET_COLS, build_feature_bundle
from report_results import build_dashboard, json_safe as report_json_safe, write_strict_json
from stopped_probability_v3 import (
    METRIC_COLUMNS as STOPPED_METRIC_COLUMNS,
    _load_cached_bundle as load_cached_stopped_probability_bundle,
    build_stopped_probability_bundle,
)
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
    metrics_from_predictions,
    prediction_frame,
    save_model,
    select_feature_frame,
)
from train_gbdt_weight_sweep_v3 import (
    fit_fold_weights,
    fit_weighted_model,
    robust_score,
    strict_config_matches,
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


RANDOM_STATE = 42
FROZEN_FULL_OOF_KEY_FINGERPRINT = (
    "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
)
PHASE1_ANCHOR_IDS = {
    "lightgbm": "lgb_spatial_l1_genw_a225_v3",
    "catboost": "cat_spatial_mae_genw_a225_v3",
    "xgboost": "xgb_spatial_abs_genw_a225_v3",
}
PHASE1_ANCHOR_CANDIDATES = {
    "lightgbm": {
        "run_id": "lgb_spatial_l1_genw_a225_v3",
        "run_name": "LightGBM spatial_l1 Generation Weight A2.25 V3",
        "family": "lightgbm",
        "objective": "regression_l1",
        "feature_family": "spatial_full_hardened",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": {"kind": "generation", "alpha": 2.25, "beta": None},
        "reference_run_id": None,
        "regularization_profile": "default",
        "clip_policy": "capacity",
    },
    "catboost": {
        "run_id": "cat_spatial_mae_genw_a225_v3",
        "run_name": "CatBoost spatial_mae Generation Weight A2.25 V3",
        "family": "catboost",
        "objective": "MAE",
        "feature_family": "spatial_full",
        "max_estimators": 900,
        "learning_rate": 0.04,
        "policy": {"kind": "generation", "alpha": 2.25, "beta": None},
        "reference_run_id": None,
        "regularization_profile": "default",
        "clip_policy": "capacity",
    },
    "xgboost": {
        "run_id": "xgb_spatial_abs_genw_a225_v3",
        "run_name": "XGBoost spatial_abs Generation Weight A2.25 V3",
        "family": "xgboost",
        "objective": "reg:absoluteerror",
        "feature_family": "spatial_full",
        "max_estimators": 1000,
        "learning_rate": 0.04,
        "policy": {"kind": "generation", "alpha": 2.25, "beta": None},
        "reference_run_id": None,
        "regularization_profile": "default",
        "clip_policy": "capacity",
    },
}
COMPOSED_CANDIDATE_IDS = {
    "lightgbm": "lgb_group3_target_composed_v3",
    "catboost": "cat_group3_target_composed_v3",
    "xgboost": "xgb_group3_target_composed_v3",
}
COMPOSED_SIGNATURE_FIELDS = (
    "run_id",
    "family",
    "anchor_run_id",
    "anchor_robust_score",
    "fold_schema_version",
    "fold_schema_fingerprint",
    "full_oof_key_fingerprint",
    "selected_source_runs",
    "source_artifacts",
    "selection_target_robust",
    "unchanged_targets_retrained",
)
CANONICAL_OOF_PREDICTION_COLUMNS = (
    "fold_id",
    "forecast_kst_dtm",
    "target",
    "actual",
    "prediction",
    "prediction_raw",
    "prediction_cf_raw",
    "residual",
    "abs_error",
    "error_rate",
    "is_official_eval",
    "month",
    "hour",
)
ANCHOR_SIGNATURE_FIELDS = (
    "candidate",
    "fold_schema_version",
    "fold_schema_fingerprint",
    "feature_schema_hashes",
    "feature_counts",
    "random_state",
    "software_versions",
    "training_code_hashes",
)
STOPPED_OVERALL_GAIN_THRESHOLD = 0.0005
STOPPED_GROUP3_GAIN_THRESHOLD = 0.001
STOPPED_OTHER_TARGET_DROP_LIMIT = 0.001
STOPPED_GATE_EPS = 1e-12
STOPPED_CONDITIONAL_SKIP_REASON = "lightgbm_gate_not_passed"
CUTOUT_DECISION = {
    "status": "EXCLUDED",
    "reason": "v2_cutout_gate_no_valid_folds",
    "source_run_id": "scada_cutout_classifier_v2_audit",
    "valid_fold_count": 0,
    "minimum_positive_rows_per_fold": 50,
    "minimum_valid_folds": 2,
    "minimum_ap_lift": 2.0,
}
STOPPED_CANDIDATE_IDS = {
    "lightgbm": "lgb_spatial_l1_genw_stopped_v3",
    "catboost": "cat_spatial_mae_genw_stopped_v3",
    "xgboost": "xgb_spatial_abs_genw_stopped_v3",
}
TARGET_SIGNATURE_FIELDS = (
    "candidate",
    "fold_schema_version",
    "fold_schema_fingerprint",
    "full_oof_key_fingerprint",
    "target_oof_key_fingerprint",
    "feature_hash",
    "feature_count",
    "alpha",
    "regularization_profile",
    "random_state",
    "software_versions",
    "training_code_hashes",
)
STOPPED_SIGNATURE_FIELDS = (
    "run_id",
    "family",
    "selected_target_specs",
    "fold_schema_version",
    "fold_schema_fingerprint",
    "full_oof_key_fingerprint",
    "probability_cache_signature",
    "feature_schemas",
    "base_feature_schema_hashes",
    "augmented_feature_schema_hashes",
    "feature_counts",
    "fold_feature_schema_hashes",
    "random_state",
    "software_versions",
    "training_code_hashes",
)
STOPPED_CACHE_RUNTIME_FIELDS = {
    "cache_signature",
    "calibration_applied",
    "calibration_policy",
    "fit_intervals",
    "probabilities_file_hash",
    "metrics_file_hash",
}


def stopped_power_gate(
    base: dict[str, Any],
    stopped: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the predeclared stopped-feature promotion gate."""
    base_targets = base.get("target_robust", {})
    stopped_targets = stopped.get("target_robust", {})
    required_targets = set(TARGET_COLS)
    if set(base_targets) != required_targets or set(stopped_targets) != required_targets:
        raise ValueError("stopped gate requires robust scores for every target")

    overall_gain = float(stopped["robust_score"] - base["robust_score"])
    target_deltas = {
        target: float(stopped_targets[target] - base_targets[target])
        for target in TARGET_COLS
    }
    group3_gain = target_deltas["kpx_group_3"]
    other_target_deltas = {
        target: target_deltas[target]
        for target in TARGET_COLS
        if target != "kpx_group_3"
    }
    overall_pass = overall_gain + STOPPED_GATE_EPS >= STOPPED_OVERALL_GAIN_THRESHOLD
    group3_pass = group3_gain + STOPPED_GATE_EPS >= STOPPED_GROUP3_GAIN_THRESHOLD
    other_guard_pass = all(
        delta + STOPPED_GATE_EPS >= -STOPPED_OTHER_TARGET_DROP_LIMIT
        for delta in other_target_deltas.values()
    )
    passed = bool((overall_pass or group3_pass) and other_guard_pass)
    if not other_guard_pass:
        reason = "other_target_drop_exceeds_0.001"
    elif not (overall_pass or group3_pass):
        reason = "insufficient_overall_and_group3_gain"
    else:
        reason = "overall_gain" if overall_pass else "group3_gain"
    return {
        "pass": passed,
        "reason": reason,
        "overall_gain": overall_gain,
        "group3_gain": group3_gain,
        "target_deltas": target_deltas,
        "other_target_deltas": other_target_deltas,
        "overall_gate_pass": bool(overall_pass),
        "group3_gate_pass": bool(group3_pass),
        "other_target_guard_pass": bool(other_guard_pass),
        "thresholds": {
            "overall_gain": STOPPED_OVERALL_GAIN_THRESHOLD,
            "group3_gain": STOPPED_GROUP3_GAIN_THRESHOLD,
            "other_target_max_drop": STOPPED_OTHER_TARGET_DROP_LIMIT,
        },
    }


def append_stopped_features(
    base: pd.DataFrame,
    probability: pd.Series,
    prior_fallback: pd.Series,
) -> pd.DataFrame:
    """Append the two stopped features without any implicit index alignment."""
    stopped_columns = ("p_stopped", "p_stopped_prior_fallback")
    existing = [column for column in stopped_columns if column in base.columns]
    if existing:
        raise ValueError(f"base feature frame already contains stopped columns: {existing}")
    if not probability.index.equals(base.index) or not prior_fallback.index.equals(base.index):
        raise ValueError("stopped feature index mismatch")
    probability_values = probability.to_numpy(dtype=float)
    if not np.isfinite(probability_values).all():
        raise ValueError("p_stopped contains non-finite values")
    if ((probability_values < 0.0) | (probability_values > 1.0)).any():
        raise ValueError("p_stopped must be between zero and one")
    if prior_fallback.isna().any():
        raise ValueError("p_stopped_prior_fallback contains missing values")

    joined = base.copy()
    joined["p_stopped"] = probability_values
    joined["p_stopped_prior_fallback"] = prior_fallback.to_numpy(dtype=bool).astype(float)
    return joined


def conditional_stopped_candidates(
    lightgbm_gate_pass: bool,
) -> list[tuple[str, str]]:
    families = ("lightgbm", "catboost", "xgboost") if lightgbm_gate_pass else ("lightgbm",)
    return [(family, STOPPED_CANDIDATE_IDS[family]) for family in families]


@dataclass(frozen=True)
class TargetCandidateSpec:
    run_id: str
    family: str
    target: str
    objective: str
    feature_family: str
    alpha: float
    regularization_profile: str = "default"
    max_estimators: int = 1400
    learning_rate: float = 0.035

    @property
    def policy(self) -> WeightPolicy:
        return WeightPolicy(kind="generation", alpha=self.alpha)

    def model_spec(self) -> V2CandidateSpec:
        return V2CandidateSpec(
            run_id=self.run_id,
            run_name=self.run_id,
            family=self.family,
            objective=self.objective,
            model_version=self.run_id,
            max_estimators=self.max_estimators,
            learning_rate=self.learning_rate,
            feature_family=self.feature_family,
            clip_policy="capacity",
            sample_weight_policy=f"generation_alpha_{self.alpha:.2f}",
            regularization_profile=self.regularization_profile,
        )


def phase2_target_specs() -> list[TargetCandidateSpec]:
    specs = [
        TargetCandidateSpec(
            run_id="lgb_g1_basic_genw_a225_v3",
            family="lightgbm",
            target="kpx_group_1",
            objective="regression_l1",
            feature_family="spatial_full",
            alpha=2.25,
        ),
        TargetCandidateSpec(
            run_id="cat_g1_hardened_genw_a225_v3",
            family="catboost",
            target="kpx_group_1",
            objective="MAE",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            max_estimators=900,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="xgb_g1_hardened_genw_a225_v3",
            family="xgboost",
            target="kpx_group_1",
            objective="reg:absoluteerror",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            max_estimators=1000,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_genw_a175_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=1.75,
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_genw_a275_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=2.75,
        ),
        TargetCandidateSpec(
            run_id="cat_g3_genw_a175_v3",
            family="catboost",
            target="kpx_group_3",
            objective="MAE",
            feature_family="spatial_full",
            alpha=1.75,
            max_estimators=900,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="cat_g3_genw_a275_v3",
            family="catboost",
            target="kpx_group_3",
            objective="MAE",
            feature_family="spatial_full",
            alpha=2.75,
            max_estimators=900,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="xgb_g3_genw_a175_v3",
            family="xgboost",
            target="kpx_group_3",
            objective="reg:absoluteerror",
            feature_family="spatial_full",
            alpha=1.75,
            max_estimators=1000,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="xgb_g3_genw_a275_v3",
            family="xgboost",
            target="kpx_group_3",
            objective="reg:absoluteerror",
            feature_family="spatial_full",
            alpha=2.75,
            max_estimators=1000,
            learning_rate=0.04,
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_stronger_genw_a225_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            regularization_profile="g3_stronger",
        ),
        TargetCandidateSpec(
            run_id="lgb_g3_stronger_lambda_genw_a225_v3",
            family="lightgbm",
            target="kpx_group_3",
            objective="regression_l1",
            feature_family="spatial_full_hardened",
            alpha=2.25,
            regularization_profile="g3_stronger_lambda",
        ),
    ]
    if len({spec.run_id for spec in specs}) != len(specs):
        raise ValueError("Duplicate Phase 2 target candidate run id")
    if any(spec.target not in TARGET_COLS for spec in specs):
        raise ValueError("Unknown Phase 2 target")
    return specs


def target_artifact_paths(
    spec: TargetCandidateSpec,
    output_root: Path = DATA_DIR,
) -> dict[str, Path]:
    model_dir = output_root / f"{spec.run_id}_models"
    return {
        "model_dir": model_dir,
        "oof": model_dir / "oof_predictions.csv",
        "fold_metrics": model_dir / "fold_metrics.csv",
        "test_raw_predictions": model_dir / "test_raw_predictions.csv",
        "test_predictions": model_dir / "test_predictions.csv",
        "feature_schema": model_dir / "feature_schema.csv",
        "config": model_dir / "candidate_config.json",
    }


def target_signature_payload(
    spec: TargetCandidateSpec,
    feature_hash: str,
    *,
    feature_count: int | None = None,
    full_oof_fingerprint: str | None = None,
    target_oof_fingerprint: str | None = None,
) -> dict[str, Any]:
    return {
        "candidate": asdict(spec),
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "full_oof_key_fingerprint": full_oof_fingerprint,
        "target_oof_key_fingerprint": target_oof_fingerprint,
        "feature_hash": feature_hash,
        "feature_count": feature_count,
        "alpha": spec.alpha,
        "regularization_profile": spec.regularization_profile,
        "random_state": RANDOM_STATE,
        "software_versions": software_versions(),
        "training_code_hashes": target_training_code_hashes(),
    }


def target_training_code_hashes() -> dict[str, str]:
    paths = [
        Path(__file__),
        Path("features_gbdt_v2.py"),
        Path("train_gbdt_candidates_v2.py"),
        Path("train_gbdt_weight_sweep_v3.py"),
        Path("train_gbdt_backbone_v3.py"),
        Path("validation_gbdt_v3.py"),
        Path("weights_gbdt_v3.py"),
        Path("accelerator_config.py"),
    ]
    return {str(path): file_sha256(path) for path in paths}


def expected_target_oof_keys(labels: pd.DataFrame, target: str) -> pd.DataFrame:
    target_folds = [fold for fold in rolling_fold_definitions() if fold.target == target]
    if not target_folds:
        raise ValueError(f"Unknown target for OOF keys: {target}")

    normalized = labels.copy()
    normalized["forecast_kst_dtm"] = pd.to_datetime(normalized["forecast_kst_dtm"])
    rows = []
    for fold in target_folds:
        _, valid_mask = fold_masks(normalized, fold)
        part = normalized.loc[valid_mask, ["forecast_kst_dtm"]].copy()
        part.insert(0, "fold_id", fold.fold_id)
        part.insert(0, "target", target)
        rows.append(part)
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(["target", "fold_id", "forecast_kst_dtm"])
        .reset_index(drop=True)
    )


def assert_target_oof_keys(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    required = ["target", "fold_id", "forecast_kst_dtm"]
    if any(column not in actual.columns for column in required):
        raise ValueError("target OOF key mismatch: missing key columns")

    actual_keys = actual.loc[:, required].copy()
    expected_keys = expected.loc[:, required].copy()
    for frame in (actual_keys, expected_keys):
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
        frame.sort_values(required, inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if actual_keys.duplicated(required).any():
        raise ValueError("target OOF key mismatch: duplicate target/fold/timestamp keys")
    if not actual_keys.equals(expected_keys):
        merged = expected_keys.merge(actual_keys, on=required, how="outer", indicator=True)
        raise ValueError(
            f"target OOF key mismatch: {merged['_merge'].value_counts().to_dict()}"
        )


def target_model_path(spec: TargetCandidateSpec, model_dir: Path) -> Path:
    suffixes = {
        "lightgbm": ".txt",
        "catboost": ".cbm",
        "xgboost": ".json",
    }
    return model_dir / f"{spec.target}{suffixes.get(spec.family, '.joblib')}"


def utc_now_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def load_target_result(
    spec: TargetCandidateSpec,
    paths: dict[str, Path],
    *,
    expected_keys: pd.DataFrame,
    expected_signature: str,
    expected_full_oof_fingerprint: str,
    reused: bool = False,
) -> dict[str, Any]:
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    if config.get("candidate") != asdict(spec):
        raise ValueError(f"{spec.run_id}: candidate config mismatch")
    if config.get("artifact_signature") != expected_signature:
        raise ValueError(f"{spec.run_id}: artifact signature mismatch")
    if config.get("fold_schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError(f"{spec.run_id}: fold schema version mismatch")
    if config.get("fold_schema_fingerprint") != fold_schema_fingerprint():
        raise ValueError(f"{spec.run_id}: fold schema fingerprint mismatch")
    if config.get("full_oof_key_fingerprint") != expected_full_oof_fingerprint:
        raise ValueError(f"{spec.run_id}: full OOF fingerprint mismatch")
    expected_target_fingerprint = oof_key_fingerprint(expected_keys)
    if config.get("target_oof_key_fingerprint") != expected_target_fingerprint:
        raise ValueError(f"{spec.run_id}: target OOF fingerprint mismatch")
    missing_signature_fields = [field for field in TARGET_SIGNATURE_FIELDS if field not in config]
    if missing_signature_fields:
        raise ValueError(
            f"{spec.run_id}: artifact signature payload missing fields {missing_signature_fields}"
        )
    stored_signature_payload = {field: config[field] for field in TARGET_SIGNATURE_FIELDS}
    if canonical_sha256(stored_signature_payload) != expected_signature:
        raise ValueError(f"{spec.run_id}: artifact signature payload mismatch")

    oof = pd.read_csv(paths["oof"], encoding="utf-8-sig")
    fold_metrics = pd.read_csv(paths["fold_metrics"], encoding="utf-8-sig")
    test_predictions = pd.read_csv(paths["test_predictions"], encoding="utf-8-sig")
    assert_target_oof_keys(oof, expected_keys)
    if set(oof["target"].astype(str)) != {spec.target}:
        raise ValueError("target OOF key mismatch: unexpected target")
    actual_fingerprint = oof_key_fingerprint(oof)
    if actual_fingerprint != expected_target_fingerprint:
        raise ValueError(f"{spec.run_id}: target OOF fingerprint mismatch")
    return {
        "spec": spec,
        "oof": oof,
        "fold_metrics": fold_metrics,
        "test_predictions": test_predictions,
        "config": config,
        "paths": {key: str(value) for key, value in paths.items()},
        "reused": reused,
    }


def stopped_artifact_paths(
    family: str,
    output_root: Path = DATA_DIR,
) -> dict[str, Path]:
    if family not in STOPPED_CANDIDATE_IDS:
        raise ValueError(f"Unknown stopped power family: {family}")
    run_id = STOPPED_CANDIDATE_IDS[family]
    model_dir = output_root / f"{run_id}_models"
    return {
        "model_dir": model_dir,
        "submit": output_root / f"{run_id}_submit.csv",
        "oof": model_dir / "oof_predictions.csv",
        "validation_predictions": model_dir / "validation_predictions.csv",
        "fold_metrics": model_dir / "fold_metrics.csv",
        "validation_metrics": model_dir / "validation_metrics.csv",
        "test_raw_predictions": model_dir / "test_raw_predictions.csv",
        "config": model_dir / "candidate_config.json",
    }


def _validate_stopped_target_specs(
    selected_target_specs: dict[str, TargetCandidateSpec],
) -> str:
    if set(selected_target_specs) != set(TARGET_COLS):
        raise ValueError("stopped candidate requires one selected spec for every target")
    families = {spec.family for spec in selected_target_specs.values()}
    if len(families) != 1:
        raise ValueError("stopped candidate target specs must use one family")
    family = families.pop()
    if family not in STOPPED_CANDIDATE_IDS:
        raise ValueError(f"Unknown stopped power family: {family}")
    for target, spec in selected_target_specs.items():
        if spec.target != target:
            raise ValueError(f"stopped candidate target/spec mismatch for {target}")
    return family


def _power_target_spec(source: TargetCandidateSpec, run_id: str) -> TargetCandidateSpec:
    return TargetCandidateSpec(
        run_id=run_id,
        family=source.family,
        target=source.target,
        objective=source.objective,
        feature_family=source.feature_family,
        alpha=source.alpha,
        regularization_profile=source.regularization_profile,
        max_estimators=source.max_estimators,
        learning_rate=source.learning_rate,
    )


def stopped_signature_payload(
    selected_target_specs: dict[str, TargetCandidateSpec],
    probability_cache_signature: str,
    base_feature_schemas: dict[str, list[str]],
    feature_schemas: dict[str, list[str]],
    full_oof_key_fingerprint: str,
) -> dict[str, Any]:
    family = _validate_stopped_target_specs(selected_target_specs)
    base_schema_hashes = {
        target: canonical_sha256(base_feature_schemas[target])
        for target in TARGET_COLS
    }
    augmented_schema_hashes = {
        target: canonical_sha256(feature_schemas[target])
        for target in TARGET_COLS
    }
    code_hashes = target_training_code_hashes()
    stopped_code = Path("stopped_probability_v3.py")
    if stopped_code.exists():
        code_hashes[str(stopped_code)] = file_sha256(stopped_code)
    return {
        "run_id": STOPPED_CANDIDATE_IDS[family],
        "family": family,
        "selected_target_specs": {
            target: asdict(selected_target_specs[target]) for target in TARGET_COLS
        },
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "full_oof_key_fingerprint": full_oof_key_fingerprint,
        "probability_cache_signature": probability_cache_signature,
        "feature_schemas": feature_schemas,
        "base_feature_schema_hashes": base_schema_hashes,
        "augmented_feature_schema_hashes": augmented_schema_hashes,
        "feature_counts": {
            target: len(feature_schemas[target]) for target in TARGET_COLS
        },
        "fold_feature_schema_hashes": {
            f"{fold.target}|{fold.fold_id}": {
                "base": base_schema_hashes[fold.target],
                "train_augmented": augmented_schema_hashes[fold.target],
                "valid_augmented": augmented_schema_hashes[fold.target],
            }
            for fold in rolling_fold_definitions()
        },
        "random_state": RANDOM_STATE,
        "software_versions": software_versions(),
        "training_code_hashes": code_hashes,
    }


def strict_stopped_config_matches(
    path: Path,
    expected_signature: str,
    expected_payload: dict[str, Any],
) -> bool:
    if not path.exists():
        return False
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    stored_payload = {
        field: config.get(field) for field in expected_payload
    }
    return bool(
        config.get("artifact_signature") == expected_signature
        and stored_payload == expected_payload
        and canonical_sha256(stored_payload) == expected_signature
    )


def load_stopped_result(
    selected_target_specs: dict[str, TargetCandidateSpec],
    paths: dict[str, Path],
    *,
    expected_signature: str,
    expected_signature_payload: dict[str, Any],
    expected_oof: pd.DataFrame,
    reused: bool = False,
) -> dict[str, Any]:
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    if config.get("artifact_signature") != expected_signature:
        raise ValueError("stopped candidate artifact signature mismatch")
    stored_signature_payload = {
        field: config.get(field) for field in expected_signature_payload
    }
    if (
        stored_signature_payload != expected_signature_payload
        or canonical_sha256(stored_signature_payload) != expected_signature
    ):
        raise ValueError("stopped candidate signature payload mismatch")
    if config.get("selected_target_specs") != {
        target: asdict(selected_target_specs[target]) for target in TARGET_COLS
    }:
        raise ValueError("stopped candidate selected target config mismatch")
    oof = pd.read_csv(paths["oof"], encoding="utf-8-sig")
    assert_oof_keys(oof, expected_oof)
    if oof_key_fingerprint(oof) != config.get("full_oof_key_fingerprint"):
        raise ValueError("stopped candidate OOF fingerprint mismatch")
    fold_metrics = pd.read_csv(paths["fold_metrics"], encoding="utf-8-sig")
    validation_metrics = pd.read_csv(paths["validation_metrics"], encoding="utf-8-sig")
    test_predictions = pd.read_csv(paths["submit"], encoding="utf-8-sig")
    if not np.isfinite(test_predictions[TARGET_COLS].to_numpy(dtype=float)).all():
        raise ValueError("stopped candidate predictions contain non-finite values")
    return {
        "family": config["family"],
        "run_id": config["run_id"],
        "selected_target_specs": selected_target_specs,
        "oof": oof,
        "fold_metrics": fold_metrics,
        "validation_metrics": validation_metrics,
        "test_predictions": test_predictions,
        "config": config,
        "paths": {key: str(value) for key, value in paths.items()},
        "reused": reused,
    }


def train_stopped_candidate(
    selected_target_specs: dict[str, TargetCandidateSpec],
    bundle: Any,
    probability_bundle: Any,
    output_root: Path = DATA_DIR,
) -> dict[str, Any]:
    """Train one full-family power candidate with strictly fold-specific stopped features."""
    family = _validate_stopped_target_specs(selected_target_specs)
    run_id = STOPPED_CANDIDATE_IDS[family]
    paths = stopped_artifact_paths(family, output_root)
    labels = bundle.base.train_df.loc[:, ["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    expected_keys = expected_oof_keys(labels)
    expected_oof_fingerprint = oof_key_fingerprint(expected_keys)

    base_train: dict[str, pd.DataFrame] = {}
    base_test: dict[str, pd.DataFrame] = {}
    base_feature_schemas: dict[str, list[str]] = {}
    feature_schemas: dict[str, list[str]] = {}
    for target in TARGET_COLS:
        source = selected_target_specs[target]
        target_train = select_feature_frame(bundle.x_train[target], source.feature_family)
        target_test = coerce_numeric_frame(bundle.x_test[target].loc[:, target_train.columns])
        base_train[target] = target_train
        base_test[target] = target_test
        base_feature_schemas[target] = target_train.columns.tolist()
        feature_schemas[target] = [
            *target_train.columns.tolist(),
            "p_stopped",
            "p_stopped_prior_fallback",
        ]

    signature_payload = stopped_signature_payload(
        selected_target_specs,
        probability_bundle.cache_signature,
        base_feature_schemas,
        feature_schemas,
        expected_oof_fingerprint,
    )
    signature = canonical_sha256(signature_payload)
    model_paths = [
        target_model_path(
            _power_target_spec(selected_target_specs[target], run_id),
            paths["model_dir"],
        )
        for target in TARGET_COLS
    ]
    required = [
        paths["submit"],
        paths["oof"],
        paths["validation_predictions"],
        paths["fold_metrics"],
        paths["validation_metrics"],
        paths["test_raw_predictions"],
        paths["config"],
        *model_paths,
        *[
            paths["model_dir"] / f"feature_schema_{target}.csv"
            for target in TARGET_COLS
        ],
    ]
    if all(path.exists() for path in required) and strict_stopped_config_matches(
        paths["config"], signature, signature_payload
    ):
        return load_stopped_result(
            selected_target_specs,
            paths,
            expected_signature=signature,
            expected_signature_payload=signature_payload,
            expected_oof=expected_keys,
            reused=True,
        )

    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    test_keys = bundle.base.test_df.loc[:, ["forecast_id", "forecast_kst_dtm"]].copy()
    test_predictions = test_keys.copy()
    test_raw_predictions = test_keys.copy()
    oof_rows: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, Any]] = []
    final_n_estimators: dict[str, int] = {}
    final_weight_normalization: dict[str, float] = {}
    fold_actual_objectives: dict[str, str] = {}
    final_actual_objectives: dict[str, str] = {}

    for target in TARGET_COLS:
        source = selected_target_specs[target]
        spec = _power_target_spec(source, run_id)
        target_iterations: list[int] = []
        for fold in [item for item in rolling_fold_definitions() if item.target == target]:
            train_mask, valid_mask = fold_masks(labels, fold)
            train_index = labels.index[train_mask]
            valid_index = labels.index[valid_mask]
            key = (target, fold.fold_id)
            x_fit = append_stopped_features(
                base_train[target].loc[train_index],
                probability_bundle.fold_train[key],
                probability_bundle.fold_train_prior_fallback[key],
            )
            x_valid = append_stopped_features(
                base_train[target].loc[valid_index],
                probability_bundle.fold_valid[key],
                probability_bundle.fold_valid_prior_fallback[key],
            )
            y_fit_kwh = labels.loc[train_index, target]
            y_valid_kwh = labels.loc[valid_index, target]
            fit_weights, valid_weights, normalization_mean = fit_fold_weights(
                y_fit_kwh, y_valid_kwh, target, source.policy
            )
            model = fit_weighted_model(
                spec=spec,
                target=target,
                x_fit=x_fit,
                y_fit=y_fit_kwh / CAPACITY_KWH[target],
                x_valid=x_valid,
                y_valid=y_valid_kwh / CAPACITY_KWH[target],
                n_estimators=source.max_estimators,
                early_stopping=True,
                sample_weight_fit=fit_weights,
                sample_weight_valid=valid_weights,
            )
            actual_objective = actual_model_objective(model, family)
            if not objective_matches(source.objective, actual_objective, family):
                raise ValueError(
                    f"{run_id} {target} {fold.fold_id}: objective mismatch "
                    f"expected={source.objective} actual={actual_objective}"
                )
            fold_actual_objectives[f"{target}|{fold.fold_id}"] = actual_objective
            iteration = best_iteration(model, source.max_estimators)
            target_iterations.append(iteration)
            pred_cf_raw = np.asarray(model.predict(x_valid), dtype=float)
            pred_raw = pred_cf_raw * CAPACITY_KWH[target]
            frame = prediction_frame(
                labels,
                target,
                valid_mask,
                clip_kwh(pred_raw, target, "capacity"),
                fold.fold_id,
                pred_raw_kwh=pred_raw,
                pred_cf_raw=pred_cf_raw,
            )
            oof_rows.append(frame)
            metrics = metrics_from_predictions(target, frame)
            fold_metric_rows.append(
                {
                    "candidate": run_id,
                    "target": target,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": int(iteration),
                    "weight_kind": source.policy.kind,
                    "weight_alpha": source.policy.alpha,
                    "weight_beta": source.policy.beta,
                    "train_weight_normalization_mean": normalization_mean,
                    "weighted_eval_mae_cf": float(
                        np.average(
                            np.abs(
                                pred_cf_raw
                                - y_valid_kwh.to_numpy(dtype=float) / CAPACITY_KWH[target]
                            ),
                            weights=valid_weights,
                        )
                    ),
                    "one_minus_nmae": metrics["official_one_minus_nmae"],
                    "ficr": metrics["official_ficr"],
                    **metrics,
                }
            )

        final_iteration = max(80, int(np.median(target_iterations)))
        final_n_estimators[target] = final_iteration
        full_mask = labels[target].notna()
        full_index = labels.index[full_mask]
        final_y_kwh = labels.loc[full_index, target]
        fitted_policy = fit_weight_policy(final_y_kwh, target, source.policy)
        final_weight_normalization[target] = fitted_policy.normalization_mean
        x_final = append_stopped_features(
            base_train[target].loc[full_index],
            probability_bundle.final_train[target],
            probability_bundle.final_train_prior_fallback[target],
        )
        x_test = append_stopped_features(
            base_test[target],
            probability_bundle.test[target],
            probability_bundle.test_prior_fallback[target],
        )
        final_model = fit_weighted_model(
            spec=spec,
            target=target,
            x_fit=x_final,
            y_fit=final_y_kwh / CAPACITY_KWH[target],
            x_valid=None,
            y_valid=None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=fitted_policy.transform(final_y_kwh, target),
        )
        final_objective = actual_model_objective(final_model, family)
        if not objective_matches(source.objective, final_objective, family):
            raise ValueError(f"{run_id} {target}: final objective mismatch {final_objective}")
        final_actual_objectives[target] = final_objective
        pred_test_cf = np.asarray(final_model.predict(x_test), dtype=float)
        pred_test_raw = pred_test_cf * CAPACITY_KWH[target]
        test_raw_predictions[target] = pred_test_raw
        test_predictions[target] = clip_kwh(pred_test_raw, target, "capacity")
        save_model(final_model, spec.model_spec(), paths["model_dir"] / target)

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(
        ["target", "fold_id", "forecast_kst_dtm"]
    )
    assert_oof_keys(oof, expected_keys)
    if oof_key_fingerprint(oof) != expected_oof_fingerprint:
        raise ValueError(f"{run_id}: OOF fingerprint mismatch")
    fold_metrics = pd.DataFrame(fold_metric_rows)
    validation_metrics = aggregate_target_metrics(fold_metrics, oof, final_n_estimators)
    if not np.isfinite(test_predictions[TARGET_COLS].to_numpy(dtype=float)).all():
        raise ValueError(f"{run_id}: stopped candidate predictions contain non-finite values")
    for target in TARGET_COLS:
        if not test_predictions[target].between(0.0, CAPACITY_KWH[target]).all():
            raise ValueError(f"{run_id}: prediction outside capacity clip for {target}")

    oof.to_csv(paths["oof"], index=False, encoding="utf-8-sig")
    oof.to_csv(paths["validation_predictions"], index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(paths["fold_metrics"], index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(paths["validation_metrics"], index=False, encoding="utf-8-sig")
    test_predictions.to_csv(paths["submit"], index=False, encoding="utf-8-sig")
    test_raw_predictions.to_csv(
        paths["test_raw_predictions"], index=False, encoding="utf-8-sig"
    )
    for target, columns in feature_schemas.items():
        pd.Series(columns, name="feature").to_csv(
            paths["model_dir"] / f"feature_schema_{target}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    config = {
        **signature_payload,
        "artifact_signature": signature,
        "git_commit": git_commit(),
        "fold_actual_objectives": fold_actual_objectives,
        "final_actual_objectives": final_actual_objectives,
        "final_n_estimators": final_n_estimators,
        "final_weight_normalization_mean": final_weight_normalization,
        "weighted_early_stopping": True,
        "weighted_early_stopping_metric": "mae_capacity_factor",
        "unweighted_official_metrics": True,
        "unweighted_official_model_selection": True,
        "created_at_utc": utc_now_string(),
    }
    paths["config"].write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return load_stopped_result(
        selected_target_specs,
        paths,
        expected_signature=signature,
        expected_signature_payload=signature_payload,
        expected_oof=expected_keys,
    )


def train_target_candidate(
    spec: TargetCandidateSpec,
    bundle: Any,
    output_root: Path = DATA_DIR,
) -> dict[str, Any]:
    paths = target_artifact_paths(spec, output_root)
    labels = bundle.base.train_df.loc[:, ["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    x_train = select_feature_frame(bundle.x_train[spec.target], spec.feature_family)
    x_test = coerce_numeric_frame(bundle.x_test[spec.target].loc[:, x_train.columns])
    feature_columns = list(x_train.columns)
    feature_hash = canonical_sha256(feature_columns)
    full_expected_keys = expected_oof_keys(labels)
    target_expected_keys = expected_target_oof_keys(labels, spec.target)
    full_oof_fingerprint = oof_key_fingerprint(full_expected_keys)
    target_oof_fingerprint = oof_key_fingerprint(target_expected_keys)
    signature_payload = target_signature_payload(
        spec,
        feature_hash,
        feature_count=len(feature_columns),
        full_oof_fingerprint=full_oof_fingerprint,
        target_oof_fingerprint=target_oof_fingerprint,
    )
    signature = canonical_sha256(signature_payload)
    model_path = target_model_path(spec, paths["model_dir"])
    required = [
        paths["oof"],
        paths["fold_metrics"],
        paths["test_raw_predictions"],
        paths["test_predictions"],
        paths["feature_schema"],
        model_path,
        paths["config"],
    ]
    if all(path.exists() for path in required) and strict_config_matches(paths["config"], signature):
        print(f"{spec.run_id}: reusing strict target-signature artifact", flush=True)
        return load_target_result(
            spec,
            paths,
            expected_keys=target_expected_keys,
            expected_signature=signature,
            expected_full_oof_fingerprint=full_oof_fingerprint,
            reused=True,
        )

    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    oof_rows: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, Any]] = []
    fold_iterations: list[int] = []
    fold_objectives: list[str] = []
    target_folds = [fold for fold in rolling_fold_definitions() if fold.target == spec.target]

    for fold in target_folds:
        train_mask, valid_mask = fold_masks(labels, fold)
        y_fit_kwh = labels.loc[train_mask, spec.target]
        y_valid_kwh = labels.loc[valid_mask, spec.target]
        fit_weights, valid_weights, normalization_mean = fit_fold_weights(
            y_fit_kwh,
            y_valid_kwh,
            spec.target,
            spec.policy,
        )
        model = fit_weighted_model(
            spec=spec,
            target=spec.target,
            x_fit=x_train.loc[train_mask],
            y_fit=y_fit_kwh / CAPACITY_KWH[spec.target],
            x_valid=x_train.loc[valid_mask],
            y_valid=y_valid_kwh / CAPACITY_KWH[spec.target],
            n_estimators=spec.max_estimators,
            early_stopping=True,
            sample_weight_fit=fit_weights,
            sample_weight_valid=valid_weights,
        )
        actual_objective = actual_model_objective(model, spec.family)
        if not objective_matches(spec.objective, actual_objective, spec.family):
            raise ValueError(
                f"{spec.run_id} {spec.target} {fold.fold_id}: objective mismatch "
                f"expected={spec.objective} actual={actual_objective}"
            )
        fold_objectives.append(actual_objective)
        iteration = best_iteration(model, spec.max_estimators)
        fold_iterations.append(iteration)
        pred_cf_raw = np.asarray(model.predict(x_train.loc[valid_mask]), dtype=float)
        pred_raw = pred_cf_raw * CAPACITY_KWH[spec.target]
        pred = clip_kwh(pred_raw, spec.target, "capacity")
        frame = prediction_frame(
            labels,
            spec.target,
            valid_mask,
            pred,
            fold.fold_id,
            pred_raw_kwh=pred_raw,
            pred_cf_raw=pred_cf_raw,
        )
        oof_rows.append(frame)
        metrics = metrics_from_predictions(spec.target, frame)
        fold_metric_rows.append(
            {
                "candidate": spec.run_id,
                "target": spec.target,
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
                        np.abs(
                            pred_cf_raw
                            - y_valid_kwh.to_numpy(dtype=float) / CAPACITY_KWH[spec.target]
                        ),
                        weights=valid_weights,
                    )
                ),
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                **metrics,
            }
        )

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(
        ["target", "fold_id", "forecast_kst_dtm"]
    )
    assert_target_oof_keys(oof, target_expected_keys)
    actual_target_oof_fingerprint = oof_key_fingerprint(oof)
    if actual_target_oof_fingerprint != target_oof_fingerprint:
        raise ValueError(f"{spec.run_id}: target OOF fingerprint mismatch")

    final_iteration = max(80, int(np.median(fold_iterations)))
    full_mask = labels[spec.target].notna()
    final_y_kwh = labels.loc[full_mask, spec.target]
    fitted_final_policy = fit_weight_policy(final_y_kwh, spec.target, spec.policy)
    final_model = fit_weighted_model(
        spec=spec,
        target=spec.target,
        x_fit=x_train.loc[full_mask],
        y_fit=final_y_kwh / CAPACITY_KWH[spec.target],
        x_valid=None,
        y_valid=None,
        n_estimators=final_iteration,
        early_stopping=False,
        sample_weight_fit=fitted_final_policy.transform(final_y_kwh, spec.target),
    )
    final_objective = actual_model_objective(final_model, spec.family)
    if not objective_matches(spec.objective, final_objective, spec.family):
        raise ValueError(
            f"{spec.run_id} {spec.target}: final objective mismatch "
            f"expected={spec.objective} actual={final_objective}"
        )
    pred_test_cf = np.asarray(final_model.predict(x_test), dtype=float)
    pred_test_raw = pred_test_cf * CAPACITY_KWH[spec.target]
    pred_test = clip_kwh(pred_test_raw, spec.target, "capacity")
    if not np.isfinite(pred_test_raw).all() or not np.isfinite(pred_test).all():
        raise ValueError(f"{spec.run_id}: target predictions contain non-finite values")
    if (pred_test < 0).any() or (pred_test > CAPACITY_KWH[spec.target]).any():
        raise ValueError(f"{spec.run_id}: target predictions outside capacity clip")

    test_keys = bundle.base.test_df.loc[:, ["forecast_id", "forecast_kst_dtm"]].copy()
    test_raw_predictions = test_keys.assign(**{spec.target: pred_test_raw})
    test_predictions = test_keys.assign(**{spec.target: pred_test})
    fold_metrics = pd.DataFrame(fold_metric_rows)
    oof.to_csv(paths["oof"], index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(paths["fold_metrics"], index=False, encoding="utf-8-sig")
    test_raw_predictions.to_csv(paths["test_raw_predictions"], index=False, encoding="utf-8-sig")
    test_predictions.to_csv(paths["test_predictions"], index=False, encoding="utf-8-sig")
    pd.Series(feature_columns, name="feature").to_csv(
        paths["feature_schema"], index=False, encoding="utf-8-sig"
    )
    save_model(final_model, spec.model_spec(), paths["model_dir"] / spec.target)

    config = {
        **signature_payload,
        "artifact_signature": signature,
        "run_id": spec.run_id,
        "git_commit": git_commit(),
        "actual_objective": final_objective,
        "fold_actual_objectives": fold_objectives,
        "final_n_estimators": final_iteration,
        "final_weight_normalization_mean": fitted_final_policy.normalization_mean,
        "weighted_early_stopping": True,
        "weighted_early_stopping_metric": "mae_capacity_factor",
        "unweighted_official_metrics": True,
        "unweighted_official_model_selection": True,
        "created_at_utc": utc_now_string(),
    }
    paths["config"].write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return load_target_result(
        spec,
        paths,
        expected_keys=target_expected_keys,
        expected_signature=signature,
        expected_full_oof_fingerprint=full_oof_fingerprint,
    )


def _result_run_id(result: dict[str, Any]) -> str:
    run_id = result.get("run_id")
    if run_id:
        return str(run_id)
    spec = result.get("spec")
    if spec is not None and getattr(spec, "run_id", None):
        return str(spec.run_id)
    config = result.get("config") or {}
    if config.get("run_id"):
        return str(config["run_id"])
    candidate = config.get("candidate") or {}
    if candidate.get("run_id"):
        return str(candidate["run_id"])
    raise ValueError("composition source is missing run id")


def _result_family(result: dict[str, Any]) -> str:
    family = result.get("family")
    if family:
        return str(family)
    spec = result.get("spec")
    if spec is not None and getattr(spec, "family", None):
        return str(spec.family)
    candidate = (result.get("config") or {}).get("candidate") or {}
    if candidate.get("family"):
        return str(candidate["family"])
    raise ValueError(f"{_result_run_id(result)}: composition source is missing family")


def _frame(result: dict[str, Any], key: str) -> pd.DataFrame:
    value = result.get(key)
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path_value = (result.get("paths") or {}).get(key)
    if path_value:
        return pd.read_csv(path_value, encoding="utf-8-sig")
    raise ValueError(f"{_result_run_id(result)}: missing {key}")


def _anchor_test_predictions(anchor: dict[str, Any]) -> pd.DataFrame:
    if isinstance(anchor.get("test_predictions"), pd.DataFrame):
        return anchor["test_predictions"].copy()
    paths = anchor.get("paths") or {}
    path = paths.get("submit") or paths.get("test_predictions")
    if path:
        return pd.read_csv(path, encoding="utf-8-sig")
    raise ValueError(f"{_result_run_id(anchor)}: missing test predictions")


def _source_feature_schema(result: dict[str, Any], target: str) -> list[str]:
    if isinstance(result.get("feature_schema"), (list, tuple)):
        return [str(value) for value in result["feature_schema"]]
    schemas = result.get("feature_schemas")
    if isinstance(schemas, dict) and target in schemas:
        return [str(value) for value in schemas[target]]
    paths = result.get("paths") or {}
    feature_path = paths.get("feature_schema")
    if feature_path:
        frame = pd.read_csv(feature_path, encoding="utf-8-sig")
        if list(frame.columns) != ["feature"]:
            raise ValueError(f"{_result_run_id(result)}: invalid feature schema file")
        return frame["feature"].astype(str).tolist()
    model_dir = paths.get("model_dir")
    if model_dir:
        candidate_path = Path(model_dir) / f"feature_schema_{target}.csv"
        if candidate_path.exists():
            frame = pd.read_csv(candidate_path, encoding="utf-8-sig")
            if list(frame.columns) != ["feature"]:
                raise ValueError(f"{_result_run_id(result)}: invalid feature schema file")
            return frame["feature"].astype(str).tolist()
    raise ValueError(f"{_result_run_id(result)}: missing feature schema for {target}")


def _assert_signature(config: dict[str, Any], fields: tuple[str, ...], run_id: str) -> None:
    missing = [field for field in fields if field not in config]
    if missing:
        raise ValueError(f"{run_id}: artifact signature payload missing fields {missing}")
    payload = {field: config[field] for field in fields}
    if canonical_sha256(payload) != config.get("artifact_signature"):
        raise ValueError(f"{run_id}: artifact signature mismatch")


def _normalize_prediction_keys(frame: pd.DataFrame, run_id: str) -> pd.DataFrame:
    required = ["forecast_id", "forecast_kst_dtm"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{run_id}: test key mismatch: missing {missing}")
    keys = frame.loc[:, required].copy()
    keys["forecast_kst_dtm"] = pd.to_datetime(keys["forecast_kst_dtm"])
    if keys.duplicated(required).any():
        raise ValueError(f"{run_id}: test key mismatch: duplicate keys")
    return keys.reset_index(drop=True)


def _validate_oof_prediction_evidence(
    oof: pd.DataFrame,
    run_id: str,
    expected_targets: set[str],
) -> None:
    if tuple(oof.columns) != CANONICAL_OOF_PREDICTION_COLUMNS:
        raise ValueError(f"{run_id}: canonical OOF columns mismatch")
    if set(oof["target"].astype(str)) != expected_targets:
        raise ValueError(f"{run_id}: OOF target mismatch")
    numeric_columns = [
        "actual",
        "prediction",
        "prediction_raw",
        "prediction_cf_raw",
        "residual",
        "abs_error",
        "error_rate",
    ]
    numeric = oof[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{run_id}: non-finite OOF prediction evidence")
    timestamps = pd.to_datetime(oof["forecast_kst_dtm"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{run_id}: invalid OOF timestamp")
    capacities = oof["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    actual = numeric["actual"].to_numpy(dtype=float)
    prediction = numeric["prediction"].to_numpy(dtype=float)
    prediction_raw = numeric["prediction_raw"].to_numpy(dtype=float)
    prediction_cf_raw = numeric["prediction_cf_raw"].to_numpy(dtype=float)
    residual = prediction - actual
    if ((prediction < 0.0) | (prediction > capacities)).any():
        raise ValueError(f"{run_id}: clipped OOF prediction outside capacity")
    derived = {
        "prediction_cf_raw": (prediction_raw / capacities, prediction_cf_raw),
        "residual": (residual, numeric["residual"].to_numpy(dtype=float)),
        "abs_error": (np.abs(residual), numeric["abs_error"].to_numpy(dtype=float)),
        "error_rate": (
            np.abs(residual) / capacities,
            numeric["error_rate"].to_numpy(dtype=float),
        ),
    }
    for field, (expected, actual_values) in derived.items():
        if not np.allclose(expected, actual_values, rtol=1e-10, atol=1e-8):
            raise ValueError(f"{run_id}: canonical OOF {field} mismatch")
    expected_official = actual >= capacities * 0.10
    actual_official = oof["is_official_eval"].astype(bool).to_numpy()
    if not np.array_equal(expected_official, actual_official):
        raise ValueError(f"{run_id}: canonical OOF official flag mismatch")
    if not np.array_equal(timestamps.dt.month.to_numpy(), oof["month"].to_numpy()):
        raise ValueError(f"{run_id}: OOF key mismatch: canonical month")
    if not np.array_equal(timestamps.dt.hour.to_numpy(), oof["hour"].to_numpy()):
        raise ValueError(f"{run_id}: OOF key mismatch: canonical hour")


def _validate_fold_metric_evidence(
    fold_metrics: pd.DataFrame,
    oof: pd.DataFrame,
    run_id: str,
) -> None:
    required = {
        "candidate",
        "target",
        "fold_id",
        "valid_rows",
        "one_minus_nmae",
        "ficr",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
        "mae",
    }
    missing = sorted(required - set(fold_metrics.columns))
    if missing:
        raise ValueError(f"{run_id}: fold metric columns missing {missing}")
    if set(fold_metrics["candidate"].astype(str)) != {run_id}:
        raise ValueError(f"{run_id}: fold metric candidate mismatch")
    expected_pairs = (
        oof.loc[:, ["target", "fold_id"]]
        .drop_duplicates()
        .sort_values(["target", "fold_id"])
        .reset_index(drop=True)
    )
    actual_pairs = fold_metrics.loc[:, ["target", "fold_id"]]
    if actual_pairs.duplicated().any():
        raise ValueError(f"{run_id}: fold metric identity duplicate")
    actual_pairs = actual_pairs.sort_values(["target", "fold_id"]).reset_index(drop=True)
    if not actual_pairs.equals(expected_pairs):
        raise ValueError(f"{run_id}: fold metric identity mismatch")
    finite_columns = [
        column
        for column in (
            "one_minus_nmae",
            "ficr",
            "official_one_minus_nmae",
            "official_ficr",
            "official_score",
            "mae",
        )
        if column in fold_metrics
    ]
    finite = fold_metrics[finite_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(finite.to_numpy(dtype=float)).all():
        raise ValueError(f"{run_id}: non-finite fold metric evidence")

    comparable_fields = (
        "rows",
        "official_eval_rows",
        "mae",
        "rmse",
        "normalized_mae",
        "official_nmae",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
    )
    for row in fold_metrics.to_dict("records"):
        target = str(row["target"])
        fold_id = str(row["fold_id"])
        part = oof.loc[
            oof["target"].astype(str).eq(target)
            & oof["fold_id"].astype(str).eq(fold_id)
        ]
        recomputed = metrics_from_predictions(target, part)
        if int(row["valid_rows"]) != len(part):
            raise ValueError(f"{run_id}: fold metric recomputation mismatch for valid_rows")
        for field in comparable_fields:
            if field not in fold_metrics.columns:
                continue
            if not np.isclose(
                float(row[field]),
                float(recomputed[field]),
                rtol=1e-9,
                atol=1e-8,
            ):
                raise ValueError(
                    f"{run_id}: fold metric recomputation mismatch for {target}/{fold_id}/{field}"
                )
        alias_pairs = {
            "one_minus_nmae": "official_one_minus_nmae",
            "ficr": "official_ficr",
        }
        for alias, canonical in alias_pairs.items():
            if not np.isclose(
                float(row[alias]),
                float(recomputed[canonical]),
                rtol=1e-9,
                atol=1e-8,
            ):
                raise ValueError(
                    f"{run_id}: fold metric recomputation mismatch for {target}/{fold_id}/{alias}"
                )


def _validate_anchor(anchor: dict[str, Any]) -> dict[str, Any]:
    run_id = _result_run_id(anchor)
    family = _result_family(anchor)
    if PHASE1_ANCHOR_IDS.get(family) != run_id:
        raise ValueError(f"{run_id}: expected Phase 1 alpha-2.25 anchor for {family}")
    config = anchor.get("config")
    if not isinstance(config, dict):
        config_path = (anchor.get("paths") or {}).get("config")
        if not config_path:
            raise ValueError(f"{run_id}: missing anchor config")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        anchor["config"] = config
    _assert_signature(config, ANCHOR_SIGNATURE_FIELDS, run_id)
    if config.get("candidate") != PHASE1_ANCHOR_CANDIDATES[family]:
        raise ValueError(f"{run_id}: anchor candidate spec mismatch")
    if config.get("fold_schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError(f"{run_id}: fold schema version mismatch")
    if config.get("fold_schema_fingerprint") != fold_schema_fingerprint():
        raise ValueError(f"{run_id}: fold schema fingerprint mismatch")
    configured_fingerprint = config.get("oof_key_fingerprint")
    if configured_fingerprint != FROZEN_FULL_OOF_KEY_FINGERPRINT:
        raise ValueError(f"{run_id}: OOF fingerprint mismatch")

    oof = _frame(anchor, "oof")
    _validate_oof_prediction_evidence(oof, run_id, set(TARGET_COLS))
    if oof_key_fingerprint(oof) != FROZEN_FULL_OOF_KEY_FINGERPRINT:
        raise ValueError(f"{run_id}: OOF fingerprint mismatch")
    if oof[["target", "fold_id", "forecast_kst_dtm"]].duplicated().any():
        raise ValueError(f"{run_id}: OOF key mismatch: duplicate keys")

    expected_hashes = config["feature_schema_hashes"]
    expected_counts = config["feature_counts"]
    if set(expected_hashes) != set(TARGET_COLS) or set(expected_counts) != set(TARGET_COLS):
        raise ValueError(f"{run_id}: incomplete anchor feature schema fingerprints")
    for target in TARGET_COLS:
        schema = _source_feature_schema(anchor, target)
        if (
            canonical_sha256(schema) != expected_hashes[target]
            or len(schema) != int(expected_counts[target])
        ):
            raise ValueError(f"{run_id}: feature schema fingerprint mismatch for {target}")

    fold_metrics = _frame(anchor, "fold_metrics")
    _validate_fold_metric_evidence(fold_metrics, oof, run_id)
    test_predictions = _anchor_test_predictions(anchor)
    _normalize_prediction_keys(test_predictions, run_id)
    if any(target not in test_predictions for target in TARGET_COLS):
        raise ValueError(f"{run_id}: missing test target predictions")
    return {
        **anchor,
        "run_id": run_id,
        "family": family,
        "config": config,
        "oof": oof,
        "fold_metrics": fold_metrics,
        "test_predictions": test_predictions,
    }


def _validate_target_source(
    result: dict[str, Any],
    anchor: dict[str, Any],
) -> dict[str, Any]:
    run_id = _result_run_id(result)
    spec = result.get("spec")
    if not isinstance(spec, TargetCandidateSpec):
        raise ValueError(f"{run_id}: target source is missing TargetCandidateSpec")
    declared = {candidate.run_id: candidate for candidate in phase2_target_specs()}
    if run_id not in declared or asdict(spec) != asdict(declared[run_id]):
        raise ValueError(f"{run_id}: target source is not a declared Phase 2 candidate")
    if spec.family != anchor["family"]:
        raise ValueError(f"{run_id}: target family mismatch")
    if spec.target not in {"kpx_group_1", "kpx_group_3"}:
        raise ValueError(f"{run_id}: target is outside Phase 2 composition scope")

    config = result.get("config")
    if not isinstance(config, dict):
        config_path = (result.get("paths") or {}).get("config")
        if not config_path:
            raise ValueError(f"{run_id}: missing target config")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config.get("candidate") != asdict(spec):
        raise ValueError(f"{run_id}: candidate config mismatch")
    _assert_signature(config, TARGET_SIGNATURE_FIELDS, run_id)
    if config.get("fold_schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError(f"{run_id}: fold schema version mismatch")
    if config.get("fold_schema_fingerprint") != fold_schema_fingerprint():
        raise ValueError(f"{run_id}: fold schema fingerprint mismatch")
    if config.get("full_oof_key_fingerprint") != FROZEN_FULL_OOF_KEY_FINGERPRINT:
        raise ValueError(f"{run_id}: OOF fingerprint mismatch")

    source_oof = _frame(result, "oof")
    _validate_oof_prediction_evidence(source_oof, run_id, {spec.target})
    expected = anchor["oof"].loc[
        anchor["oof"]["target"].astype(str).eq(spec.target),
        ["target", "fold_id", "forecast_kst_dtm"],
    ]
    try:
        assert_target_oof_keys(source_oof, expected)
    except ValueError as exc:
        raise ValueError(f"{run_id}: OOF key mismatch: {exc}") from exc
    target_fingerprint = oof_key_fingerprint(source_oof)
    if config.get("target_oof_key_fingerprint") != target_fingerprint:
        raise ValueError(f"{run_id}: target OOF fingerprint mismatch")
    feature_schema = _source_feature_schema(result, spec.target)
    if (
        canonical_sha256(feature_schema) != config.get("feature_hash")
        or len(feature_schema) != int(config.get("feature_count", -1))
    ):
        raise ValueError(f"{run_id}: feature schema fingerprint mismatch")

    fold_metrics = _frame(result, "fold_metrics")
    _validate_fold_metric_evidence(fold_metrics, source_oof, run_id)
    test_predictions = _frame(result, "test_predictions")
    anchor_test_keys = _normalize_prediction_keys(anchor["test_predictions"], anchor["run_id"])
    test_keys = _normalize_prediction_keys(test_predictions, run_id)
    if not test_keys.equals(anchor_test_keys):
        raise ValueError(f"{run_id}: test key mismatch")
    if spec.target not in test_predictions:
        raise ValueError(f"{run_id}: missing target test prediction")
    return {
        **result,
        "run_id": run_id,
        "family": spec.family,
        "config": config,
        "oof": source_oof,
        "fold_metrics": fold_metrics,
        "test_predictions": test_predictions,
        "feature_schema": feature_schema,
    }


def _target_robust(result: dict[str, Any], target: str) -> float:
    part = result["fold_metrics"].loc[
        result["fold_metrics"]["target"].astype(str).eq(target)
    ]
    return robust_score(part["official_score"])


def composed_artifact_paths(family: str, output_root: Path = DATA_DIR) -> dict[str, Path]:
    if family not in COMPOSED_CANDIDATE_IDS:
        raise ValueError(f"Unknown composed family: {family}")
    run_id = COMPOSED_CANDIDATE_IDS[family]
    model_dir = output_root / f"{run_id}_models"
    return {
        "model_dir": model_dir,
        "submit": output_root / f"{run_id}_submit.csv",
        "oof": model_dir / "oof_predictions.csv",
        "fold_metrics": model_dir / "fold_metrics.csv",
        "config": model_dir / "candidate_config.json",
    }


def compose_family_candidate(
    anchor: dict[str, Any],
    target_results: list[dict[str, Any]] | tuple[dict[str, Any], ...] | dict[str, Any],
    output_root: Path = DATA_DIR,
) -> dict[str, Any]:
    """Compose a family from validated target artifacts without retraining models."""
    anchor = _validate_anchor(dict(anchor))
    if isinstance(target_results, dict):
        target_results = [target_results]
    validated_targets = [
        _validate_target_source(dict(result), anchor) for result in target_results
    ]
    candidate_ids = [_result_run_id(result) for result in validated_targets]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("duplicate target candidate source")

    anchor_sources = {
        target: {
            **anchor,
            "oof": anchor["oof"].loc[
                anchor["oof"]["target"].astype(str).eq(target)
            ].copy(),
            "fold_metrics": anchor["fold_metrics"].loc[
                anchor["fold_metrics"]["target"].astype(str).eq(target)
            ].copy(),
        }
        for target in TARGET_COLS
    }
    selected: dict[str, dict[str, Any]] = {"kpx_group_2": anchor_sources["kpx_group_2"]}
    selection_scores: dict[str, dict[str, float]] = {}
    for target in ("kpx_group_1", "kpx_group_3"):
        choices = [anchor_sources[target]] + [
            result for result in validated_targets if result["spec"].target == target
        ]
        selection_scores[target] = {
            _result_run_id(result): _target_robust(result, target) for result in choices
        }
        selected[target] = sorted(
            choices,
            key=lambda result: (-_target_robust(result, target), _result_run_id(result)),
        )[0]

    run_id = COMPOSED_CANDIDATE_IDS[anchor["family"]]
    oof_parts = []
    metric_parts = []
    source_runs: dict[str, str] = {}
    feature_sources: dict[str, dict[str, Any]] = {}
    for target in TARGET_COLS:
        source = selected[target]
        source_run = _result_run_id(source)
        source_runs[target] = source_run
        oof_parts.append(source["oof"].loc[source["oof"]["target"].eq(target)].copy())
        metrics = source["fold_metrics"].loc[
            source["fold_metrics"]["target"].eq(target)
        ].copy()
        metrics["source_run_id"] = source_run
        metrics["candidate"] = run_id
        metric_parts.append(metrics)
        source_config = source["config"]
        if source is anchor_sources.get(target):
            schema_hash = source_config["feature_schema_hashes"][target]
        else:
            schema_hash = source_config["feature_hash"]
        feature_sources[target] = {
            "run_id": source_run,
            "artifact_signature": source_config["artifact_signature"],
            "feature_schema_hash": schema_hash,
        }

    oof = pd.concat(oof_parts, ignore_index=True).sort_values(
        ["target", "fold_id", "forecast_kst_dtm"]
    ).reset_index(drop=True)
    try:
        assert_oof_keys(oof, anchor["oof"])
    except ValueError as exc:
        raise ValueError(f"{run_id}: OOF key mismatch: {exc}") from exc
    if oof_key_fingerprint(oof) != FROZEN_FULL_OOF_KEY_FINGERPRINT:
        raise ValueError(f"{run_id}: OOF fingerprint mismatch")
    fold_metrics = pd.concat(metric_parts, ignore_index=True)

    anchor_test = anchor["test_predictions"].reset_index(drop=True)
    test_predictions = anchor_test.loc[:, ["forecast_id", "forecast_kst_dtm"]].copy()
    for target in TARGET_COLS:
        source_test = selected[target]["test_predictions"].reset_index(drop=True)
        test_predictions[target] = pd.to_numeric(source_test[target], errors="raise")
    values = test_predictions[TARGET_COLS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{run_id}: composed test predictions contain non-finite values")
    for target in TARGET_COLS:
        if not test_predictions[target].between(0.0, CAPACITY_KWH[target]).all():
            raise ValueError(f"{run_id}: composed prediction outside capacity for {target}")

    target_robust = {
        target: _target_robust(
            {"fold_metrics": fold_metrics.loc[fold_metrics["target"].eq(target)]},
            target,
        )
        for target in TARGET_COLS
    }
    anchor_robust = robust_score(anchor["fold_metrics"]["official_score"])
    composed_robust = robust_score(fold_metrics["official_score"])
    payload = {
        "run_id": run_id,
        "family": anchor["family"],
        "anchor_run_id": anchor["run_id"],
        "anchor_robust_score": anchor_robust,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "full_oof_key_fingerprint": FROZEN_FULL_OOF_KEY_FINGERPRINT,
        "selected_source_runs": source_runs,
        "source_artifacts": feature_sources,
        "selection_target_robust": selection_scores,
        "unchanged_targets_retrained": False,
    }
    config = {
        **payload,
        "artifact_signature": canonical_sha256(payload),
        "created_at_utc": utc_now_string(),
    }
    paths = composed_artifact_paths(anchor["family"], Path(output_root))
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    oof.to_csv(paths["oof"], index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(paths["fold_metrics"], index=False, encoding="utf-8-sig")
    test_predictions.to_csv(paths["submit"], index=False, encoding="utf-8-sig")
    write_strict_json(paths["config"], config)

    target_mean_scores = [
        float(fold_metrics.loc[fold_metrics["target"].eq(target), "official_score"].mean())
        for target in TARGET_COLS
    ]
    return {
        "run_id": run_id,
        "family": anchor["family"],
        "anchor_run_id": anchor["run_id"],
        "anchor_robust_score": anchor_robust,
        "mean_score": float(np.mean(target_mean_scores)),
        "robust_score": composed_robust,
        "robust_delta": composed_robust - anchor_robust,
        "fold_score_std": float(fold_metrics["official_score"].std(ddof=0)),
        "mean_one_minus_nmae": float(fold_metrics["official_one_minus_nmae"].mean()),
        "mean_ficr": float(fold_metrics["official_ficr"].mean()),
        "mean_mae": float(fold_metrics["mae"].mean()),
        "target_robust": target_robust,
        "selected_source_runs": source_runs,
        "selection_target_robust": selection_scores,
        "oof": oof,
        "fold_metrics": fold_metrics,
        "test_predictions": test_predictions,
        "config": config,
        "paths": {key: str(value) for key, value in paths.items()},
    }


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return report_json_safe(frame.astype(object).where(pd.notna(frame), None).to_dict("records"))


def _normalize_stopped_rows(stopped_results: Any) -> list[dict[str, Any]]:
    if isinstance(stopped_results, dict):
        if "family" in stopped_results:
            rows = [stopped_results]
        else:
            rows = []
            for family, value in stopped_results.items():
                if isinstance(value, dict):
                    rows.append({"family": family, **value})
    elif isinstance(stopped_results, (list, tuple)):
        rows = list(stopped_results)
    else:
        raise ValueError("stopped results must be a mapping or sequence")
    normalized = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("family"):
            raise ValueError("stopped gate row is missing family")
        family = str(row["family"])
        if family not in STOPPED_CANDIDATE_IDS:
            raise ValueError(f"unknown stopped gate family: {family}")
        passed = bool(row.get("pass", row.get("passed", False)))
        status = str(row.get("status", "")).upper()
        if status not in {"PASS", "FAIL", "SKIP"}:
            raise ValueError(f"{family}: invalid stopped gate status")
        if passed != (status == "PASS"):
            raise ValueError(f"{family}: stopped pass/status mismatch")
        if row.get("candidate") != STOPPED_CANDIDATE_IDS[family]:
            raise ValueError(f"{family}: stopped candidate identity mismatch")
        gain_values = np.asarray(
            [row.get("overall_gain"), row.get("group3_gain")], dtype=float
        )
        if not np.isfinite(gain_values).all():
            raise ValueError(f"{family}: finite stopped gate evidence required")
        classifier_values = np.asarray(
            [
                row.get("classifier_roc_auc"),
                row.get("classifier_average_precision"),
                row.get("classifier_brier"),
            ],
            dtype=float,
        )
        if not np.isfinite(classifier_values).all():
            raise ValueError(f"{family}: finite stopped classifier evidence required")
        if ((classifier_values < 0.0) | (classifier_values > 1.0)).any():
            raise ValueError(f"{family}: stopped classifier evidence outside [0, 1]")
        guard = row.get("other_target_guard_pass")
        if not isinstance(guard, (bool, np.bool_)):
            raise ValueError(f"{family}: stopped gate guard evidence missing")
        overall_pass = bool(
            gain_values[0] + STOPPED_GATE_EPS >= STOPPED_OVERALL_GAIN_THRESHOLD
        )
        group3_pass = bool(
            gain_values[1] + STOPPED_GATE_EPS >= STOPPED_GROUP3_GAIN_THRESHOLD
        )
        gain_pass = bool(overall_pass or group3_pass)
        if status != "SKIP" and passed != bool(gain_pass and guard):
            raise ValueError(f"{family}: stopped gate decision mismatch")
        reason = str(row.get("reason", ""))
        if status == "SKIP":
            if reason != STOPPED_CONDITIONAL_SKIP_REASON:
                raise ValueError(f"{family}: conditional stopped reason mismatch")
        else:
            if not guard:
                expected_reason = "other_target_drop_exceeds_0.001"
            elif not gain_pass:
                expected_reason = "insufficient_overall_and_group3_gain"
            else:
                expected_reason = "overall_gain" if overall_pass else "group3_gain"
            if reason != expected_reason:
                raise ValueError(f"{family}: stopped gate reason mismatch")
        normalized.append(
            {
                **row,
                "family": family,
                "status": status,
                "pass": passed,
            }
        )
    families = [row["family"] for row in normalized]
    if len(families) != len(set(families)):
        raise ValueError("unique stopped gate rows are required")
    if set(families) != set(STOPPED_CANDIDATE_IDS):
        raise ValueError("stopped gate rows for all families are required")
    by_family = {row["family"]: row for row in normalized}
    lgb_status = by_family["lightgbm"]["status"]
    if lgb_status == "SKIP":
        raise ValueError("LightGBM stopped gate row cannot be skipped")
    expected_conditional_status = {"PASS", "FAIL"} if lgb_status == "PASS" else {"SKIP"}
    for family in ("catboost", "xgboost"):
        if by_family[family]["status"] not in expected_conditional_status:
            raise ValueError(f"{family}: conditional stopped status mismatch")
    classifier_tuples = {
        (
            row["classifier_roc_auc"],
            row["classifier_average_precision"],
            row["classifier_brier"],
        )
        for row in normalized
    }
    if len(classifier_tuples) != 1:
        raise ValueError("stopped classifier evidence must match across family rows")
    return [by_family[family] for family in ("lightgbm", "catboost", "xgboost")]


def _allowed_target_source_ids(family: str, target: str) -> set[str]:
    allowed = {PHASE1_ANCHOR_IDS[family]}
    allowed.update(
        spec.run_id
        for spec in phase2_target_specs()
        if spec.family == family and spec.target == target
    )
    return allowed


def _validate_composed_summary_result(result: dict[str, Any], family: str) -> None:
    run_id = _result_run_id(result)
    expected_run_id = COMPOSED_CANDIDATE_IDS[family]
    if run_id != expected_run_id:
        raise ValueError(f"{family}: composed candidate id mismatch")
    anchor_id = str(result.get("anchor_run_id", ""))
    if anchor_id != PHASE1_ANCHOR_IDS[family]:
        raise ValueError(f"{family}: anchor id mismatch")
    selected = result.get("selected_source_runs")
    if not isinstance(selected, dict) or set(selected) != set(TARGET_COLS):
        raise ValueError(f"{run_id}: incomplete selected source runs")
    if selected["kpx_group_2"] != anchor_id:
        raise ValueError(f"{run_id}: Group 2 source must be Phase 1 anchor")
    for target in ("kpx_group_1", "kpx_group_3"):
        if selected[target] not in _allowed_target_source_ids(family, target):
            raise ValueError(f"{run_id}: undeclared target source for {target}")

    config = result.get("config")
    if not isinstance(config, dict):
        config_path = (result.get("paths") or {}).get("config")
        if not config_path:
            raise ValueError(f"{run_id}: missing composed config")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    missing = [field for field in COMPOSED_SIGNATURE_FIELDS if field not in config]
    if missing:
        raise ValueError(f"{run_id}: composed signature fields missing {missing}")
    signature_payload = {field: config[field] for field in COMPOSED_SIGNATURE_FIELDS}
    if canonical_sha256(signature_payload) != config.get("artifact_signature"):
        raise ValueError(f"{run_id}: composed artifact signature mismatch")
    if (
        config.get("run_id") != run_id
        or config.get("family") != family
        or config.get("anchor_run_id") != anchor_id
        or config.get("selected_source_runs") != selected
    ):
        raise ValueError(f"{run_id}: composed config identity mismatch")
    if config.get("fold_schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError(f"{run_id}: composed fold schema version mismatch")
    if config.get("fold_schema_fingerprint") != fold_schema_fingerprint():
        raise ValueError(f"{run_id}: composed fold schema fingerprint mismatch")
    if config.get("full_oof_key_fingerprint") != FROZEN_FULL_OOF_KEY_FINGERPRINT:
        raise ValueError(f"{run_id}: composed OOF fingerprint mismatch")
    if config.get("unchanged_targets_retrained") is not False:
        raise ValueError(f"{run_id}: unchanged target retraining provenance mismatch")
    selection_scores = config.get("selection_target_robust")
    if not isinstance(selection_scores, dict) or set(selection_scores) != {
        "kpx_group_1",
        "kpx_group_3",
    }:
        raise ValueError(f"{run_id}: selection target robust metadata mismatch")
    for target, scores in selection_scores.items():
        if (
            not isinstance(scores, dict)
            or selected[target] not in scores
            or not scores
            or not np.isfinite(np.asarray(list(scores.values()), dtype=float)).all()
        ):
            raise ValueError(f"{run_id}: selection target robust metadata mismatch")
    source_artifacts = config.get("source_artifacts")
    if not isinstance(source_artifacts, dict) or set(source_artifacts) != set(TARGET_COLS):
        raise ValueError(f"{run_id}: source artifact metadata mismatch")
    for target, source_run in selected.items():
        metadata = source_artifacts.get(target)
        if (
            not isinstance(metadata, dict)
            or metadata.get("run_id") != source_run
            or not isinstance(metadata.get("artifact_signature"), str)
            or not metadata["artifact_signature"]
            or not isinstance(metadata.get("feature_schema_hash"), str)
            or not metadata["feature_schema_hash"]
        ):
            raise ValueError(f"{run_id}: source artifact metadata mismatch for {target}")

    folds = result.get("fold_metrics")
    if not isinstance(folds, pd.DataFrame):
        raise ValueError(f"{run_id}: missing composed fold metrics")
    required_columns = {
        "candidate",
        "source_run_id",
        "target",
        "fold_id",
        "official_score",
        "official_one_minus_nmae",
        "official_ficr",
        "mae",
    }
    if not required_columns.issubset(folds.columns):
        raise ValueError(f"{run_id}: incomplete composed fold metric columns")
    expected_pairs = {
        (fold.target, fold.fold_id) for fold in rolling_fold_definitions()
    }
    actual_pairs = list(zip(folds["target"].astype(str), folds["fold_id"].astype(str)))
    if len(actual_pairs) != len(expected_pairs) or set(actual_pairs) != expected_pairs:
        raise ValueError(f"{run_id}: composed fold metric identity mismatch")
    if set(folds["candidate"].astype(str)) != {run_id}:
        raise ValueError(f"{run_id}: composed fold candidate mismatch")
    expected_fold_sources = folds["target"].map(selected).astype(str)
    if not folds["source_run_id"].astype(str).equals(expected_fold_sources):
        raise ValueError(f"{run_id}: composed fold source mismatch")
    finite = folds[
        ["official_score", "official_one_minus_nmae", "official_ficr", "mae"]
    ].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(finite.to_numpy(dtype=float)).all():
        raise ValueError(f"{run_id}: non-finite composed fold metrics")
    expected_metrics = {
        "mean_score": float(folds["official_score"].mean()),
        "robust_score": robust_score(folds["official_score"]),
        "fold_score_std": float(folds["official_score"].std(ddof=0)),
        "mean_one_minus_nmae": float(folds["official_one_minus_nmae"].mean()),
        "mean_ficr": float(folds["official_ficr"].mean()),
        "mean_mae": float(folds["mae"].mean()),
    }
    for field, expected in expected_metrics.items():
        if not np.isclose(float(result.get(field)), expected, rtol=1e-9, atol=1e-8):
            raise ValueError(f"{run_id}: composed metric mismatch for {field}")
    target_robust = result.get("target_robust")
    if not isinstance(target_robust, dict) or set(target_robust) != set(TARGET_COLS):
        raise ValueError(f"{run_id}: composed target robust identity mismatch")
    for target in TARGET_COLS:
        expected = robust_score(
            folds.loc[folds["target"].astype(str).eq(target), "official_score"]
        )
        if not np.isclose(float(target_robust[target]), expected, rtol=1e-9, atol=1e-8):
            raise ValueError(f"{run_id}: composed target robust mismatch for {target}")
    signed_anchor_robust = float(config.get("anchor_robust_score"))
    anchor_robust = float(result.get("anchor_robust_score"))
    robust_delta = float(result.get("robust_delta"))
    if (
        not np.isfinite([signed_anchor_robust, anchor_robust]).all()
        or not np.isclose(
            anchor_robust,
            signed_anchor_robust,
            rtol=1e-9,
            atol=1e-8,
        )
    ):
        raise ValueError(f"{run_id}: signed anchor robust mismatch")
    if (
        not np.isfinite([anchor_robust, robust_delta]).all()
        or not np.isclose(
            robust_delta,
            expected_metrics["robust_score"] - signed_anchor_robust,
            rtol=1e-9,
            atol=1e-8,
        )
    ):
        raise ValueError(f"{run_id}: composed metric mismatch for anchor delta")


def create_group3_summary(
    family_results: list[dict[str, Any]],
    stopped_results: Any,
    report_dir: Path = Path("reports"),
) -> dict[str, Any]:
    """Write the finite Phase 2 analysis payload used by the existing dashboard."""
    if len(family_results) != 3:
        raise ValueError("Group 3 summary requires exactly three family candidates")
    families = [_result_family(result) for result in family_results]
    if set(families) != set(PHASE1_ANCHOR_IDS) or len(families) != len(set(families)):
        raise ValueError("Group 3 summary requires unique LightGBM/CatBoost/XGBoost families")
    for result, family in zip(family_results, families):
        _validate_composed_summary_result(result, family)
    stopped_rows = _normalize_stopped_rows(stopped_results)

    summary_rows = []
    target_rows = []
    fold_frames = []
    for result in family_results:
        family = _result_family(result)
        run_id = _result_run_id(result)
        selected_sources = result.get("selected_source_runs") or {}
        target_robust = result.get("target_robust") or {}
        if set(selected_sources) != set(TARGET_COLS) or set(target_robust) != set(TARGET_COLS):
            raise ValueError(f"{run_id}: incomplete target source/robust summary")
        summary_rows.append(
            {
                "candidate": run_id,
                "family": family,
                "feature_family": "target_composed",
                "objective": "target_specific",
                "weight_kind": "generation",
                "mean_score": float(result["mean_score"]),
                "robust_score": float(result["robust_score"]),
                "fold_score_std": float(result["fold_score_std"]),
                "mean_one_minus_nmae": float(result["mean_one_minus_nmae"]),
                "mean_ficr": float(result["mean_ficr"]),
                "mean_mae": float(result["mean_mae"]),
                "anchor_candidate": str(result["anchor_run_id"]),
                "anchor_robust_score": float(result["anchor_robust_score"]),
                "robust_delta": float(result["robust_delta"]),
                "g1_source": str(selected_sources["kpx_group_1"]),
                "g2_source": str(selected_sources["kpx_group_2"]),
                "g3_source": str(selected_sources["kpx_group_3"]),
                "submit_path": str((result.get("paths") or {}).get("submit", "")),
                "oof_predictions_path": str((result.get("paths") or {}).get("oof", "")),
            }
        )
        for target in TARGET_COLS:
            target_rows.append(
                {
                    "candidate": run_id,
                    "family": family,
                    "target": target,
                    "source_run_id": str(selected_sources[target]),
                    "robust_score": float(target_robust[target]),
                }
            )
        folds = result.get("fold_metrics")
        if isinstance(folds, pd.DataFrame):
            fold_frames.append(folds.assign(candidate=run_id, family=family))

    summary = pd.DataFrame(summary_rows).sort_values(
        ["robust_score", "candidate"], ascending=[False, True]
    ).reset_index(drop=True)
    target_df = pd.DataFrame(target_rows)
    stopped_df = pd.DataFrame(stopped_rows)
    fold_df = pd.concat(fold_frames, ignore_index=True) if fold_frames else pd.DataFrame()
    if not np.isfinite(
        summary[
            [
                "mean_score",
                "robust_score",
                "fold_score_std",
                "mean_one_minus_nmae",
                "mean_ficr",
                "mean_mae",
                "anchor_robust_score",
                "robust_delta",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError("Group 3 summary contains non-finite candidate metrics")

    analysis_dir = Path(report_dir) / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_path = analysis_dir / "gbdt_v3_group3_summary.csv"
    target_path = analysis_dir / "gbdt_v3_group3_target_robust.csv"
    stopped_path = analysis_dir / "gbdt_v3_stopped_power_gate.csv"
    json_path = analysis_dir / "gbdt_v3_group3_analysis.json"
    report_path = Path(report_dir) / "gbdt_v3_group3_report_ko.md"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    target_df.to_csv(target_path, index=False, encoding="utf-8-sig")
    stopped_df.to_csv(stopped_path, index=False, encoding="utf-8-sig")

    best = summary.iloc[0]
    lgb_gate = next(
        (row for row in stopped_rows if row["family"] == "lightgbm"),
        None,
    )
    stopped_decision = str(lgb_gate["status"])
    classifier_evidence = stopped_rows[0]
    lines = [
        "# GBDT V3 Phase 2 Group 3 최적화",
        "",
        "## 결론",
        f"- 비교 family: `{len(summary)}`개",
        f"- 최고 조합 후보: `{best['candidate']}`",
        f"- 최고 robust score: `{best['robust_score']:.6f}`",
        f"- stopped probability gate: `{stopped_decision}`",
        f"- stopped classifier ROC-AUC: `{classifier_evidence['classifier_roc_auc']:.6f}`",
        f"- stopped classifier Average Precision(AP): `{classifier_evidence['classifier_average_precision']:.6f}`",
        f"- stopped classifier Brier: `{classifier_evidence['classifier_brier']:.6f}`",
        "- cutout probability: `EXCLUDED` (v2 gate 유효 fold 0개; 사전 선언 조건 미충족)",
        "- Group 2는 Phase 1 alpha=2.25 anchor를 그대로 사용했고 재학습하지 않았습니다.",
        "",
        "## 타깃별 선택 source",
        "| family | Group 1 | Group 2 | Group 3 | robust | anchor 대비 |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            f"| {row['family']} | {row['g1_source']} | {row['g2_source']} | "
            f"{row['g3_source']} | {row['robust_score']:.6f} | {row['robust_delta']:+.6f} |"
        )
    lines.extend(
        [
            "",
            "## 판정 원칙",
            "- 후보 선택 전에 frozen rolling fold, OOF timestamp/key fingerprint, feature schema, artifact signature를 확인했습니다.",
            "- Group 1/3은 사전 선언 후보의 target robust score로 선택했고 Group 2 anchor는 고정했습니다.",
            "- stopped feature는 사전 선언 gate를 통과한 경우에만 승격 대상으로 기록합니다.",
            "- 이 점수는 hidden test 점수가 아니라 local rolling OOF 결과입니다.",
            "",
        ]
    )
    report = "\n".join(lines)
    report_path.write_text(report, encoding="utf-8")

    run = {
        "run_id": "gbdt_v3_group3_analysis",
        "run_name": "GBDT V3 Phase 2 Group 3 최적화",
        "run_type": "analysis",
        "analysis_type": "gbdt_candidates_v2_audit",
        "created_at_utc": utc_now_string(),
        "description": "Phase 1 anchor와 target-only 후보를 strict fingerprint로 조합하고 stopped probability gate를 평가했습니다.",
        "summary": {
            "family_count": int(len(summary)),
            "best_candidate": str(best["candidate"]),
            "best_robust_score": float(best["robust_score"]),
            "stopped_gate_decision": stopped_decision,
            "cutout_decision": CUTOUT_DECISION["status"],
        },
        "summary_cards": [
            {"label": "Families", "value": int(len(summary)), "note": "target composed", "format": "number"},
            {"label": "Best", "value": str(best["candidate"]), "note": "robust score", "format": "text"},
            {"label": "Best Robust", "value": float(best["robust_score"]), "note": "mean - 0.3*std", "format": "number"},
            {"label": "Stopped Gate", "value": stopped_decision, "note": "LightGBM first", "format": "text"},
            {"label": "Cutout", "value": CUTOUT_DECISION["status"], "note": "v2 gate: 0 valid folds", "format": "text"},
        ],
        "candidate_summary": _json_records(summary),
        "target_robust": _json_records(target_df),
        "stopped_power_gate": _json_records(stopped_df),
        "cutout_decision": dict(CUTOUT_DECISION),
        "fold_metrics": _json_records(fold_df),
        "report_path": str(report_path),
        "report_ko_path": str(report_path),
        "report_markdown": report,
        "report_markdown_ko": report,
        "artifacts": {
            "candidate_summary_csv_path": str(summary_path),
            "target_robust_csv_path": str(target_path),
            "stopped_power_gate_csv_path": str(stopped_path),
            "report_path": str(report_path),
            "report_ko_path": str(report_path),
        },
        "run_json_path": str(json_path),
    }
    safe_run = write_strict_json(json_path, run)
    if Path(report_dir).resolve() == Path("reports").resolve():
        build_dashboard()
    return safe_run


def phase1_anchor_artifact(family: str, output_root: Path = DATA_DIR) -> dict[str, Any]:
    if family not in PHASE1_ANCHOR_IDS:
        raise ValueError(f"Unknown Phase 1 anchor family: {family}")
    run_id = PHASE1_ANCHOR_IDS[family]
    model_dir = Path(output_root) / f"{run_id}_models"
    paths = {
        "model_dir": model_dir,
        "oof": model_dir / "oof_predictions.csv",
        "fold_metrics": model_dir / "fold_metrics.csv",
        "config": model_dir / "candidate_config.json",
        "submit": Path(output_root) / f"{run_id}_submit.csv",
    }
    missing = [str(path) for key, path in paths.items() if key != "model_dir" and not path.exists()]
    if missing:
        raise FileNotFoundError(f"{run_id}: missing Phase 1 anchor artifacts {missing}")
    return {
        "run_id": run_id,
        "family": family,
        "paths": {key: str(value) for key, value in paths.items()},
    }


def existing_target_artifact(
    spec: TargetCandidateSpec,
    output_root: Path = DATA_DIR,
) -> dict[str, Any]:
    paths = target_artifact_paths(spec, Path(output_root))
    required = [path for key, path in paths.items() if key != "model_dir"]
    required.append(target_model_path(spec, paths["model_dir"]))
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{spec.run_id}: missing target artifacts {missing}")
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    _assert_signature(config, TARGET_SIGNATURE_FIELDS, spec.run_id)
    return {
        "spec": spec,
        "config": config,
        "paths": {key: str(value) for key, value in paths.items()},
    }


def load_phase2_family_results(output_root: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Strictly compose all three families from historical self-signed artifacts."""
    results = []
    for family in ("lightgbm", "catboost", "xgboost"):
        targets = [
            existing_target_artifact(spec, output_root)
            for spec in phase2_target_specs()
            if spec.family == family
        ]
        results.append(
            compose_family_candidate(
                phase1_anchor_artifact(family, output_root),
                targets,
                output_root,
            )
        )
    return results


def phase1_target_spec(family: str, target: str) -> TargetCandidateSpec:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target for Phase 1 anchor: {target}")
    candidate = PHASE1_ANCHOR_CANDIDATES[family]
    policy = candidate["policy"]
    return TargetCandidateSpec(
        run_id=PHASE1_ANCHOR_IDS[family],
        family=family,
        target=target,
        objective=str(candidate["objective"]),
        feature_family=str(candidate["feature_family"]),
        alpha=float(policy["alpha"]),
        regularization_profile=str(candidate["regularization_profile"]),
        max_estimators=int(candidate["max_estimators"]),
        learning_rate=float(candidate["learning_rate"]),
    )


def selected_target_specs_for_composed(
    result: dict[str, Any],
) -> dict[str, TargetCandidateSpec]:
    family = _result_family(result)
    selected_sources = result.get("selected_source_runs") or {}
    if set(selected_sources) != set(TARGET_COLS):
        raise ValueError(f"{_result_run_id(result)}: incomplete selected target sources")
    catalog = {spec.run_id: spec for spec in phase2_target_specs()}
    selected: dict[str, TargetCandidateSpec] = {}
    for target in TARGET_COLS:
        source_run = str(selected_sources[target])
        if source_run == PHASE1_ANCHOR_IDS[family]:
            spec = phase1_target_spec(family, target)
        elif source_run in catalog:
            spec = catalog[source_run]
        else:
            raise ValueError(f"{source_run}: unknown selected target source")
        if spec.family != family or spec.target != target:
            raise ValueError(f"{source_run}: selected target source identity mismatch")
        selected[target] = spec
    return selected


def stopped_metric_summary(fold_metrics: pd.DataFrame) -> dict[str, Any]:
    required = {"target", "official_score"}
    if not required.issubset(fold_metrics.columns):
        raise ValueError("stopped gate fold metrics are missing target/official_score")
    scores = pd.to_numeric(fold_metrics["official_score"], errors="coerce")
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("stopped gate fold metrics contain non-finite scores")
    if set(fold_metrics["target"].astype(str)) != set(TARGET_COLS):
        raise ValueError("stopped gate fold metrics require every target")
    return {
        "robust_score": robust_score(scores),
        "target_robust": {
            target: robust_score(
                pd.to_numeric(
                    fold_metrics.loc[
                        fold_metrics["target"].astype(str).eq(target),
                        "official_score",
                    ],
                    errors="raise",
                )
            )
            for target in TARGET_COLS
        },
    }


def stopped_classifier_evidence(metrics: pd.DataFrame) -> dict[str, float]:
    columns = ("roc_auc", "average_precision", "brier")
    if any(column not in metrics.columns for column in columns) or metrics.empty:
        raise ValueError("stopped classifier evidence is incomplete")
    values = metrics.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("stopped classifier evidence must be finite")
    if ((values < 0.0) | (values > 1.0)).any().any():
        raise ValueError("stopped classifier evidence must be within [0, 1]")
    return {
        "classifier_roc_auc": float(values["roc_auc"].mean()),
        "classifier_average_precision": float(values["average_precision"].mean()),
        "classifier_brier": float(values["brier"].mean()),
    }


def stopped_gate_row(
    family: str,
    base_result: dict[str, Any],
    stopped_result: dict[str, Any],
    classifier_evidence: dict[str, float],
) -> dict[str, Any]:
    decision = stopped_power_gate(
        stopped_metric_summary(base_result["fold_metrics"]),
        stopped_metric_summary(stopped_result["fold_metrics"]),
    )
    return {
        "family": family,
        "candidate": STOPPED_CANDIDATE_IDS[family],
        "status": "PASS" if decision["pass"] else "FAIL",
        **decision,
        **classifier_evidence,
    }


def skipped_stopped_gate_row(
    family: str,
    classifier_evidence: dict[str, float],
) -> dict[str, Any]:
    return {
        "family": family,
        "candidate": STOPPED_CANDIDATE_IDS[family],
        "status": "SKIP",
        "pass": False,
        "reason": STOPPED_CONDITIONAL_SKIP_REASON,
        "overall_gain": 0.0,
        "group3_gain": 0.0,
        "other_target_guard_pass": True,
        **classifier_evidence,
    }


def _required_stopped_paths(
    family: str,
    selected_specs: dict[str, TargetCandidateSpec],
    output_root: Path,
) -> list[Path]:
    paths = stopped_artifact_paths(family, output_root)
    required = [path for key, path in paths.items() if key != "model_dir"]
    for target in TARGET_COLS:
        required.extend(
            [
                target_model_path(
                    _power_target_spec(selected_specs[target], STOPPED_CANDIDATE_IDS[family]),
                    paths["model_dir"],
                ),
                paths["model_dir"] / f"feature_schema_{target}.csv",
            ]
        )
    return required


def load_existing_stopped_candidate(
    family: str,
    selected_specs: dict[str, TargetCandidateSpec],
    base_result: dict[str, Any],
    output_root: Path = DATA_DIR,
    probability_cache_signature: str | None = None,
) -> dict[str, Any] | None:
    paths = stopped_artifact_paths(family, Path(output_root))
    if not paths["config"].exists():
        return None
    missing = [
        str(path)
        for path in _required_stopped_paths(family, selected_specs, Path(output_root))
        if not path.exists()
    ]
    if missing:
        raise ValueError(f"{STOPPED_CANDIDATE_IDS[family]}: incomplete artifact {missing}")
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    _assert_signature(config, STOPPED_SIGNATURE_FIELDS, STOPPED_CANDIDATE_IDS[family])
    if (
        probability_cache_signature is not None
        and config.get("probability_cache_signature") != probability_cache_signature
    ):
        raise ValueError(f"{STOPPED_CANDIDATE_IDS[family]}: probability cache mismatch")
    signature_payload = {field: config[field] for field in STOPPED_SIGNATURE_FIELDS}
    result = load_stopped_result(
        selected_specs,
        paths,
        expected_signature=str(config["artifact_signature"]),
        expected_signature_payload=signature_payload,
        expected_oof=base_result["oof"],
        reused=True,
    )
    _validate_oof_prediction_evidence(
        result["oof"], STOPPED_CANDIDATE_IDS[family], set(TARGET_COLS)
    )
    _validate_fold_metric_evidence(
        result["fold_metrics"], result["oof"], STOPPED_CANDIDATE_IDS[family]
    )
    base_keys = _normalize_prediction_keys(base_result["test_predictions"], _result_run_id(base_result))
    test_keys = _normalize_prediction_keys(result["test_predictions"], STOPPED_CANDIDATE_IDS[family])
    if not test_keys.equals(base_keys):
        raise ValueError(f"{STOPPED_CANDIDATE_IDS[family]}: test key mismatch")
    for target in TARGET_COLS:
        values = pd.to_numeric(result["test_predictions"][target], errors="raise")
        if not values.between(0.0, CAPACITY_KWH[target]).all():
            raise ValueError(f"{STOPPED_CANDIDATE_IDS[family]}: test capacity mismatch")
    return result


def load_or_train_stopped_candidate(
    family: str,
    selected_specs: dict[str, TargetCandidateSpec],
    base_result: dict[str, Any],
    bundle: Any,
    probability_bundle: Any,
    output_root: Path,
) -> dict[str, Any]:
    existing = load_existing_stopped_candidate(
        family,
        selected_specs,
        base_result,
        output_root,
        probability_bundle.cache_signature,
    )
    if existing is not None:
        print(
            f"{STOPPED_CANDIDATE_IDS[family]}: reusing historical self-signed artifact",
            flush=True,
        )
        return existing
    return train_stopped_candidate(
        selected_specs,
        bundle,
        probability_bundle,
        output_root,
    )


def select_stopped_families(families: str | None) -> tuple[str, ...] | None:
    """Return an explicit deterministic subset; None means auto-orchestrate all."""
    if families is None:
        return None
    requested = {item.strip() for item in families.split(",") if item.strip()}
    known = tuple(STOPPED_CANDIDATE_IDS)
    unknown = sorted(requested - set(known))
    if unknown:
        raise ValueError(f"Unknown target families: {unknown}")
    if not requested:
        raise ValueError("No stopped families selected")
    return tuple(family for family in known if family in requested)


def orchestrate_stopped_candidates(
    family_results: list[dict[str, Any]],
    bundle: Any,
    probability_bundle: Any,
    output_root: Path = DATA_DIR,
    requested_families: tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    by_family = {_result_family(result): result for result in family_results}
    if set(by_family) != set(PHASE1_ANCHOR_IDS):
        raise ValueError("stopped orchestration requires three composed families")
    requested = (
        tuple(STOPPED_CANDIDATE_IDS)
        if requested_families is None
        else tuple(requested_families)
    )
    unknown = sorted(set(requested) - set(STOPPED_CANDIDATE_IDS))
    if unknown or not requested:
        raise ValueError(f"invalid requested stopped families: {unknown}")
    requested_set = set(requested)
    evidence = stopped_classifier_evidence(probability_bundle.classifier_metrics)
    stopped_results: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    family = "lightgbm"
    selected = selected_target_specs_for_composed(by_family[family])
    if family in requested_set:
        lightgbm_stopped = load_or_train_stopped_candidate(
            family,
            selected,
            by_family[family],
            bundle,
            probability_bundle,
            Path(output_root),
        )
        stopped_results[family] = lightgbm_stopped
    else:
        lightgbm_stopped = load_existing_stopped_candidate(
            family,
            selected,
            by_family[family],
            Path(output_root),
            probability_bundle.cache_signature,
        )
        if lightgbm_stopped is None:
            raise FileNotFoundError(
                "CatBoost/XGBoost stopped requests require an existing LightGBM gate artifact"
            )
    lightgbm_row = stopped_gate_row(
        family, by_family[family], lightgbm_stopped, evidence
    )
    if family in requested_set:
        rows.append(lightgbm_row)

    for family in ("catboost", "xgboost"):
        if family not in requested_set:
            continue
        if lightgbm_row["pass"]:
            selected = selected_target_specs_for_composed(by_family[family])
            stopped_results[family] = load_or_train_stopped_candidate(
                family,
                selected,
                by_family[family],
                bundle,
                probability_bundle,
                Path(output_root),
            )
            rows.append(
                stopped_gate_row(
                    family, by_family[family], stopped_results[family], evidence
                )
            )
        else:
            rows.append(skipped_stopped_gate_row(family, evidence))

    if set(requested) == set(STOPPED_CANDIDATE_IDS):
        rows = _normalize_stopped_rows(rows)
    return rows, stopped_results


def validate_stopped_cache_files(cache_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    config_path = cache_dir / "cache_config.json"
    probabilities_path = cache_dir / "probabilities.csv"
    metrics_path = cache_dir / "stopped_classifier_metrics.csv"
    missing = [
        str(path)
        for path in (config_path, probabilities_path, metrics_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(f"missing stopped probability cache artifacts {missing}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    payload = {
        key: value
        for key, value in config.items()
        if key not in STOPPED_CACHE_RUNTIME_FIELDS
    }
    if canonical_sha256(payload) != config.get("cache_signature"):
        raise ValueError("stopped probability cache self-signature mismatch")
    if config.get("probabilities_file_hash") != file_sha256(probabilities_path):
        raise ValueError("stopped probability cache rows hash mismatch")
    if config.get("metrics_file_hash") != file_sha256(metrics_path):
        raise ValueError("stopped probability cache metrics hash mismatch")

    probabilities = pd.read_csv(probabilities_path, encoding="utf-8-sig")
    required_probability_columns = {
        "scope",
        "target",
        "fold_id",
        "partition",
        "row_index",
        "forecast_kst_dtm",
        "p_stopped",
        "prior_fallback",
    }
    if not required_probability_columns.issubset(probabilities.columns):
        raise ValueError("stopped probability cache schema mismatch")
    values = pd.to_numeric(probabilities["p_stopped"], errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all() or not values.between(0.0, 1.0).all():
        raise ValueError("stopped probability cache values are invalid")
    probability_keys = [
        "scope", "target", "fold_id", "partition", "row_index"
    ]
    if probabilities.duplicated(probability_keys).any():
        raise ValueError("stopped probability cache contains duplicate rows")

    metrics = pd.read_csv(metrics_path, encoding="utf-8-sig")
    if tuple(metrics.columns) != STOPPED_METRIC_COLUMNS:
        raise ValueError("stopped classifier metric schema mismatch")
    if len(metrics) != len(rolling_fold_definitions()):
        raise ValueError("stopped classifier metric row count mismatch")
    stopped_classifier_evidence(metrics)
    for interval in config.get("fit_intervals", []):
        if not pd.Timestamp(interval["train_end"]) < pd.Timestamp(interval["predict_start"]):
            raise ValueError("stopped probability cache chronology violation")
    return config, metrics


def load_or_build_probability_bundle(
    bundle: Any,
    output_root: Path = DATA_DIR,
) -> Any:
    cache_dir = Path(output_root) / "gbdt_stopped_probability_v3_models"
    if (cache_dir / "cache_config.json").exists():
        config, _ = validate_stopped_cache_files(cache_dir)
        historical = load_cached_stopped_probability_bundle(
            cache_dir,
            str(config["cache_signature"]),
            bundle,
            list(rolling_fold_definitions()),
        )
        if historical is not None:
            print("Reusing historical self-signed stopped probability cache", flush=True)
            return historical
    return build_stopped_probability_bundle(bundle, DATA_DIR / "train", cache_dir)


def load_stopped_rows_from_artifacts(
    family_results: list[dict[str, Any]],
    output_root: Path = DATA_DIR,
) -> list[dict[str, Any]]:
    by_family = {_result_family(result): result for result in family_results}
    if set(by_family) != set(PHASE1_ANCHOR_IDS):
        raise ValueError("stopped summary requires three composed families")
    cache_config, metrics = validate_stopped_cache_files(
        Path(output_root) / "gbdt_stopped_probability_v3_models"
    )
    evidence = stopped_classifier_evidence(metrics)
    lgb_selected = selected_target_specs_for_composed(by_family["lightgbm"])
    lgb_stopped = load_existing_stopped_candidate(
        "lightgbm",
        lgb_selected,
        by_family["lightgbm"],
        output_root,
        str(cache_config["cache_signature"]),
    )
    if lgb_stopped is None:
        raise FileNotFoundError("missing LightGBM stopped power artifact")
    lgb_row = stopped_gate_row(
        "lightgbm", by_family["lightgbm"], lgb_stopped, evidence
    )
    rows = [lgb_row]
    if lgb_row["pass"]:
        for family in ("catboost", "xgboost"):
            selected = selected_target_specs_for_composed(by_family[family])
            stopped = load_existing_stopped_candidate(
                family,
                selected,
                by_family[family],
                output_root,
                str(cache_config["cache_signature"]),
            )
            if stopped is None:
                raise FileNotFoundError(
                    f"missing conditionally required {family} stopped power artifact"
                )
            rows.append(stopped_gate_row(family, by_family[family], stopped, evidence))
    else:
        rows.extend(
            skipped_stopped_gate_row(family, evidence)
            for family in ("catboost", "xgboost")
        )
    return _normalize_stopped_rows(rows)


def build_target_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GBDT v3 target-only Phase 2 candidates.")
    parser.add_argument("--mode", choices=["train", "stopped", "summary"], default="train")
    parser.add_argument("--candidates", help="Comma-separated Phase 2 target candidate ids")
    parser.add_argument(
        "--families",
        help=(
            "Comma-separated families. Train mode filters target candidates; stopped mode "
            "runs only the requested subset in LightGBM-first dependency order. Omit in "
            "stopped mode to auto-orchestrate all families."
        ),
    )
    parser.add_argument("--output-root", default=str(DATA_DIR))
    return parser


def select_target_specs(
    candidate_ids: str | None = None,
    families: str | None = None,
) -> list[TargetCandidateSpec]:
    specs = phase2_target_specs()
    catalog = {spec.run_id: spec for spec in specs}
    if candidate_ids:
        selected_ids = [item.strip() for item in candidate_ids.split(",") if item.strip()]
        unknown_candidates = [run_id for run_id in selected_ids if run_id not in catalog]
        if unknown_candidates:
            raise ValueError(f"Unknown target candidates: {unknown_candidates}")
        selected = [catalog[run_id] for run_id in selected_ids]
    else:
        selected = specs

    if families:
        selected_families = [item.strip() for item in families.split(",") if item.strip()]
        known_families = {spec.family for spec in specs}
        unknown_families = [family for family in selected_families if family not in known_families]
        if unknown_families:
            raise ValueError(f"Unknown target families: {unknown_families}")
        family_filter = set(selected_families)
        selected = [spec for spec in selected if spec.family in family_filter]

    if not selected:
        raise ValueError("No target candidates selected by candidates/families intersection")
    return selected


def run_train_mode(args: argparse.Namespace) -> None:
    selected = select_target_specs(args.candidates, args.families)
    output_root = Path(args.output_root)
    print("Building shared Spatial full feature bundle for Phase 2...", flush=True)
    bundle = build_feature_bundle(DATA_DIR, interpolate=False)
    results = []
    for spec in selected:
        print(f"Training target candidate: {spec.run_id}", flush=True)
        results.append(train_target_candidate(spec, bundle, output_root))
    print(
        json.dumps(
            {"mode": args.mode, "candidate_count": len(results)},
            ensure_ascii=False,
        ),
        flush=True,
    )


def run_stopped_mode(args: argparse.Namespace) -> None:
    if args.candidates:
        raise ValueError("--candidates is only valid in train mode")
    output_root = Path(args.output_root)
    requested_families = select_stopped_families(args.families)
    family_results = load_phase2_family_results(output_root)
    print("Building shared Spatial full feature bundle for stopped gate...", flush=True)
    bundle = build_feature_bundle(DATA_DIR, interpolate=False)
    probability_bundle = load_or_build_probability_bundle(bundle, output_root)
    rows, stopped_results = orchestrate_stopped_candidates(
        family_results,
        bundle,
        probability_bundle,
        output_root,
        requested_families=requested_families,
    )
    cache_dir = output_root / "gbdt_stopped_probability_v3_models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_strict_json(
        cache_dir / "stopped_gate_results.json",
        {
            "created_at_utc": utc_now_string(),
            "probability_cache_signature": probability_bundle.cache_signature,
            "rows": rows,
        },
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "trained_or_reused": sorted(stopped_results),
                "stopped_gate": rows,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def run_summary_mode(args: argparse.Namespace) -> None:
    if args.candidates:
        raise ValueError("--candidates is only valid in train mode")
    output_root = Path(args.output_root)
    family_results = load_phase2_family_results(output_root)
    stopped_rows = load_stopped_rows_from_artifacts(family_results, output_root)
    run = create_group3_summary(family_results, stopped_rows, Path("reports"))
    print(
        json.dumps(
            {
                "mode": args.mode,
                "run_id": run["run_id"],
                "best_candidate": run["summary"]["best_candidate"],
                "stopped_gate_decision": run["summary"]["stopped_gate_decision"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_target_arg_parser().parse_args(argv)
    runners = {
        "train": run_train_mode,
        "stopped": run_stopped_mode,
        "summary": run_summary_mode,
    }
    runners[args.mode](args)


if __name__ == "__main__":
    main()

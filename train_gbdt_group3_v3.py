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
from train_gbdt_weight_sweep_v3 import fit_fold_weights, fit_weighted_model, strict_config_matches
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
STOPPED_OVERALL_GAIN_THRESHOLD = 0.0005
STOPPED_GROUP3_GAIN_THRESHOLD = 0.001
STOPPED_OTHER_TARGET_DROP_LIMIT = 0.001
STOPPED_GATE_EPS = 1e-12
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


def build_target_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GBDT v3 target-only Phase 2 candidates.")
    parser.add_argument("--mode", choices=["train"], default="train")
    parser.add_argument("--candidates", help="Comma-separated Phase 2 target candidate ids")
    parser.add_argument(
        "--families",
        help="Comma-separated target families: lightgbm, catboost, xgboost",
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


def main() -> None:
    args = build_target_arg_parser().parse_args()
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


if __name__ == "__main__":
    main()

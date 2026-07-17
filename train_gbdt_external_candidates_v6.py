from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from external_features_gbdt_v6 import (
    ExternalBlockFrames,
    augment_bundle_with_block,
    build_phase2_feature_block,
    join_external_blocks,
    load_contract,
    stable_schema_hash,
    validate_block_catalog,
)
from features_gbdt_v2 import (
    CAPACITY_KWH,
    TARGET_COLS,
    FeatureBundle,
    build_feature_bundle,
    read_csv,
)
from train_gbdt_backbone_v3 import (
    actual_model_objective,
    file_sha256,
    git_commit,
    objective_matches,
    software_versions,
)
from train_gbdt_candidates_v2 import (
    best_iteration,
    clip_kwh,
    coerce_numeric_frame,
    metrics_from_predictions,
    prediction_frame,
    save_model,
    select_feature_frame,
)
from train_gbdt_weight_sweep_v3 import (
    WeightSweepSpec,
    candidate_paths,
    fit_fold_weights,
    fit_weighted_model,
    train_candidate,
)
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    assert_oof_keys,
    canonical_sha256,
    expected_oof_keys,
    fold_schema_fingerprint,
    oof_key_fingerprint,
    rolling_fold_definitions,
)
from weights_gbdt_v3 import WeightPolicy, fit_weight_policy


CONTROL_RUN_ID = "gbdt_v6_lgb_external_control"
ANCHOR_RUN_ID = "lgb_spatial_l1_mixed_a225_b025_v3"
METRIC_PARITY_TOLERANCE = 1e-12
PREDICTION_PARITY_TOLERANCE_KWH = 1e-9
OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]
FOLD_KEYS = ["target", "fold_id"]
SUBMISSION_KEYS = ["forecast_id", "forecast_kst_dtm"]
EPS = 1e-9


@dataclass(frozen=True)
class Phase2Candidate:
    run_id: str
    block_id: str
    target_scope: tuple[str, ...]
    source_id: str
    source_family: str
    batch: str
    training_mode: str
    include_availability_flag: bool


def _catalog_sha256(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("catalog_sha256", None)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_phase2_catalog(
    path: Path,
    phase0_source_audit: Path,
) -> tuple[Phase2Candidate, ...]:
    payload = _read_json(path)
    expected_hash = str(payload.get("catalog_sha256", ""))
    if not expected_hash or _catalog_sha256(payload) != expected_hash:
        raise ValueError("Phase 2 catalog SHA256 mismatch")
    rows = payload.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Phase 2 catalog must contain candidates")
    audit = _read_csv(phase0_source_audit)
    local_state = audit.set_index("source_id")["local_state"].astype(str).to_dict()
    candidates: list[Phase2Candidate] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Phase 2 candidate must be an object")
        candidate = Phase2Candidate(
            run_id=str(row["run_id"]),
            block_id=str(row["block_id"]),
            target_scope=tuple(str(target) for target in row["target_scope"]),
            source_id=str(row["source_id"]),
            source_family=str(row["source_family"]),
            batch=str(row["batch"]),
            training_mode=str(row["training_mode"]),
            include_availability_flag=bool(row["include_availability_flag"]),
        )
        if candidate.block_id == "station_mos_compact":
            raise ValueError("station_mos_compact is BLOCKED_MOS_CAUSALITY")
        if local_state.get(candidate.source_id) != "ELIGIBLE_FOR_LOCAL_EXPERIMENT":
            raise ValueError(
                f"{candidate.run_id}: source {candidate.source_id} is not locally eligible"
            )
        if not candidate.target_scope or not set(candidate.target_scope).issubset(TARGET_COLS):
            raise ValueError(f"{candidate.run_id}: invalid target scope")
        if candidate.training_mode not in {"full", "matched_control"}:
            raise ValueError(f"{candidate.run_id}: invalid training mode")
        candidates.append(candidate)
    run_ids = [candidate.run_id for candidate in candidates]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Phase 2 catalog contains duplicate run_id")
    return tuple(candidates)


def compose_target_scoped_submission(
    sample: pd.DataFrame,
    anchor: pd.DataFrame,
    target: str,
    prediction: Sequence[float],
) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"Unknown target: {target}")
    if not _compare_keys(sample, anchor, SUBMISSION_KEYS):
        raise ValueError("Atomic anchor submission keys do not match sample")
    if len(prediction) != len(sample):
        raise ValueError("Target prediction length does not match submission")
    result = anchor.loc[:, sample.columns].copy()
    result[target] = np.asarray(prediction, dtype=float)
    return result


def write_submission_preserving_anchor_text(
    frame: pd.DataFrame,
    output_path: Path,
    anchor_path: Path,
    target_scope: Sequence[str],
) -> None:
    """Persist a submission while retaining untouched anchor cells verbatim."""
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    untouched = [
        target for target in TARGET_COLS if target not in set(target_scope)
    ]
    if not untouched:
        return
    anchor_text = pd.read_csv(
        anchor_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    output_text = pd.read_csv(
        output_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    if not _compare_keys(anchor_text, output_text, SUBMISSION_KEYS):
        raise ValueError("Persisted atomic submission key mismatch")
    for target in untouched:
        output_text[target] = anchor_text[target]
    output_text.to_csv(output_path, index=False, encoding="utf-8-sig")
    persisted = pd.read_csv(
        output_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    for target in untouched:
        if not persisted[target].equals(anchor_text[target]):
            raise ValueError(
                f"Persisted untouched target {target} differs from anchor text"
            )


def phase2_fit_mask(
    labels: pd.DataFrame,
    fold: Any,
    target: str,
    availability: pd.Series,
    training_mode: str,
) -> tuple[pd.Series, pd.Series]:
    train_mask = (
        labels[target].notna()
        & labels["forecast_kst_dtm"].ge(fold.train_start)
        & labels["forecast_kst_dtm"].lt(fold.train_end)
    )
    valid_mask = (
        labels[target].notna()
        & labels["forecast_kst_dtm"].ge(fold.valid_start)
        & labels["forecast_kst_dtm"].lt(fold.valid_end)
    )
    if training_mode == "full":
        return train_mask, valid_mask
    if training_mode != "matched":
        raise ValueError(f"Unknown Phase 2 training mode: {training_mode}")
    if len(availability) != len(labels):
        raise ValueError("Availability mask length does not match labels")
    aligned = pd.Series(
        np.asarray(availability, dtype=bool), index=labels.index
    )
    return train_mask & aligned, valid_mask


def phase2_candidate_spec(candidate: Phase2Candidate) -> WeightSweepSpec:
    return WeightSweepSpec(
        run_id=candidate.run_id,
        run_name=f"GBDT V6 Phase 2 {candidate.block_id}",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    )


def phase2_internal_variants(
    candidate: Phase2Candidate,
) -> tuple[Phase2Candidate, ...]:
    if not candidate.block_id.startswith("ecmwf_") or candidate.training_mode != "full":
        return ()
    return (
        replace(
            candidate,
            run_id=f"{candidate.run_id}__matched",
            training_mode="matched",
            include_availability_flag=True,
        ),
        replace(
            candidate,
            run_id=f"{candidate.run_id}__matched_no_availability_flag",
            training_mode="matched",
            include_availability_flag=False,
        ),
    )


def _phase2_feature_context(
    candidate: Phase2Candidate,
    base_bundle: FeatureBundle,
    contract: Mapping[str, Any],
) -> tuple[FeatureBundle, dict[str, pd.Series]]:
    availability: dict[str, pd.Series] = {}
    if candidate.training_mode == "matched_control":
        block = build_phase2_feature_block(
            base_bundle, "ecmwf_det_g3", "kpx_group_3", contract
        )
        availability["kpx_group_3"] = block.availability_train
        return base_bundle, availability

    augmented = augment_bundle_with_block(
        base_bundle, candidate.block_id, candidate.target_scope, contract
    )
    for target in candidate.target_scope:
        block = build_phase2_feature_block(
            base_bundle, candidate.block_id, target, contract
        )
        availability[target] = block.availability_train
    if not candidate.include_availability_flag:
        for target in candidate.target_scope:
            column = "v6_ecmwf_available"
            if column in augmented.x_train[target]:
                augmented.x_train[target].drop(columns=column, inplace=True)
                augmented.x_test[target].drop(columns=column, inplace=True)
                augmented.feature_columns[target] = list(
                    augmented.x_train[target].columns
                )
    return augmented, availability


def _phase2_signature(
    candidate: Phase2Candidate,
    bundle: FeatureBundle,
    root: Path,
    catalog_sha256: str,
) -> tuple[str, dict[str, Any]]:
    spec = phase2_candidate_spec(candidate)
    feature_schema_hashes: dict[str, str] = {}
    feature_counts: dict[str, int] = {}
    for target in candidate.target_scope:
        columns = list(
            select_feature_frame(
                bundle.x_train[target], spec.feature_family
            ).columns
        )
        feature_schema_hashes[target] = canonical_sha256(columns)
        feature_counts[target] = len(columns)
    payload = {
        "candidate": asdict(candidate),
        "model_spec": asdict(spec),
        "catalog_sha256": catalog_sha256,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hashes": feature_schema_hashes,
        "feature_counts": feature_counts,
        "software_versions": software_versions(),
        "code_sha256": {
            str(path): file_sha256(path)
            for path in (
                root / "train_gbdt_external_candidates_v6.py",
                root / "external_features_gbdt_v6.py",
                root / "weights_gbdt_v3.py",
                root / "validation_gbdt_v3.py",
            )
        },
    }
    return canonical_sha256(payload), payload


def _scoped_validation_metrics(
    fold_metrics: pd.DataFrame,
    oof: pd.DataFrame,
    final_n_estimators: Mapping[str, int],
    target_scope: Sequence[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for target in target_scope:
        part = oof.loc[oof["target"].eq(target)].copy()
        target_folds = fold_metrics.loc[fold_metrics["target"].eq(target)]
        if part.empty or target_folds.empty:
            raise ValueError(f"{target}: missing scoped OOF or fold metrics")
        metrics = metrics_from_predictions(target, part)
        scores = target_folds["official_score"].to_numpy(dtype=float)
        rows.append(
            {
                "target": target,
                "train_rows": int(target_folds["train_rows"].max()),
                "valid_rows": int(len(part)),
                "official_eval_rows": int(metrics["official_eval_rows"]),
                "best_iteration": int(final_n_estimators[target]),
                "fold_score_mean": float(scores.mean()),
                "fold_score_std": float(scores.std(ddof=0)),
                "fold_score_robust": float(
                    scores.mean() - 0.3 * scores.std(ddof=0)
                ),
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def _phase2_artifacts_reusable(
    paths: Mapping[str, Path], signature: str
) -> bool:
    required = (
        paths["submit"],
        paths["oof"],
        paths["validation_predictions"],
        paths["fold_metrics"],
        paths["validation_metrics"],
        paths["config"],
    )
    if not all(path.exists() for path in required):
        return False
    try:
        config = _read_json(paths["config"])
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return config.get("artifact_signature") == signature


def train_phase2_candidate(
    candidate: Phase2Candidate,
    base_bundle: FeatureBundle,
    root: Path,
    output_root: Path,
    contract: Mapping[str, Any],
    catalog_sha256: str,
) -> dict[str, Any]:
    root = root.resolve()
    output_root = output_root.resolve()
    bundle, availability = _phase2_feature_context(
        candidate, base_bundle, contract
    )
    spec = phase2_candidate_spec(candidate)
    paths = candidate_paths(spec, output_root)
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    signature, signature_payload = _phase2_signature(
        candidate, bundle, root, catalog_sha256
    )
    if _phase2_artifacts_reusable(paths, signature):
        print(f"{candidate.run_id}: reusing strict-signature artifact", flush=True)
        return {
            "candidate": candidate.run_id,
            "reused": True,
            "paths": {key: str(path) for key, path in paths.items()},
        }

    labels = base_bundle.base.train_df.loc[
        :, ["forecast_kst_dtm", *TARGET_COLS]
    ].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(
        labels["forecast_kst_dtm"]
    )
    sample = read_csv(root / "open" / "sample_submission.csv")
    anchor_submit = read_csv(
        root / "open" / f"{ANCHOR_RUN_ID}_submit.csv"
    )
    if not _compare_keys(sample, anchor_submit, SUBMISSION_KEYS):
        raise ValueError("Atomic anchor submission key mismatch")
    final_predictions = anchor_submit.loc[:, sample.columns].copy()
    raw_final_predictions = final_predictions.copy()
    oof_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    final_n_estimators: dict[str, int] = {}
    final_weight_normalization: dict[str, float] = {}
    selected_columns: dict[str, list[str]] = {}
    actual_objectives: dict[str, str] = {}

    fit_mode = (
        "matched"
        if candidate.training_mode in {"matched", "matched_control"}
        else "full"
    )
    for target in candidate.target_scope:
        x_train = select_feature_frame(
            bundle.x_train[target], spec.feature_family
        )
        x_test = coerce_numeric_frame(
            bundle.x_test[target].loc[:, x_train.columns]
        )
        selected_columns[target] = list(x_train.columns)
        target_iterations: list[int] = []
        target_availability = availability.get(
            target, pd.Series(True, index=labels.index)
        )
        for fold in (
            item
            for item in rolling_fold_definitions()
            if item.target == target
        ):
            train_mask, valid_mask = phase2_fit_mask(
                labels, fold, target, target_availability, fit_mode
            )
            y_fit_kwh = labels.loc[train_mask, target]
            y_valid_kwh = labels.loc[valid_mask, target]
            fit_weights, valid_weights, normalization_mean = fit_fold_weights(
                y_fit_kwh, y_valid_kwh, target, spec.policy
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
            if not objective_matches(
                spec.objective, actual_objective, spec.family
            ):
                raise ValueError(
                    f"{candidate.run_id}/{target}/{fold.fold_id}: "
                    f"objective mismatch {actual_objective}"
                )
            actual_objectives[target] = actual_objective
            iteration = best_iteration(model, spec.max_estimators)
            target_iterations.append(iteration)
            pred_cf_raw = np.asarray(
                model.predict(x_train.loc[valid_mask]), dtype=float
            )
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
            fold_rows.append(
                {
                    "candidate": candidate.run_id,
                    "block_id": candidate.block_id,
                    "source_family": candidate.source_family,
                    "training_mode": candidate.training_mode,
                    "include_availability_flag": candidate.include_availability_flag,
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
                            np.abs(
                                pred_cf_raw
                                - y_valid_kwh.to_numpy(dtype=float)
                                / CAPACITY_KWH[target]
                            ),
                            weights=valid_weights,
                        )
                    ),
                    "one_minus_nmae": metrics["official_one_minus_nmae"],
                    "ficr": metrics["official_ficr"],
                    **metrics,
                }
            )
            print(
                f"{candidate.run_id} {target} {fold.fold_id}: "
                f"score={metrics['official_score']:.6f} "
                f"mae={metrics['mae']:.1f} iter={iteration}",
                flush=True,
            )

        final_iteration = max(80, int(np.median(target_iterations)))
        final_n_estimators[target] = final_iteration
        full_mask = labels[target].notna()
        if fit_mode == "matched":
            full_mask &= pd.Series(
                np.asarray(target_availability, dtype=bool),
                index=labels.index,
            )
        final_y_kwh = labels.loc[full_mask, target]
        fitted_policy = fit_weight_policy(
            final_y_kwh, target, spec.policy
        )
        final_weight_normalization[target] = (
            fitted_policy.normalization_mean
        )
        final_model = fit_weighted_model(
            spec=spec,
            target=target,
            x_fit=x_train.loc[full_mask],
            y_fit=final_y_kwh / CAPACITY_KWH[target],
            x_valid=None,
            y_valid=None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=fitted_policy.transform(
                final_y_kwh, target
            ),
        )
        final_objective = actual_model_objective(final_model, spec.family)
        if not objective_matches(
            spec.objective, final_objective, spec.family
        ):
            raise ValueError(
                f"{candidate.run_id}/{target}: final objective mismatch"
            )
        pred_test_cf = np.asarray(final_model.predict(x_test), dtype=float)
        pred_test_raw = pred_test_cf * CAPACITY_KWH[target]
        final_predictions[target] = clip_kwh(
            pred_test_raw, target, spec.clip_policy
        )
        raw_final_predictions[target] = pred_test_raw
        save_model(final_model, spec.model_spec(), paths["model_dir"] / target)
        pd.Series(selected_columns[target], name="feature").to_csv(
            paths["model_dir"] / f"feature_schema_{target}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(
        ["target", "fold_id", "forecast_kst_dtm"]
    )
    expected = expected_oof_keys(labels)
    expected = expected.loc[
        expected["target"].isin(candidate.target_scope)
    ].reset_index(drop=True)
    assert_oof_keys(oof, expected)
    fold_metrics = pd.DataFrame(fold_rows)
    validation_metrics = _scoped_validation_metrics(
        fold_metrics, oof, final_n_estimators, candidate.target_scope
    )

    oof.to_csv(paths["oof"], index=False, encoding="utf-8-sig")
    oof.to_csv(
        paths["validation_predictions"], index=False, encoding="utf-8-sig"
    )
    fold_metrics.to_csv(
        paths["fold_metrics"], index=False, encoding="utf-8-sig"
    )
    validation_metrics.to_csv(
        paths["validation_metrics"], index=False, encoding="utf-8-sig"
    )
    write_submission_preserving_anchor_text(
        final_predictions,
        paths["submit"],
        root / "open" / f"{ANCHOR_RUN_ID}_submit.csv",
        candidate.target_scope,
    )
    raw_final_predictions.to_csv(
        paths["model_dir"] / "test_raw_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if final_predictions[TARGET_COLS].isna().any().any():
        raise ValueError(f"{candidate.run_id}: submission contains NaN")
    for target in TARGET_COLS:
        if (
            (final_predictions[target] < -EPS).any()
            or (final_predictions[target] > CAPACITY_KWH[target] + EPS).any()
        ):
            raise ValueError(
                f"{candidate.run_id}: prediction outside capacity for {target}"
            )
    if set(candidate.target_scope) != set(TARGET_COLS):
        untouched = set(TARGET_COLS).difference(candidate.target_scope)
        for target in untouched:
            if not final_predictions[target].equals(anchor_submit[target]):
                raise ValueError(
                    f"{candidate.run_id}: untouched target {target} changed"
                )

    config = {
        **signature_payload,
        "artifact_signature": signature,
        "run_id": candidate.run_id,
        "git_commit": git_commit(),
        "oof_key_fingerprint": oof_key_fingerprint(oof),
        "actual_model_objectives": actual_objectives,
        "final_n_estimators": final_n_estimators,
        "final_weight_normalization_mean": final_weight_normalization,
        "target_scope": list(candidate.target_scope),
        "local_experiment_only": True,
        "submission_authorized": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    paths["config"].write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "candidate": candidate.run_id,
        "reused": False,
        "paths": {key: str(path) for key, path in paths.items()},
    }


def run_phase2_batch(
    root: Path,
    output_root: Path,
    batch: str,
) -> dict[str, Any]:
    root = root.resolve()
    phase0 = _read_json(
        root / "reports/analysis_runs/gbdt_v6_phase0_decision.json"
    )
    phase1 = _read_json(
        root / "reports/analysis_runs/gbdt_v6_phase1_control_decision.json"
    )
    if phase0.get("phase0_local_gate") != "PASS":
        raise RuntimeError("Phase 0 local gate did not pass")
    if phase0.get("phase0_submission_gate") != "BLOCKED":
        raise RuntimeError("Phase 2 expected a local-only submission block")
    if phase1.get("status") != "PASS":
        raise RuntimeError("Phase 1 control gate did not pass")
    catalog_path = root / "configs/gbdt_v6_phase2_execution_catalog.json"
    catalog_payload = _read_json(catalog_path)
    candidates = load_phase2_catalog(
        catalog_path,
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )
    selected = tuple(
        candidate for candidate in candidates if candidate.batch == batch
    )
    if not selected:
        raise ValueError(f"Unknown or empty Phase 2 batch: {batch}")
    contract = load_contract(
        root / "configs/gbdt_v6_external_data_contract.json"
    )
    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    results: list[dict[str, Any]] = []
    for candidate in selected:
        results.append(
            train_phase2_candidate(
                candidate,
                base_bundle,
                root,
                output_root,
                contract,
                str(catalog_payload["catalog_sha256"]),
            )
        )
        for variant in phase2_internal_variants(candidate):
            results.append(
                train_phase2_candidate(
                    variant,
                    base_bundle,
                    root,
                    output_root,
                    contract,
                    str(catalog_payload["catalog_sha256"]),
                )
            )
    return {
        "phase": "atomic",
        "batch": batch,
        "local_experiment_only": True,
        "submission_authorized": False,
        "runs": results,
    }


def external_control_spec() -> WeightSweepSpec:
    return WeightSweepSpec(
        run_id=CONTROL_RUN_ID,
        run_name="GBDT V6 LightGBM External Loader Control",
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    )


def _run_id_from_model_dir(path: Path) -> str:
    name = path.name
    if not name.endswith("_models"):
        raise ValueError(f"model directory must end with _models: {path}")
    return name[: -len("_models")]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON artifact must be an object: {path}")
    return payload


def _normalized_time(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_datetime(frame[column], errors="raise").astype("datetime64[us]")


def _max_abs_delta(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return float("inf")
    return float(np.max(np.abs(a - b)))


def _semantic_candidate(payload: Mapping[str, Any]) -> dict[str, Any]:
    candidate = dict(payload.get("candidate", {}))
    candidate.pop("run_id", None)
    candidate.pop("run_name", None)
    return candidate


def _check_row(
    check: str,
    *,
    passed: bool,
    max_abs_delta: float = 0.0,
    tolerance: float = METRIC_PARITY_TOLERANCE,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "check": check,
        "max_abs_delta": float(max_abs_delta),
        "tolerance": float(tolerance),
        "passed": bool(passed),
        "detail": detail,
    }


def _compare_keys(
    control: pd.DataFrame,
    anchor: pd.DataFrame,
    keys: Sequence[str],
) -> bool:
    if len(control) != len(anchor):
        return False
    for key in keys:
        if key not in control or key not in anchor:
            return False
        if key.endswith("dtm"):
            if not _normalized_time(control, key).equals(
                _normalized_time(anchor, key)
            ):
                return False
        elif not control[key].astype(str).reset_index(drop=True).equals(
            anchor[key].astype(str).reset_index(drop=True)
        ):
            return False
    return True


def compare_control_to_anchor(
    control_dir: Path,
    anchor_dir: Path,
    metric_tolerance: float = METRIC_PARITY_TOLERANCE,
    prediction_tolerance_kwh: float = PREDICTION_PARITY_TOLERANCE_KWH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    control_run = _run_id_from_model_dir(control_dir)
    anchor_run = _run_id_from_model_dir(anchor_dir)
    control_oof = _read_csv(control_dir / "oof_predictions.csv")
    anchor_oof = _read_csv(anchor_dir / "oof_predictions.csv")
    control_fold = _read_csv(control_dir / "fold_metrics.csv")
    anchor_fold = _read_csv(anchor_dir / "fold_metrics.csv")
    control_config = _read_json(control_dir / "candidate_config.json")
    anchor_config = _read_json(anchor_dir / "candidate_config.json")
    rows: list[dict[str, Any]] = []

    oof_keys_pass = _compare_keys(control_oof, anchor_oof, OOF_KEYS)
    rows.append(
        _check_row(
            "oof_keys",
            passed=oof_keys_pass,
            detail=f"control_rows={len(control_oof)} anchor_rows={len(anchor_oof)}",
        )
    )
    for column in ("actual", "prediction"):
        column_tolerance = (
            prediction_tolerance_kwh
            if column == "prediction"
            else metric_tolerance
        )
        delta = (
            _max_abs_delta(control_oof[column], anchor_oof[column])
            if oof_keys_pass and column in control_oof and column in anchor_oof
            else float("inf")
        )
        rows.append(
            _check_row(
                f"oof_{column}",
                passed=delta <= column_tolerance,
                max_abs_delta=delta,
                tolerance=column_tolerance,
            )
        )

    fold_keys_pass = _compare_keys(control_fold, anchor_fold, FOLD_KEYS)
    rows.append(_check_row("fold_keys", passed=fold_keys_pass))
    for column in (
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
    ):
        delta = (
            _max_abs_delta(control_fold[column], anchor_fold[column])
            if fold_keys_pass
            and column in control_fold
            and column in anchor_fold
            else float("inf")
        )
        rows.append(
            _check_row(
                f"fold_{column}",
                passed=delta <= metric_tolerance,
                max_abs_delta=delta,
                tolerance=metric_tolerance,
            )
        )

    for target in TARGET_COLS:
        control_schema = _read_csv(
            control_dir / f"feature_schema_{target}.csv"
        )["feature"].astype(str).tolist()
        anchor_schema = _read_csv(
            anchor_dir / f"feature_schema_{target}.csv"
        )["feature"].astype(str).tolist()
        passed = control_schema == anchor_schema
        rows.append(
            _check_row(
                f"feature_schema_{target}",
                passed=passed,
                detail=(
                    f"control={stable_schema_hash(control_schema)} "
                    f"anchor={stable_schema_hash(anchor_schema)}"
                ),
            )
        )

    semantic_pass = _semantic_candidate(control_config) == _semantic_candidate(
        anchor_config
    )
    rows.append(_check_row("candidate_semantics", passed=semantic_pass))
    objective_pass = control_config.get(
        "actual_model_objectives"
    ) == anchor_config.get("actual_model_objectives")
    rows.append(_check_row("actual_model_objectives", passed=objective_pass))
    fingerprint_pass = control_config.get(
        "oof_key_fingerprint"
    ) == anchor_config.get("oof_key_fingerprint")
    rows.append(_check_row("oof_key_fingerprint", passed=fingerprint_pass))

    control_submit = _read_csv(
        control_dir.parent / f"{control_run}_submit.csv"
    )
    anchor_submit = _read_csv(
        anchor_dir.parent / f"{anchor_run}_submit.csv"
    )
    submission_keys_pass = _compare_keys(
        control_submit, anchor_submit, SUBMISSION_KEYS
    )
    rows.append(
        _check_row("submission_keys", passed=submission_keys_pass)
    )
    for target in TARGET_COLS:
        delta = (
            _max_abs_delta(control_submit[target], anchor_submit[target])
            if submission_keys_pass
            and target in control_submit
            and target in anchor_submit
            else float("inf")
        )
        rows.append(
            _check_row(
                f"submission_{target}",
                passed=delta <= prediction_tolerance_kwh,
                max_abs_delta=delta,
                tolerance=prediction_tolerance_kwh,
            )
        )

    metrics = pd.DataFrame(rows)
    decision = {
        "run_id": control_run,
        "anchor_run_id": anchor_run,
        "status": "PASS" if bool(metrics["passed"].all()) else "FAIL",
        "tolerance": float(metric_tolerance),
        "metric_tolerance": float(metric_tolerance),
        "prediction_tolerance_kwh": float(prediction_tolerance_kwh),
        "check_count": int(len(metrics)),
        "failed_checks": metrics.loc[~metrics["passed"], "check"].tolist(),
        "max_prediction_delta": float(
            metrics.loc[
                metrics["check"].isin(
                    [
                        "oof_prediction",
                        *[f"submission_{target}" for target in TARGET_COLS],
                    ]
                ),
                "max_abs_delta",
            ].max()
        ),
    }
    return metrics, decision


def _write_phase1_outputs(
    root: Path,
    metrics: pd.DataFrame,
    decision: Mapping[str, Any],
) -> dict[str, str]:
    analysis_dir = root / "reports" / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = analysis_dir / "gbdt_v6_phase1_control_parity.csv"
    decision_path = analysis_dir / "gbdt_v6_phase1_control_decision.json"
    report_path = root / "reports" / "gbdt_v6_phase1_control_report_ko.md"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    payload = {
        **decision,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    decision_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = [
        "# GBDT V6 Phase 1 Control Parity",
        "",
        f"- Status: **{decision['status']}**",
        f"- Control: `{decision['run_id']}`",
        f"- Anchor: `{decision['anchor_run_id']}`",
        f"- Metric tolerance: `{decision['metric_tolerance']}`",
        f"- Prediction tolerance (kWh): `{decision['prediction_tolerance_kwh']}`",
        f"- Maximum prediction delta: `{decision['max_prediction_delta']}`",
        f"- Failed checks: `{', '.join(decision['failed_checks']) if decision['failed_checks'] else 'none'}`",
        "",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    return {
        "parity": str(metrics_path),
        "decision": str(decision_path),
        "report": str(report_path),
    }


def run_phase1_control(root: Path, output_root: Path) -> dict[str, Any]:
    root = root.resolve()
    phase0_path = root / "reports" / "analysis_runs" / "gbdt_v6_phase0_decision.json"
    phase0 = _read_json(phase0_path)
    if not bool(phase0.get("phase1_authorized")):
        raise RuntimeError("Phase 0 did not authorize Phase 1")

    contract = load_contract(
        root / "configs" / "gbdt_v6_external_data_contract.json"
    )
    feature_catalog = _read_json(
        root / "configs" / "gbdt_v6_external_feature_blocks.json"
    )
    validate_block_catalog(feature_catalog)
    sample = read_csv(root / "open" / "sample_submission.csv")
    _, loader_audit = join_external_blocks(
        sample.loc[:, SUBMISSION_KEYS], []
    )
    if int(loader_audit.iloc[0]["added_feature_count"]) != 0:
        raise AssertionError("Phase 1 control exposed external features")
    if contract["version"] != "gbdt_v6_external_data_contract_v1":
        raise ValueError("Unexpected V6 contract version")

    bundle = build_feature_bundle(root / "open", interpolate=False)
    result = train_candidate(
        external_control_spec(), bundle, output_root=output_root.resolve()
    )
    control_dir = output_root.resolve() / f"{CONTROL_RUN_ID}_models"
    anchor_dir = root / "open" / f"{ANCHOR_RUN_ID}_models"
    metrics, decision = compare_control_to_anchor(control_dir, anchor_dir)
    outputs = _write_phase1_outputs(root, metrics, decision)
    join_path = root / "reports" / "analysis_runs" / "gbdt_v6_external_join_audit.csv"
    existing = _read_csv(join_path) if join_path.exists() else pd.DataFrame()
    control_join = loader_audit.assign(source_id="phase1_control_empty_loader")
    pd.concat([existing, control_join], ignore_index=True, sort=False).to_csv(
        join_path, index=False, encoding="utf-8-sig"
    )
    payload = {
        **decision,
        "outputs": outputs,
        "model_paths": result["paths"],
    }
    if decision["status"] != "PASS":
        raise RuntimeError(
            f"Phase 1 control parity failed: {decision['failed_checks']}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train V6 external-data candidates"
    )
    parser.add_argument("--phase", choices=["control", "atomic"], required=True)
    parser.add_argument(
        "--batch",
        choices=["weather_ensemble", "station_terrain", "ecmwf"],
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-root", default="open")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.phase == "control":
        result = run_phase1_control(root, root / args.output_root)
    else:
        if args.batch is None:
            parser.error("--batch is required for --phase atomic")
        result = run_phase2_batch(root, root / args.output_root, args.batch)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

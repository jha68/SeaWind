from __future__ import annotations

import hashlib
import json
import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from external_features_gbdt_v6 import (
    augment_bundle_with_block,
    build_phase2_feature_block,
    load_contract,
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
from train_gbdt_external_candidates_v6 import (
    SUBMISSION_KEYS,
    _compare_keys,
    _phase2_artifacts_reusable,
    _scoped_validation_metrics,
    phase2_fit_mask,
    write_submission_preserving_anchor_text,
)
from train_gbdt_weight_sweep_v3 import WeightSweepSpec
from train_gbdt_weight_sweep_v3 import (
    candidate_paths,
    fit_fold_weights,
    fit_weighted_model,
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
from weights_gbdt_v3 import WeightPolicy
from weights_gbdt_v3 import fit_weight_policy


TARGET = "kpx_group_3"
FAMILY_CONTRACTS: dict[str, dict[str, Any]] = {
    "catboost": {
        "objective": "MAE",
        "feature_family": "spatial_full",
        "max_estimators": 900,
        "learning_rate": 0.04,
        "alpha": 2.75,
        "anchor_run_id": "cat_group3_target_composed_v3",
        "slot_weight": 0.60,
    },
    "xgboost": {
        "objective": "reg:absoluteerror",
        "feature_family": "spatial_full",
        "max_estimators": 1000,
        "learning_rate": 0.04,
        "alpha": 2.75,
        "anchor_run_id": "xgb_group3_target_composed_v3",
        "slot_weight": 0.35,
    },
}
EPS = 1e-9


@dataclass(frozen=True)
class Phase3FamilyCandidate:
    run_id: str
    family: str
    block_id: str
    source_id: str
    training_mode: str
    anchor_run_id: str
    slot_weight: float
    target: str = TARGET
    include_availability_flag: bool = True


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


def load_phase3a_catalog(
    path: Path,
    source_audit: Path,
) -> tuple[Phase3FamilyCandidate, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_hash = str(payload.get("catalog_sha256", ""))
    if not expected_hash or _catalog_sha256(payload) != expected_hash:
        raise ValueError("Phase 3A catalog SHA256 mismatch")
    rows = payload.get("candidates")
    if not isinstance(rows, list) or len(rows) != 6:
        raise ValueError("Phase 3A catalog must contain exactly six candidates")
    audit = pd.read_csv(source_audit, encoding="utf-8-sig")
    local_state = audit.set_index("source_id")["local_state"].astype(str).to_dict()
    candidates: list[Phase3FamilyCandidate] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Phase 3A candidate must be an object")
        candidate = Phase3FamilyCandidate(
            run_id=str(row["run_id"]),
            family=str(row["family"]),
            block_id=str(row["block_id"]),
            source_id=str(row["source_id"]),
            training_mode=str(row["training_mode"]),
            anchor_run_id=str(row["anchor_run_id"]),
            slot_weight=float(row["slot_weight"]),
        )
        contract = FAMILY_CONTRACTS.get(candidate.family)
        if contract is None:
            raise ValueError(f"{candidate.run_id}: unsupported family")
        if candidate.anchor_run_id != contract["anchor_run_id"]:
            raise ValueError(f"{candidate.run_id}: family anchor mismatch")
        if candidate.slot_weight != contract["slot_weight"]:
            raise ValueError(f"{candidate.run_id}: family slot weight mismatch")
        if candidate.training_mode not in {"full", "matched_control"}:
            raise ValueError(f"{candidate.run_id}: invalid training mode")
        if candidate.training_mode == "full" and candidate.block_id not in {
            "ecmwf_det_g3",
            "ecmwf_enfo_g3",
        }:
            raise ValueError(f"{candidate.run_id}: invalid external block")
        if (
            candidate.training_mode == "matched_control"
            and candidate.block_id != "ecmwf_matched_control"
        ):
            raise ValueError(f"{candidate.run_id}: invalid control block")
        if local_state.get(candidate.source_id) != "ELIGIBLE_FOR_LOCAL_EXPERIMENT":
            raise ValueError(f"{candidate.run_id}: source is not locally eligible")
        candidates.append(candidate)
    run_ids = [candidate.run_id for candidate in candidates]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Phase 3A catalog contains duplicate run_id")
    if sum(candidate.training_mode == "full" for candidate in candidates) != 4:
        raise ValueError("Phase 3A catalog must contain four full candidates")
    return tuple(candidates)


def phase3a_family_spec(candidate: Phase3FamilyCandidate) -> WeightSweepSpec:
    contract = FAMILY_CONTRACTS[candidate.family]
    return WeightSweepSpec(
        run_id=candidate.run_id,
        run_name=f"GBDT V6 Phase 3A {candidate.family} {candidate.block_id}",
        family=candidate.family,
        objective=str(contract["objective"]),
        feature_family=str(contract["feature_family"]),
        max_estimators=int(contract["max_estimators"]),
        learning_rate=float(contract["learning_rate"]),
        policy=WeightPolicy(kind="generation", alpha=float(contract["alpha"])),
    )


def phase3a_internal_variants(
    candidate: Phase3FamilyCandidate,
) -> tuple[Phase3FamilyCandidate, ...]:
    if candidate.training_mode != "full":
        return ()
    return (
        replace(
            candidate,
            run_id=f"{candidate.run_id}__matched",
            training_mode="matched",
            include_availability_flag=False,
        ),
    )


def _phase3a_feature_context(
    candidate: Phase3FamilyCandidate,
    base_bundle: FeatureBundle,
    contract: Mapping[str, Any],
) -> tuple[FeatureBundle, pd.Series]:
    availability_block = (
        "ecmwf_det_g3"
        if candidate.block_id == "ecmwf_matched_control"
        else candidate.block_id
    )
    block = build_phase2_feature_block(
        base_bundle, availability_block, TARGET, contract
    )
    if candidate.training_mode == "matched_control":
        return base_bundle, block.availability_train
    bundle = augment_bundle_with_block(
        base_bundle, candidate.block_id, (TARGET,), contract
    )
    if not candidate.include_availability_flag:
        column = "v6_ecmwf_available"
        if column in bundle.x_train[TARGET]:
            bundle.x_train[TARGET].drop(columns=column, inplace=True)
            bundle.x_test[TARGET].drop(columns=column, inplace=True)
            bundle.feature_columns[TARGET] = list(bundle.x_train[TARGET].columns)
    return bundle, block.availability_train


def _phase3a_signature(
    candidate: Phase3FamilyCandidate,
    bundle: FeatureBundle,
    root: Path,
    catalog_sha256: str,
) -> tuple[str, dict[str, Any]]:
    spec = phase3a_family_spec(candidate)
    columns = list(
        select_feature_frame(
            bundle.x_train[TARGET], spec.feature_family
        ).columns
    )
    payload = {
        "candidate": asdict(candidate),
        "model_spec": asdict(spec),
        "catalog_sha256": catalog_sha256,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hashes": {TARGET: canonical_sha256(columns)},
        "feature_counts": {TARGET: len(columns)},
        "software_versions": software_versions(),
        "code_sha256": {
            str(path): file_sha256(path)
            for path in (
                root / "train_gbdt_external_family_v6.py",
                root / "external_features_gbdt_v6.py",
                root / "weights_gbdt_v3.py",
                root / "validation_gbdt_v3.py",
            )
        },
    }
    return canonical_sha256(payload), payload


def train_phase3a_candidate(
    candidate: Phase3FamilyCandidate,
    base_bundle: FeatureBundle,
    root: Path,
    output_root: Path,
    contract: Mapping[str, Any],
    catalog_sha256: str,
) -> dict[str, Any]:
    root = root.resolve()
    output_root = output_root.resolve()
    bundle, availability = _phase3a_feature_context(
        candidate, base_bundle, contract
    )
    spec = phase3a_family_spec(candidate)
    paths = candidate_paths(spec, output_root)
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    signature, signature_payload = _phase3a_signature(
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
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    sample = read_csv(root / "open" / "sample_submission.csv")
    anchor_path = root / "open" / f"{candidate.anchor_run_id}_submit.csv"
    anchor_submit = read_csv(anchor_path)
    if not _compare_keys(sample, anchor_submit, SUBMISSION_KEYS):
        raise ValueError("Family anchor submission key mismatch")
    final_predictions = anchor_submit.loc[:, sample.columns].copy()
    raw_final_predictions = final_predictions.copy()
    x_train = select_feature_frame(
        bundle.x_train[TARGET], spec.feature_family
    )
    x_test = coerce_numeric_frame(
        bundle.x_test[TARGET].loc[:, x_train.columns]
    )
    fit_mode = (
        "matched"
        if candidate.training_mode in {"matched", "matched_control"}
        else "full"
    )
    oof_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    iterations: list[int] = []
    actual_objective = ""
    for fold in (
        item for item in rolling_fold_definitions() if item.target == TARGET
    ):
        train_mask, valid_mask = phase2_fit_mask(
            labels, fold, TARGET, availability, fit_mode
        )
        y_fit_kwh = labels.loc[train_mask, TARGET]
        y_valid_kwh = labels.loc[valid_mask, TARGET]
        fit_weights, valid_weights, normalization_mean = fit_fold_weights(
            y_fit_kwh, y_valid_kwh, TARGET, spec.policy
        )
        model = fit_weighted_model(
            spec=spec,
            target=TARGET,
            x_fit=x_train.loc[train_mask],
            y_fit=y_fit_kwh / CAPACITY_KWH[TARGET],
            x_valid=x_train.loc[valid_mask],
            y_valid=y_valid_kwh / CAPACITY_KWH[TARGET],
            n_estimators=spec.max_estimators,
            early_stopping=True,
            sample_weight_fit=fit_weights,
            sample_weight_valid=valid_weights,
        )
        actual_objective = actual_model_objective(model, spec.family)
        if not objective_matches(spec.objective, actual_objective, spec.family):
            raise ValueError(
                f"{candidate.run_id}/{fold.fold_id}: objective mismatch "
                f"{actual_objective}"
            )
        iteration = best_iteration(model, spec.max_estimators)
        iterations.append(iteration)
        pred_cf_raw = np.asarray(
            model.predict(x_train.loc[valid_mask]), dtype=float
        )
        pred_raw = pred_cf_raw * CAPACITY_KWH[TARGET]
        pred = clip_kwh(pred_raw, TARGET, spec.clip_policy)
        frame = prediction_frame(
            labels,
            TARGET,
            valid_mask,
            pred,
            fold.fold_id,
            pred_raw_kwh=pred_raw,
            pred_cf_raw=pred_cf_raw,
        )
        oof_rows.append(frame)
        metrics = metrics_from_predictions(TARGET, frame)
        fold_rows.append(
            {
                "candidate": candidate.run_id,
                "family": candidate.family,
                "block_id": candidate.block_id,
                "source_id": candidate.source_id,
                "training_mode": candidate.training_mode,
                "include_availability_flag": candidate.include_availability_flag,
                "target": TARGET,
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
                            / CAPACITY_KWH[TARGET]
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
            f"{candidate.run_id} {fold.fold_id}: "
            f"score={metrics['official_score']:.6f} "
            f"FiCR={metrics['official_ficr']:.6f} iter={iteration}",
            flush=True,
        )

    final_iteration = max(80, int(np.median(iterations)))
    full_mask = labels[TARGET].notna()
    if fit_mode == "matched":
        full_mask &= pd.Series(
            np.asarray(availability, dtype=bool), index=labels.index
        )
    final_y_kwh = labels.loc[full_mask, TARGET]
    fitted_policy = fit_weight_policy(final_y_kwh, TARGET, spec.policy)
    final_model = fit_weighted_model(
        spec=spec,
        target=TARGET,
        x_fit=x_train.loc[full_mask],
        y_fit=final_y_kwh / CAPACITY_KWH[TARGET],
        x_valid=None,
        y_valid=None,
        n_estimators=final_iteration,
        early_stopping=False,
        sample_weight_fit=fitted_policy.transform(final_y_kwh, TARGET),
    )
    final_objective = actual_model_objective(final_model, spec.family)
    if not objective_matches(spec.objective, final_objective, spec.family):
        raise ValueError(f"{candidate.run_id}: final objective mismatch")
    pred_test_cf = np.asarray(final_model.predict(x_test), dtype=float)
    pred_test_raw = pred_test_cf * CAPACITY_KWH[TARGET]
    final_predictions[TARGET] = clip_kwh(
        pred_test_raw, TARGET, spec.clip_policy
    )
    raw_final_predictions[TARGET] = pred_test_raw
    save_model(final_model, spec.model_spec(), paths["model_dir"] / TARGET)

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(
        ["target", "fold_id", "forecast_kst_dtm"]
    )
    expected = expected_oof_keys(labels)
    expected = expected.loc[expected["target"].eq(TARGET)].reset_index(drop=True)
    assert_oof_keys(oof, expected)
    fold_metrics = pd.DataFrame(fold_rows)
    validation_metrics = _scoped_validation_metrics(
        fold_metrics, oof, {TARGET: final_iteration}, (TARGET,)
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
        final_predictions, paths["submit"], anchor_path, (TARGET,)
    )
    raw_final_predictions.to_csv(
        paths["model_dir"] / "test_raw_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.Series(list(x_train.columns), name="feature").to_csv(
        paths["model_dir"] / f"feature_schema_{TARGET}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    for target in TARGET_COLS:
        if (
            (final_predictions[target] < -EPS).any()
            or (final_predictions[target] > CAPACITY_KWH[target] + EPS).any()
        ):
            raise ValueError(f"{candidate.run_id}: prediction outside capacity")
    config = {
        **signature_payload,
        "artifact_signature": signature,
        "run_id": candidate.run_id,
        "git_commit": git_commit(),
        "oof_key_fingerprint": oof_key_fingerprint(oof),
        "actual_model_objectives": {TARGET: actual_objective},
        "final_n_estimators": {TARGET: final_iteration},
        "final_weight_normalization_mean": {
            TARGET: fitted_policy.normalization_mean
        },
        "target_scope": [TARGET],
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


def run_phase3a_family(
    root: Path,
    output_root: Path,
    family: str,
) -> dict[str, Any]:
    root = root.resolve()
    catalog_path = root / "configs/gbdt_v6_phase3a_execution_catalog.json"
    catalog_payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    candidates = load_phase3a_catalog(
        catalog_path,
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )
    selected = tuple(
        candidate for candidate in candidates if candidate.family == family
    )
    if not selected:
        raise ValueError(f"Unknown Phase 3A family: {family}")
    contract = load_contract(
        root / "configs/gbdt_v6_external_data_contract.json"
    )
    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    results: list[dict[str, Any]] = []
    for candidate in selected:
        results.append(
            train_phase3a_candidate(
                candidate,
                base_bundle,
                root,
                output_root,
                contract,
                str(catalog_payload["catalog_sha256"]),
            )
        )
        for variant in phase3a_internal_variants(candidate):
            results.append(
                train_phase3a_candidate(
                    variant,
                    base_bundle,
                    root,
                    output_root,
                    contract,
                    str(catalog_payload["catalog_sha256"]),
                )
            )
    return {
        "phase": "phase3a_family_transfer",
        "family": family,
        "local_experiment_only": True,
        "submission_authorized": False,
        "runs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train V6 Phase 3A external family candidates"
    )
    parser.add_argument("--family", choices=sorted(FAMILY_CONTRACTS), required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-root", default="open")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = run_phase3a_family(
        root, root / args.output_root, args.family
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

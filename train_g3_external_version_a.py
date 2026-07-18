from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from train_gbdt_weight_sweep_v3 import WeightSweepSpec
from weights_gbdt_v3 import WeightPolicy


ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG = Path("configs/gbdt_g3_version_a_catalog.json")
G3_TARGET = "kpx_group_3"

FAMILY_SETTINGS: dict[str, dict[str, Any]] = {
    "lightgbm": {
        "objective": "regression_l1",
        "feature_family": "spatial_full_hardened",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    },
    "catboost": {
        "objective": "MAE",
        "feature_family": "spatial_full",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": WeightPolicy(kind="generation", alpha=2.75),
    },
    "xgboost": {
        "objective": "reg:absoluteerror",
        "feature_family": "spatial_full",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": WeightPolicy(kind="generation", alpha=2.75),
    },
}


def family_spec(candidate: Any) -> WeightSweepSpec:
    family = str(candidate.family)
    if family not in FAMILY_SETTINGS:
        raise ValueError(f"Unsupported G3 Version A family: {family}")
    setting = FAMILY_SETTINGS[family]
    blocks = tuple(str(block) for block in candidate.blocks)
    label = "+".join(blocks) if blocks else "native"
    return WeightSweepSpec(
        run_id=str(candidate.run_id),
        run_name=f"G3 Version A {family} {label}",
        family=family,
        objective=str(setting["objective"]),
        feature_family=str(setting["feature_family"]),
        max_estimators=int(setting["max_estimators"]),
        learning_rate=float(setting["learning_rate"]),
        policy=setting["policy"],
    )


def classify_replay(diagnostics: Mapping[str, Any]) -> str:
    integrity_flags = (
        "same_clipping_count",
        "same_feature_schema_hash",
        "same_training_row_fingerprint",
        "same_oof_keys",
    )
    if not all(bool(diagnostics.get(key, False)) for key in integrity_flags):
        return "REPLAY_FAILED"

    exact = (
        float(diagnostics["prediction_correlation"]) >= 0.999999999
        and float(diagnostics["mean_abs_prediction_delta_capacity_fraction"])
        <= 1e-8
        and float(diagnostics["p99_abs_prediction_delta_capacity_fraction"])
        <= 1e-7
        and float(diagnostics["max_abs_prediction_delta_capacity_fraction"])
        <= 1e-6
        and float(diagnostics["official_score_abs_delta"]) <= 1e-8
        and float(diagnostics["volume_shift_abs"]) <= 1e-8
    )
    if exact:
        return "EXACT_REPLAY"

    compatible = (
        float(diagnostics["prediction_correlation"]) >= 0.999
        and float(diagnostics["mean_abs_prediction_delta_capacity_fraction"])
        <= 0.001
        and float(diagnostics["p99_abs_prediction_delta_capacity_fraction"])
        <= 0.005
        and float(diagnostics["max_abs_prediction_delta_capacity_fraction"])
        <= 0.02
        and float(diagnostics["official_score_abs_delta"]) <= 0.0005
        and float(diagnostics["volume_shift_abs"]) <= 0.01
    )
    return "COMPATIBILITY_REPLAY" if compatible else "REPLAY_FAILED"


def replay_diagnostics(
    anchor: pd.DataFrame,
    replay: pd.DataFrame,
    *,
    capacity_kwh: float,
    same_feature_schema_hash: bool,
    same_training_row_fingerprint: bool,
    official_score_abs_delta: float,
) -> dict[str, Any]:
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    same_oof_keys = bool(
        all(key in anchor and key in replay for key in keys)
        and anchor[keys].astype(str).equals(replay[keys].astype(str))
    )
    if not same_oof_keys:
        return {
            "same_oof_keys": False,
            "same_clipping_count": False,
            "same_feature_schema_hash": same_feature_schema_hash,
            "same_training_row_fingerprint": same_training_row_fingerprint,
            "prediction_correlation": float("nan"),
            "mean_abs_prediction_delta_capacity_fraction": float("inf"),
            "p99_abs_prediction_delta_capacity_fraction": float("inf"),
            "max_abs_prediction_delta_capacity_fraction": float("inf"),
            "official_score_abs_delta": official_score_abs_delta,
            "volume_shift_abs": float("inf"),
        }
    prediction_column = (
        "prediction_kwh" if "prediction_kwh" in anchor.columns else "prediction"
    )
    if prediction_column not in replay.columns:
        raise ValueError("Replay prediction column does not match anchor")
    a = pd.to_numeric(anchor[prediction_column], errors="raise").to_numpy(float)
    b = pd.to_numeric(replay[prediction_column], errors="raise").to_numpy(float)
    delta_cf = np.abs(b - a) / float(capacity_kwh)
    anchor_volume = float(np.sum(a))
    volume_shift = abs(float(np.sum(b)) / anchor_volume - 1.0) if anchor_volume else 0.0
    clipping_a = int(np.count_nonzero((a <= 0.0) | (a >= capacity_kwh)))
    clipping_b = int(np.count_nonzero((b <= 0.0) | (b >= capacity_kwh)))
    return {
        "same_oof_keys": True,
        "same_clipping_count": clipping_a == clipping_b,
        "same_feature_schema_hash": bool(same_feature_schema_hash),
        "same_training_row_fingerprint": bool(same_training_row_fingerprint),
        "prediction_correlation": float(np.corrcoef(a, b)[0, 1]),
        "mean_abs_prediction_delta_capacity_fraction": float(np.mean(delta_cf)),
        "p99_abs_prediction_delta_capacity_fraction": float(np.quantile(delta_cf, 0.99)),
        "max_abs_prediction_delta_capacity_fraction": float(np.max(delta_cf)),
        "official_score_abs_delta": float(abs(official_score_abs_delta)),
        "volume_shift_abs": float(volume_shift),
    }


def write_candidate_artifacts(
    *,
    run_id: str,
    output_root: Path,
    oof: pd.DataFrame,
    test_predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    config: Mapping[str, Any],
    model_files: Sequence[Path] = (),
    feature_lineage: pd.DataFrame | None = None,
) -> dict[str, Path]:
    if set(oof["target"].astype(str)) != {G3_TARGET}:
        raise ValueError(f"{run_id}: Version A artifacts must contain G3 only")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    final_dir = output_root / run_id
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=output_root))
    try:
        paths = {
            "root": temp_dir,
            "oof": temp_dir / "oof_predictions.parquet",
            "test": temp_dir / "test_predictions.parquet",
            "fold_metrics": temp_dir / "fold_metrics.csv",
            "validation_metrics": temp_dir / "validation_metrics.csv",
            "config": temp_dir / "candidate_config.json",
        }
        oof.to_parquet(paths["oof"], index=False)
        test_predictions.to_parquet(paths["test"], index=False)
        fold_metrics.to_csv(paths["fold_metrics"], index=False)
        validation_metrics.to_csv(paths["validation_metrics"], index=False)
        if feature_lineage is not None:
            feature_lineage.to_csv(temp_dir / "feature_lineage.csv", index=False)
        payload = dict(config)
        payload.update(
            {
                "run_id": run_id,
                "target_scope": [G3_TARGET],
                "local_experiment_only": True,
                "submission_authorized": False,
            }
        )
        paths["config"].write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if model_files:
            model_dir = temp_dir / "models"
            model_dir.mkdir()
            for source in model_files:
                shutil.copy2(source, model_dir / source.name)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(temp_dir, final_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return {
        "root": final_dir,
        "oof": final_dir / "oof_predictions.parquet",
        "test": final_dir / "test_predictions.parquet",
        "fold_metrics": final_dir / "fold_metrics.csv",
        "validation_metrics": final_dir / "validation_metrics.csv",
        "config": final_dir / "candidate_config.json",
    }


_PHASE_ALIASES = {
    "g3a-lgb-replay": "lgb-replay",
    "g3a-lgb-atomic": "lgb-atomic",
    "g3a-lgb-interaction": "lgb-interaction",
    "g3a-family-transfer": "family-transfer",
    "g3a-confirm": "confirm",
}


def phase_alias_command(alias: str, catalog: Path = DEFAULT_CATALOG) -> list[str]:
    if alias not in _PHASE_ALIASES:
        raise ValueError(f"Unknown G3 Version A phase alias: {alias}")
    return [
        "python",
        "train_g3_external_version_a.py",
        "--phase",
        _PHASE_ALIASES[alias],
        "--catalog",
        str(catalog),
    ]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def _catalog_hash(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = str(payload.get("catalog_sha256", ""))
    if not value:
        raise ValueError("G3 Version A catalog has no hash")
    return value


def _g3_part(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[frame["target"].eq(G3_TARGET)].copy()
    return result.sort_values(["fold_id", "forecast_kst_dtm"]).reset_index(drop=True)


def _metric_row(oof: pd.DataFrame, fold_metrics: pd.DataFrame) -> pd.DataFrame:
    from train_gbdt_candidates_v2 import metrics_from_predictions

    metrics = metrics_from_predictions(G3_TARGET, oof)
    scores = pd.to_numeric(fold_metrics["official_score"], errors="raise")
    return pd.DataFrame(
        [
            {
                "target": G3_TARGET,
                "valid_rows": len(oof),
                "official_eval_rows": int(metrics["official_eval_rows"]),
                "fold_score_mean": float(scores.mean()),
                "fold_score_std": float(scores.std(ddof=0)),
                "fold_score_robust": float(scores.mean() - 0.3 * scores.std(ddof=0)),
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                **metrics,
            }
        ]
    )


def _long_test_predictions(submit: pd.DataFrame) -> pd.DataFrame:
    required = {"forecast_id", "forecast_kst_dtm", G3_TARGET}
    if not required.issubset(submit.columns):
        raise ValueError(f"Missing test prediction columns: {sorted(required - set(submit))}")
    return pd.DataFrame(
        {
            "forecast_id": submit["forecast_id"],
            "forecast_kst_dtm": submit["forecast_kst_dtm"],
            "target": G3_TARGET,
            "prediction": pd.to_numeric(submit[G3_TARGET], errors="raise"),
        }
    )


V6_REUSE_MAP = {
    "g3a_lgb_both_gefs_mean": "gbdt_v6_lgb_gefs_mean",
    "g3a_lgb_both_gefs_spread": "gbdt_v6_lgb_gefs_spread",
    "g3a_lgb_both_kma_safe": "gbdt_v6_lgb_kma_safe",
    "g3a_lgb_both_ecmwf_det": "gbdt_v6_lgb_g3_ecmwf_det",
    "g3a_lgb_both_ecmwf_enfo": "gbdt_v6_lgb_g3_ecmwf_enfo",
    "g3a_lgb_both_ecmwf_thermo": "gbdt_v6_lgb_g3_ecmwf_thermo",
}


def _register_existing_run(
    *,
    candidate: Any,
    source_run_id: str,
    root: Path,
    output_root: Path,
    catalog_sha256: str,
    reuse_kind: str,
) -> dict[str, Any]:
    source_dir = root / "open" / f"{source_run_id}_models"
    oof_path = source_dir / "oof_predictions.csv"
    folds_path = source_dir / "fold_metrics.csv"
    validation_path = source_dir / "validation_metrics.csv"
    submit_path = root / "open" / f"{source_run_id}_submit.csv"
    config_path = source_dir / "candidate_config.json"
    required = [oof_path, folds_path, validation_path, submit_path, config_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Reusable run {source_run_id} is incomplete: {missing}")

    oof = _g3_part(_read_csv(oof_path))
    fold_metrics = _read_csv(folds_path)
    fold_metrics = fold_metrics.loc[fold_metrics["target"].eq(G3_TARGET)].copy()
    validation_metrics = _read_csv(validation_path)
    validation_metrics = validation_metrics.loc[
        validation_metrics["target"].eq(G3_TARGET)
    ].copy()
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    model_candidates = [
        source_dir / "kpx_group_3.txt",
        source_dir / "kpx_group_3.cbm",
        source_dir / "kpx_group_3.json",
        source_dir / "feature_schema_kpx_group_3.csv",
    ]
    model_files = [path for path in model_candidates if path.exists()]
    paths = write_candidate_artifacts(
        run_id=candidate.run_id,
        output_root=output_root,
        oof=oof,
        test_predictions=_long_test_predictions(_read_csv(submit_path)),
        fold_metrics=fold_metrics,
        validation_metrics=validation_metrics,
        config={
            "candidate": asdict(candidate),
            "model_spec": asdict(family_spec(candidate)),
            "catalog_sha256": catalog_sha256,
            "artifact_origin": reuse_kind,
            "reused_from_run_id": source_run_id,
            "source_feature_schema_hash": source_config.get(
                "feature_schema_hashes", {}
            ).get(G3_TARGET),
            "source_oof_key_fingerprint": source_config.get("oof_key_fingerprint"),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        model_files=model_files,
    )
    return {
        "run_id": candidate.run_id,
        "status": "REUSED",
        "source_run_id": source_run_id,
        "artifact_dir": str(paths["root"]),
    }


def run_lgb_replay(
    *, root: Path, output_root: Path, catalog: Any, catalog_sha256: str
) -> dict[str, Any]:
    candidate = catalog.native_replays["lightgbm"]
    registered = _register_existing_run(
        candidate=candidate,
        source_run_id="gbdt_v6_lgb_external_control",
        root=root,
        output_root=output_root,
        catalog_sha256=catalog_sha256,
        reuse_kind="V6_NATIVE_REPLAY_CONTROL",
    )
    anchor_dir = root / "open" / "lgb_spatial_l1_mixed_a225_b025_v3_models"
    replay_dir = output_root / candidate.run_id
    anchor = _g3_part(_read_csv(anchor_dir / "oof_predictions.csv"))
    replay = pd.read_parquet(replay_dir / "oof_predictions.parquet")
    anchor_config = json.loads((anchor_dir / "candidate_config.json").read_text())
    replay_source_config = json.loads(
        (root / "open" / "gbdt_v6_lgb_external_control_models" / "candidate_config.json").read_text()
    )
    from train_gbdt_candidates_v2 import metrics_from_predictions

    anchor_score = float(metrics_from_predictions(G3_TARGET, anchor)["official_score"])
    replay_score = float(metrics_from_predictions(G3_TARGET, replay)["official_score"])
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    row_fingerprint_equal = anchor_config.get("fold_schema_fingerprint") == replay_source_config.get(
        "fold_schema_fingerprint"
    ) and anchor[keys].astype(str).equals(replay[keys].astype(str))
    diagnostics = replay_diagnostics(
        anchor,
        replay,
        capacity_kwh=21000.0,
        same_feature_schema_hash=(
            anchor_config.get("feature_schema_hashes", {}).get(G3_TARGET)
            == replay_source_config.get("feature_schema_hashes", {}).get(G3_TARGET)
        ),
        same_training_row_fingerprint=row_fingerprint_equal,
        official_score_abs_delta=abs(replay_score - anchor_score),
    )
    state = classify_replay(diagnostics)
    row = {
        "run_id": candidate.run_id,
        "replay_state": state,
        "anchor_official_score": anchor_score,
        "replay_official_score": replay_score,
        **diagnostics,
    }
    analysis_dir = root / "reports" / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        analysis_dir / "gbdt_g3_version_a_replay_metrics.csv", index=False
    )
    if state == "REPLAY_FAILED":
        raise RuntimeError("G3 Version A LightGBM native replay failed")
    return {**registered, **row}


def _require_replay_gate(root: Path) -> None:
    path = root / "reports" / "analysis_runs" / "gbdt_g3_version_a_replay_metrics.csv"
    if not path.exists():
        raise RuntimeError("Run lgb-replay before opening atomic/package training")
    state = str(_read_csv(path).iloc[0]["replay_state"])
    if state not in {"EXACT_REPLAY", "COMPATIBILITY_REPLAY"}:
        raise RuntimeError(f"G3 Version A replay gate is closed: {state}")


def _require_local_source_eligibility(
    root: Path, candidates: Sequence[Any]
) -> pd.DataFrame:
    from g3_external_version_a import (
        BLOCK_METADATA,
        reconcile_source_scope,
    )

    selection = _read_csv(
        root / "reports" / "analysis_runs" / "gbdt_v7_external_source_selection.csv"
    )
    audit = _read_csv(
        root / "reports" / "analysis_runs" / "gbdt_v6_external_source_audit.csv"
    )
    block_scopes = {block: (G3_TARGET,) for block in BLOCK_METADATA}
    reconciled = reconcile_source_scope(
        selection, block_scopes, source_audit=audit
    )
    required_blocks = {
        block for candidate in candidates for block in tuple(candidate.blocks)
    }
    required_sources = {
        str(BLOCK_METADATA[block]["source_id"]) for block in required_blocks
    }
    g3 = reconciled.loc[
        reconciled["target"].eq(G3_TARGET)
        & reconciled["source_id"].astype(str).isin(required_sources)
    ].copy()
    if set(g3["source_id"].astype(str)) != required_sources:
        raise RuntimeError("G3 Version A source eligibility rows are incomplete")
    if not g3["eligible_for_local_model"].astype(bool).all():
        failed = g3.loc[~g3["eligible_for_local_model"].astype(bool), "source_id"]
        raise RuntimeError(
            f"G3 Version A local source gate failed: {failed.astype(str).tolist()}"
        )
    if g3["eligible_for_model"].astype(bool).any():
        raise RuntimeError(
            "Local G3A execution expected provenance-blocked submission state"
        )
    path = (
        root
        / "reports"
        / "analysis_runs"
        / "gbdt_g3_version_a_source_eligibility.csv"
    )
    g3.sort_values("source_id").to_csv(path, index=False)
    return g3


def run_lgb_atomic(
    *,
    root: Path,
    output_root: Path,
    catalog: Any,
    catalog_sha256: str,
    run_ids: set[str] | None,
) -> dict[str, Any]:
    _require_replay_gate(root)
    selected = [
        candidate
        for candidate in catalog.atomic_candidates
        if run_ids is None or candidate.run_id in run_ids
    ]
    if not selected:
        raise ValueError("No atomic G3 Version A candidates selected")
    _require_local_source_eligibility(root, selected)
    rows = [
        _register_existing_run(
            candidate=candidate,
            source_run_id=V6_REUSE_MAP[candidate.run_id],
            root=root,
            output_root=output_root,
            catalog_sha256=catalog_sha256,
            reuse_kind="STRICT_V6_ATOMIC_REUSE",
        )
        for candidate in selected
    ]
    manifest = pd.DataFrame(rows)
    path = root / "reports" / "analysis_runs" / "gbdt_g3_version_a_atomic_manifest.csv"
    if path.exists():
        prior = _read_csv(path)
        manifest = pd.concat([prior, manifest], ignore_index=True).drop_duplicates(
            "run_id", keep="last"
        )
    manifest.sort_values("run_id").to_csv(path, index=False)
    return {"phase": "lgb-atomic", "runs": rows}


def _candidate_artifact_reusable(
    candidate: Any, output_root: Path, catalog_sha256: str
) -> bool:
    root = output_root / candidate.run_id
    required = [
        root / "oof_predictions.parquet",
        root / "test_predictions.parquet",
        root / "fold_metrics.csv",
        root / "validation_metrics.csv",
        root / "candidate_config.json",
    ]
    if not all(path.exists() for path in required):
        return False
    try:
        config = json.loads(required[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        config.get("catalog_sha256") == catalog_sha256
        and config.get("candidate") == asdict(candidate)
    )


def _train_g3_candidate(
    *,
    candidate: Any,
    root: Path,
    output_root: Path,
    catalog_sha256: str,
) -> dict[str, Any]:
    if _candidate_artifact_reusable(candidate, output_root, catalog_sha256):
        return {
            "run_id": candidate.run_id,
            "status": "REUSED_STRICT_G3A_ARTIFACT",
            "artifact_dir": str(output_root / candidate.run_id),
        }

    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import CAPACITY_KWH, build_feature_bundle, read_csv
    from g3_external_version_a import build_g3a_bundle, feature_lineage_rows
    from train_gbdt_backbone_v3 import (
        actual_model_objective,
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
    from train_gbdt_weight_sweep_v3 import fit_fold_weights, fit_weighted_model
    from validation_gbdt_v3 import (
        assert_oof_keys,
        canonical_sha256,
        expected_oof_keys,
        fold_masks,
        fold_schema_fingerprint,
        oof_key_fingerprint,
        rolling_fold_definitions,
    )
    from weights_gbdt_v3 import fit_weight_policy

    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    contract = load_contract(root / "configs" / "gbdt_v6_external_data_contract.json")
    bundle = build_g3a_bundle(base_bundle, candidate, contract)
    lineage = feature_lineage_rows(bundle, candidate)
    spec = family_spec(candidate)
    labels = base_bundle.base.train_df[["forecast_kst_dtm", G3_TARGET]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    x_train = select_feature_frame(bundle.x_train[G3_TARGET], spec.feature_family)
    x_test = coerce_numeric_frame(bundle.x_test[G3_TARGET].loc[:, x_train.columns])
    feature_schema_hash = canonical_sha256(list(x_train.columns))
    training_row_fingerprint = canonical_sha256(
        labels.loc[labels[G3_TARGET].notna(), "forecast_kst_dtm"]
        .astype(str)
        .tolist()
    )

    oof_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    target_iterations: list[int] = []
    model_files: list[Path] = []
    with tempfile.TemporaryDirectory(prefix=f"{candidate.run_id}_models_") as temp_name:
        model_temp = Path(temp_name)
        for fold in (
            item for item in rolling_fold_definitions() if item.target == G3_TARGET
        ):
            train_mask, valid_mask = fold_masks(labels, fold)
            y_fit_kwh = labels.loc[train_mask, G3_TARGET]
            y_valid_kwh = labels.loc[valid_mask, G3_TARGET]
            fit_weights, valid_weights, normalization_mean = fit_fold_weights(
                y_fit_kwh, y_valid_kwh, G3_TARGET, spec.policy
            )
            model = fit_weighted_model(
                spec=spec,
                target=G3_TARGET,
                x_fit=x_train.loc[train_mask],
                y_fit=y_fit_kwh / CAPACITY_KWH[G3_TARGET],
                x_valid=x_train.loc[valid_mask],
                y_valid=y_valid_kwh / CAPACITY_KWH[G3_TARGET],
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
            target_iterations.append(iteration)
            pred_cf_raw = np.asarray(
                model.predict(x_train.loc[valid_mask]), dtype=float
            )
            pred_raw = pred_cf_raw * CAPACITY_KWH[G3_TARGET]
            pred = clip_kwh(pred_raw, G3_TARGET, spec.clip_policy)
            frame = prediction_frame(
                labels,
                G3_TARGET,
                valid_mask,
                pred,
                fold.fold_id,
                pred_raw_kwh=pred_raw,
                pred_cf_raw=pred_cf_raw,
            )
            oof_rows.append(frame)
            metrics = metrics_from_predictions(G3_TARGET, frame)
            fold_rows.append(
                {
                    "candidate": candidate.run_id,
                    "target": G3_TARGET,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": int(iteration),
                    "weight_kind": spec.policy.kind,
                    "weight_alpha": spec.policy.alpha,
                    "weight_beta": spec.policy.beta,
                    "train_weight_normalization_mean": normalization_mean,
                    "one_minus_nmae": metrics["official_one_minus_nmae"],
                    "ficr": metrics["official_ficr"],
                    **metrics,
                }
            )
            prefix = model_temp / f"{G3_TARGET}_{fold.fold_id}"
            save_model(model, spec.model_spec(), prefix)
            model_files.extend(model_temp.glob(f"{prefix.name}.*"))
            print(
                f"{candidate.run_id} {fold.fold_id}: "
                f"score={metrics['official_score']:.6f} iter={iteration}",
                flush=True,
            )

        final_iteration = max(80, int(np.median(target_iterations)))
        full_mask = labels[G3_TARGET].notna()
        final_y = labels.loc[full_mask, G3_TARGET]
        final_policy = fit_weight_policy(final_y, G3_TARGET, spec.policy)
        final_model = fit_weighted_model(
            spec=spec,
            target=G3_TARGET,
            x_fit=x_train.loc[full_mask],
            y_fit=final_y / CAPACITY_KWH[G3_TARGET],
            x_valid=None,
            y_valid=None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=final_policy.transform(final_y, G3_TARGET),
        )
        final_prefix = model_temp / f"{G3_TARGET}_final"
        save_model(final_model, spec.model_spec(), final_prefix)
        model_files.extend(model_temp.glob(f"{final_prefix.name}.*"))
        schema_path = model_temp / f"feature_schema_{G3_TARGET}.csv"
        pd.Series(list(x_train.columns), name="feature").to_csv(
            schema_path, index=False
        )
        model_files.append(schema_path)

        pred_test_raw = (
            np.asarray(final_model.predict(x_test), dtype=float)
            * CAPACITY_KWH[G3_TARGET]
        )
        pred_test = clip_kwh(pred_test_raw, G3_TARGET, spec.clip_policy)
        sample = read_csv(root / "open" / "sample_submission.csv")
        test_predictions = pd.DataFrame(
            {
                "forecast_id": sample["forecast_id"],
                "forecast_kst_dtm": sample["forecast_kst_dtm"],
                "target": G3_TARGET,
                "prediction": pred_test,
                "prediction_raw": pred_test_raw,
            }
        )
        oof = pd.concat(oof_rows, ignore_index=True).sort_values(
            ["target", "fold_id", "forecast_kst_dtm"]
        )
        expected = expected_oof_keys(
            base_bundle.base.train_df[["forecast_kst_dtm", G3_TARGET]]
        )
        expected = expected.loc[expected["target"].eq(G3_TARGET)].reset_index(
            drop=True
        )
        assert_oof_keys(oof, expected)
        fold_metrics = pd.DataFrame(fold_rows)
        validation_metrics = _metric_row(oof, fold_metrics)
        paths = write_candidate_artifacts(
            run_id=candidate.run_id,
            output_root=output_root,
            oof=oof,
            test_predictions=test_predictions,
            fold_metrics=fold_metrics,
            validation_metrics=validation_metrics,
            config={
                "candidate": asdict(candidate),
                "model_spec": asdict(spec),
                "catalog_sha256": catalog_sha256,
                "feature_schema_hashes": {G3_TARGET: feature_schema_hash},
                "feature_count": len(x_train.columns),
                "training_row_fingerprint": training_row_fingerprint,
                "fold_schema_fingerprint": fold_schema_fingerprint(),
                "oof_key_fingerprint": oof_key_fingerprint(oof),
                "final_n_estimators": {G3_TARGET: final_iteration},
                "software_versions": software_versions(),
                "artifact_origin": "G3A_NATIVE_TRAINING",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            model_files=model_files,
            feature_lineage=lineage,
        )
    return {
        "run_id": candidate.run_id,
        "status": "TRAINED",
        "artifact_dir": str(paths["root"]),
    }


def _upsert_manifest(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    if path.exists():
        frame = pd.concat([_read_csv(path), frame], ignore_index=True)
    frame.drop_duplicates("run_id", keep="last").sort_values("run_id").to_csv(
        path, index=False
    )


def run_lgb_interaction(
    *,
    root: Path,
    output_root: Path,
    catalog: Any,
    catalog_sha256: str,
    run_ids: set[str] | None,
) -> dict[str, Any]:
    _require_replay_gate(root)
    selected = [
        candidate
        for candidate in catalog.package_candidates
        if run_ids is None or candidate.run_id in run_ids
    ]
    if not selected:
        raise ValueError("No package G3 Version A candidates selected")
    _require_local_source_eligibility(root, selected)
    rows = [
        _train_g3_candidate(
            candidate=candidate,
            root=root,
            output_root=output_root,
            catalog_sha256=catalog_sha256,
        )
        for candidate in selected
    ]
    _upsert_manifest(
        root / "reports" / "analysis_runs" / "gbdt_g3_version_a_package_manifest.csv",
        rows,
    )
    return {"phase": "lgb-interaction", "runs": rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train G3 external Version A candidates")
    parser.add_argument(
        "--phase",
        required=True,
        choices=("lgb-replay", "lgb-atomic", "lgb-interaction", "family-transfer", "confirm"),
    )
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--output-root", type=Path, default=Path("reports/artifacts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from g3_external_version_a import load_g3a_catalog

    root = ROOT.resolve()
    catalog_path = (root / args.catalog).resolve() if not args.catalog.is_absolute() else args.catalog
    output_root = (
        (root / args.output_root).resolve()
        if not args.output_root.is_absolute()
        else args.output_root
    )
    catalog = load_g3a_catalog(catalog_path)
    catalog_sha256 = _catalog_hash(catalog_path)
    requested = set(args.runs) if args.runs else None
    if args.phase == "lgb-replay":
        result = run_lgb_replay(
            root=root,
            output_root=output_root,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
        )
    elif args.phase == "lgb-atomic":
        result = run_lgb_atomic(
            root=root,
            output_root=output_root,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
            run_ids=requested,
        )
    elif args.phase == "lgb-interaction":
        result = run_lgb_interaction(
            root=root,
            output_root=output_root,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
            run_ids=requested,
        )
    else:
        raise SystemExit(f"Phase {args.phase} is outside the requested A0-A2 scope")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import Pool

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, build_feature_bundle, read_csv
from train_gbdt_backbone_v3 import actual_model_objective, objective_matches
from train_gbdt_candidates_v2 import (
    CandidateSpec as ModelSpec,
    best_iteration,
    clip_kwh,
    coerce_numeric_frame,
    make_model,
    metrics_from_predictions,
    prediction_frame,
    save_model,
    select_feature_frame,
)
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    expected_oof_keys,
    fold_masks,
    fold_schema_fingerprint,
    oof_key_fingerprint,
    rolling_fold_definitions,
)
from weights_gbdt_v4 import V4WeightPolicy, fit_weight_policy


DATA_DIR = Path("open")
CATALOG_PATH = Path("configs/gbdt_v4_candidate_catalog.json")
PARENT_SUBMIT_PATH = DATA_DIR / "gbdt_weighted_ensemble_v3_submit.csv"
WAVE_ONE_IDS = (
    "xgb_g3_a250_v4",
    "xgb_g3_a300_v4",
    "cat_spatial_mae_mixed_a225_b025_v4",
    "cat_g3_mixed_a275_b025_v4",
    "lgb_spatial_l1_mixed_a225_b010_v4",
    "lgb_spatial_huber_a020_genw_a225_v4",
    "cat_spatial_rmse_genw_a225_v4",
    "xgb_spatial_pseudohuber_genw_a225_v4",
)


@dataclass(frozen=True)
class CatalogCandidate:
    candidate_id: str
    decision_scope: str
    family: str
    target_scope: str
    feature_family: str
    objective: str
    weight_policy: str
    source_run_id: str | None
    oof_path: str
    config_sha256: str
    status: str


@dataclass(frozen=True)
class CandidateCatalog:
    version: str
    fold_schema: str
    candidates: tuple[CatalogCandidate, ...]


def load_candidate_catalog(path: Path = CATALOG_PATH) -> CandidateCatalog:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Candidate catalog must contain candidates")
    candidates = tuple(CatalogCandidate(**row) for row in rows)
    ids = [item.candidate_id for item in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Candidate catalog contains duplicate candidate_id")
    if payload.get("fold_schema") != FOLD_SCHEMA_VERSION:
        raise ValueError("Candidate catalog fold schema does not match frozen V4 protocol")
    return CandidateCatalog(str(payload["catalog_version"]), str(payload["fold_schema"]), candidates)


def select_catalog_candidates(
    catalog: CandidateCatalog,
    candidate_ids: Sequence[str],
) -> tuple[CatalogCandidate, ...]:
    by_id = {candidate.candidate_id: candidate for candidate in catalog.candidates}
    unknown = [candidate_id for candidate_id in candidate_ids if candidate_id not in by_id]
    if unknown:
        raise ValueError(f"Candidates outside frozen catalog: {unknown}")
    return tuple(by_id[candidate_id] for candidate_id in candidate_ids)


def phase3_wave_one_ids(catalog: CandidateCatalog) -> tuple[str, ...]:
    select_catalog_candidates(catalog, WAVE_ONE_IDS)
    return WAVE_ONE_IDS


def parse_weight_policy(value: str) -> V4WeightPolicy:
    patterns = (
        (r"generation_alpha_([0-9.]+)$", lambda m: V4WeightPolicy("generation", alpha=float(m.group(1)))),
        (
            r"mixed_alpha_([0-9.]+)_beta_([0-9.]+)$",
            lambda m: V4WeightPolicy("mixed", alpha=float(m.group(1)), beta=float(m.group(2))),
        ),
        (
            r"power_([0-9.]+)_alpha_([0-9.]+)_beta_([0-9.]+)$",
            lambda m: V4WeightPolicy(
                "power", power=float(m.group(1)), alpha=float(m.group(2)), beta=float(m.group(3))
            ),
        ),
    )
    for pattern, factory in patterns:
        match = re.fullmatch(pattern, value)
        if match:
            return factory(match)
    raise ValueError(f"Unsupported V4 weight policy: {value}")


def _model_spec(candidate: CatalogCandidate) -> ModelSpec:
    settings = {
        "lightgbm": (1400, 0.035),
        "catboost": (900, 0.04),
        "xgboost": (1000, 0.04),
    }
    if candidate.family not in settings:
        raise ValueError(f"Candidate {candidate.candidate_id} is not a trainable GBDT family")
    max_estimators, learning_rate = settings[candidate.family]
    return ModelSpec(
        run_id=candidate.candidate_id,
        run_name=candidate.candidate_id,
        family=candidate.family,
        objective=candidate.objective,
        model_version=candidate.candidate_id,
        max_estimators=max_estimators,
        learning_rate=learning_rate,
        feature_family=candidate.feature_family,
        clip_policy="capacity",
        sample_weight_policy=candidate.weight_policy,
    )


def _fit_model(
    spec: ModelSpec,
    target: str,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_valid: pd.DataFrame | None,
    y_valid: pd.Series | None,
    *,
    n_estimators: int,
    early_stopping: bool,
    sample_weight_fit: np.ndarray,
    sample_weight_valid: np.ndarray | None,
) -> Any:
    model = make_model(spec, target, n_estimators=n_estimators, early_stopping=early_stopping)
    if spec.family == "lightgbm" and spec.objective == "huber":
        model.set_params(alpha=0.20)
    if spec.family == "lightgbm":
        eval_set = None if x_valid is None or y_valid is None else [(x_valid, y_valid)]
        callbacks = [lgb.early_stopping(80, verbose=False)] if early_stopping and eval_set else []
        model.fit(
            x_fit,
            y_fit,
            sample_weight=sample_weight_fit,
            eval_set=eval_set,
            eval_sample_weight=None if eval_set is None else [sample_weight_valid],
            eval_metric="mae",
            callbacks=callbacks,
        )
        return model
    if spec.family == "catboost":
        eval_set = None
        if early_stopping and x_valid is not None and y_valid is not None:
            if sample_weight_valid is None:
                raise ValueError("CatBoost V4 early stopping requires validation weights")
            eval_set = Pool(x_valid, label=y_valid, weight=sample_weight_valid)
        model.fit(
            x_fit,
            y_fit,
            sample_weight=sample_weight_fit,
            eval_set=eval_set,
            use_best_model=eval_set is not None,
            verbose=False,
        )
        return model
    if spec.family == "xgboost":
        eval_set = None if x_valid is None or y_valid is None else [(x_valid, y_valid)]
        model.fit(
            x_fit,
            y_fit,
            sample_weight=sample_weight_fit,
            eval_set=eval_set,
            sample_weight_eval_set=None if eval_set is None else [sample_weight_valid],
            verbose=False,
        )
        return model
    raise ValueError(f"Unknown family: {spec.family}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_paths(candidate: CatalogCandidate) -> dict[str, Path]:
    model_dir = DATA_DIR / f"{candidate.candidate_id}_models"
    return {
        "model_dir": model_dir,
        "oof": model_dir / "oof_predictions.csv",
        "fold_metrics": model_dir / "fold_metrics.csv",
        "validation_metrics": model_dir / "validation_metrics.csv",
        "config": model_dir / "candidate_config.json",
        "submit": DATA_DIR / f"{candidate.candidate_id}_submit.csv",
    }


def _targets(candidate: CatalogCandidate) -> tuple[str, ...]:
    return tuple(TARGET_COLS) if candidate.target_scope == "all" else (candidate.target_scope,)


def aggregate_v4_target_metrics(
    fold_metrics: pd.DataFrame,
    oof: pd.DataFrame,
    final_n_estimators: Mapping[str, int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for target in TARGET_COLS:
        part = oof[oof["target"].eq(target)].copy()
        if part.empty:
            continue
        target_folds = fold_metrics[fold_metrics["target"].eq(target)]
        if target_folds.empty:
            raise ValueError(f"{target}: OOF rows exist without fold metrics")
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
                "fold_score_robust": float(scores.mean() - 0.3 * scores.std(ddof=0)),
                "one_minus_nmae": metrics.get("official_one_minus_nmae"),
                "ficr": metrics.get("official_ficr"),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def train_candidate(candidate: CatalogCandidate, bundle: Any, catalog_version: str) -> dict[str, Any]:
    paths = _artifact_paths(candidate)
    required = [paths["oof"], paths["fold_metrics"], paths["validation_metrics"], paths["config"], paths["submit"]]
    if all(path.exists() for path in required):
        config = json.loads(paths["config"].read_text(encoding="utf-8"))
        if config.get("catalog_version") == catalog_version and config.get("candidate", {}).get("candidate_id") == candidate.candidate_id:
            print(f"{candidate.candidate_id}: reusing V4 catalog artifact", flush=True)
            return {
                "candidate": candidate.candidate_id,
                "fold_metrics": pd.read_csv(paths["fold_metrics"], encoding="utf-8-sig"),
                "validation_metrics": pd.read_csv(paths["validation_metrics"], encoding="utf-8-sig"),
                "reused": True,
            }

    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    sample = read_csv(DATA_DIR / "sample_submission.csv")
    final_predictions = (
        read_csv(PARENT_SUBMIT_PATH).copy()
        if candidate.target_scope != "all"
        else sample[["forecast_id", "forecast_kst_dtm"]].copy()
    )
    model_spec = _model_spec(candidate)
    weight_policy = parse_weight_policy(candidate.weight_policy)
    oof_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    final_iterations: dict[str, int] = {}
    normalization_means: dict[str, float] = {}
    actual_objectives: dict[str, str] = {}

    for target in _targets(candidate):
        x_train = select_feature_frame(bundle.x_train[target], candidate.feature_family)
        x_test = coerce_numeric_frame(bundle.x_test[target].loc[:, x_train.columns])
        iterations: list[int] = []
        for fold in [item for item in rolling_fold_definitions() if item.target == target]:
            train_mask, valid_mask = fold_masks(labels, fold)
            y_fit = labels.loc[train_mask, target]
            y_valid = labels.loc[valid_mask, target]
            fitted_policy = fit_weight_policy(y_fit, target, weight_policy)
            train_weights = fitted_policy.transform(y_fit, target)
            valid_weights = fitted_policy.transform(y_valid, target)
            model = _fit_model(
                model_spec,
                target,
                x_train.loc[train_mask],
                y_fit / CAPACITY_KWH[target],
                x_train.loc[valid_mask],
                y_valid / CAPACITY_KWH[target],
                n_estimators=model_spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=train_weights,
                sample_weight_valid=valid_weights,
            )
            actual = actual_model_objective(model, candidate.family)
            if not objective_matches(candidate.objective, actual, candidate.family):
                raise ValueError(f"{candidate.candidate_id}/{target}/{fold.fold_id}: objective mismatch {actual}")
            actual_objectives[target] = actual
            iteration = best_iteration(model, model_spec.max_estimators)
            iterations.append(iteration)
            prediction_cf = np.asarray(model.predict(x_train.loc[valid_mask]), dtype=float)
            prediction_raw = prediction_cf * CAPACITY_KWH[target]
            prediction = clip_kwh(prediction_raw, target)
            frame = prediction_frame(
                labels,
                target,
                valid_mask,
                prediction,
                fold.fold_id,
                pred_raw_kwh=prediction_raw,
                pred_cf_raw=prediction_cf,
            )
            oof_rows.append(frame)
            metrics = metrics_from_predictions(target, frame)
            fold_rows.append(
                {
                    "candidate": candidate.candidate_id,
                    "target": target,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": iteration,
                    "train_weight_normalization_mean": fitted_policy.normalization_mean,
                    "weight_kind": weight_policy.kind,
                    "weight_alpha": weight_policy.alpha,
                    "weight_beta": weight_policy.beta,
                    "weight_power": weight_policy.power,
                    **metrics,
                }
            )
            print(
                f"{candidate.candidate_id} {target} {fold.fold_id}: score={metrics['official_score']:.6f} iter={iteration}",
                flush=True,
            )

        final_iteration = max(80, int(np.median(iterations)))
        final_iterations[target] = final_iteration
        full_mask = labels[target].notna()
        y_full = labels.loc[full_mask, target]
        final_policy = fit_weight_policy(y_full, target, weight_policy)
        normalization_means[target] = final_policy.normalization_mean
        final_model = _fit_model(
            model_spec,
            target,
            x_train.loc[full_mask],
            y_full / CAPACITY_KWH[target],
            None,
            None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=final_policy.transform(y_full, target),
            sample_weight_valid=None,
        )
        final_prediction = np.asarray(final_model.predict(x_test), dtype=float) * CAPACITY_KWH[target]
        final_predictions[target] = clip_kwh(final_prediction, target)
        save_model(final_model, model_spec, paths["model_dir"] / target)

    oof = pd.concat(oof_rows, ignore_index=True).sort_values(["target", "fold_id", "forecast_kst_dtm"])
    expected = expected_oof_keys(labels)
    expected = expected[expected["target"].isin(_targets(candidate))].reset_index(drop=True)
    if oof_key_fingerprint(oof) != oof_key_fingerprint(expected):
        raise ValueError(f"{candidate.candidate_id}: target-scope OOF key fingerprint mismatch")
    fold_metrics = pd.DataFrame(fold_rows)
    validation_metrics = aggregate_v4_target_metrics(fold_metrics, oof, final_iterations)
    oof.to_csv(paths["oof"], index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(paths["fold_metrics"], index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(paths["validation_metrics"], index=False, encoding="utf-8-sig")
    final_predictions.to_csv(paths["submit"], index=False, encoding="utf-8-sig")
    config = {
        "catalog_version": catalog_version,
        "candidate": asdict(candidate),
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "oof_key_fingerprint": oof_key_fingerprint(oof),
        "actual_model_objectives": actual_objectives,
        "final_n_estimators": final_iterations,
        "final_weight_normalization_mean": normalization_means,
        "train_only_weight_normalization": True,
        "code_sha256": {
            str(path): _file_sha256(path)
            for path in [Path(__file__), Path("weights_gbdt_v4.py"), Path("validation_gbdt_v3.py")]
        },
    }
    paths["config"].write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "candidate": candidate.candidate_id,
        "fold_metrics": fold_metrics,
        "validation_metrics": validation_metrics,
        "reused": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train catalog-locked GBDT V4 Phase 3 candidates.")
    parser.add_argument("--candidates", default="wave1", help="wave1 or comma-separated candidate ids")
    args = parser.parse_args()
    catalog = load_candidate_catalog()
    candidate_ids = (
        phase3_wave_one_ids(catalog)
        if args.candidates == "wave1"
        else tuple(item.strip() for item in args.candidates.split(",") if item.strip())
    )
    selected = select_catalog_candidates(catalog, candidate_ids)
    print(f"Building shared feature bundle for {len(selected)} V4 candidates...", flush=True)
    bundle = build_feature_bundle(DATA_DIR, interpolate=False)
    results = [train_candidate(candidate, bundle, catalog.version) for candidate in selected]
    summary_rows = []
    for result in results:
        folds = result["fold_metrics"]
        scores = folds["official_score"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "candidate": result["candidate"],
                "mean_score": float(scores.mean()),
                "pooled_robust": float(scores.mean() - 0.3 * scores.std(ddof=0)),
                "reused": result["reused"],
            }
        )
    report_path = Path("reports/gbdt_v4_phase3_candidate_metrics.csv")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(report_path, index=False, encoding="utf-8-sig")
    print(json.dumps({"trained": [row["candidate"] for row in summary_rows]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

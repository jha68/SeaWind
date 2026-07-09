from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from train_lightgbm_weighted_ensemble import (
    CAPACITY_KWH,
    DATA_DIR,
    RANDOM_STATE,
    TARGET_COLS,
    evaluate_weight_candidates,
    markdown_table,
    official_group_metrics,
    read_csv,
    score_batch,
    summarize_source_metrics as _unused_summarize_source_metrics,
)


MODEL_DIR = DATA_DIR / "catboost_weighted_ensemble_models"
OUTPUT_PATH = DATA_DIR / "catboost_weighted_ensemble_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "catboost_weighted_ensemble_v1"
RUN_ID = "catboost_weighted_ensemble"

COARSE_GRID_STEP = 0.05
RANDOM_SAMPLES = 80000
REFINE_SAMPLES = 80000

CANDIDATE_RUNS = {
    "initial": {
        "run_id": "lightgbm_initial",
        "submit_path": DATA_DIR / "lightgbm_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_models" / "validation_metrics.csv",
    },
    "wind_features": {
        "run_id": "lightgbm_wind_features",
        "submit_path": DATA_DIR / "lightgbm_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_wind_features_models" / "validation_metrics.csv",
    },
    "high_wind_features": {
        "run_id": "lightgbm_high_wind_features",
        "submit_path": DATA_DIR / "lightgbm_high_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_high_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_high_wind_features_models" / "validation_metrics.csv",
    },
    "disagreement_features": {
        "run_id": "lightgbm_disagreement_features",
        "submit_path": DATA_DIR / "lightgbm_disagreement_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "lightgbm_disagreement_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "lightgbm_disagreement_features_models" / "validation_metrics.csv",
    },
    "catboost_high_wind": {
        "run_id": "catboost_high_wind_features",
        "submit_path": DATA_DIR / "catboost_high_wind_features_submit.csv",
        "validation_predictions_path": DATA_DIR / "catboost_high_wind_features_models" / "validation_predictions.csv",
        "validation_metrics_path": DATA_DIR / "catboost_high_wind_features_models" / "validation_metrics.csv",
    },
}


def coarse_simplex_grid(n_models: int, step: float) -> np.ndarray:
    units = int(round(1.0 / step))
    rows: list[list[int]] = []

    def rec(remaining: int, depth: int, current: list[int]) -> None:
        if depth == n_models - 1:
            rows.append([*current, remaining])
            return
        for value in range(remaining + 1):
            rec(remaining - value, depth + 1, [*current, value])

    rec(units, 0, [])
    return np.asarray(rows, dtype=float) / units


def load_previous_lightgbm_weights(candidate_labels: list[str]) -> np.ndarray:
    previous_path = DATA_DIR / "lightgbm_weighted_ensemble_models" / "weights.csv"
    previous = read_csv(previous_path)
    rows = []
    for target in TARGET_COLS:
        weight = np.zeros(len(candidate_labels), dtype=float)
        target_weights = previous.loc[previous["target"] == target].set_index("candidate")["weight"]
        for idx, label in enumerate(candidate_labels):
            if label in target_weights.index:
                weight[idx] = float(target_weights.loc[label])
        if weight.sum() > 0:
            weight = weight / weight.sum()
        rows.append(weight)
    return np.asarray(rows)


def load_validation_stack() -> dict[str, pd.DataFrame]:
    validation_by_run: dict[str, pd.DataFrame] = {}
    base_keys: pd.DataFrame | None = None

    for label, spec in CANDIDATE_RUNS.items():
        path = spec["validation_predictions_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        df = read_csv(path)
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        df = df.sort_values(["target", "forecast_kst_dtm"]).reset_index(drop=True)
        validation_by_run[label] = df

        keys = df[["forecast_kst_dtm", "target", "actual"]].copy()
        if base_keys is None:
            base_keys = keys
        elif not base_keys.equals(keys):
            raise ValueError(f"{label}: validation rows do not align with the baseline run.")

    return validation_by_run


def build_candidate_weights(
    target: str,
    candidate_labels: list[str],
    previous_weight: np.ndarray,
) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_STATE + 100 + TARGET_COLS.index(target))
    n_models = len(candidate_labels)
    coarse = coarse_simplex_grid(n_models, COARSE_GRID_STEP)
    identity = np.eye(n_models)
    broad = rng.dirichlet(np.ones(n_models), size=RANDOM_SAMPLES)

    cat_index = candidate_labels.index("catboost_high_wind")
    cat_sweeps = []
    for cat_weight in np.linspace(0, 0.5, 51):
        rest = previous_weight.copy()
        rest[cat_index] = 0
        rest_sum = rest.sum()
        if rest_sum == 0:
            rest[:] = 1.0 / (n_models - 1)
            rest[cat_index] = 0
            rest_sum = rest.sum()
        rest = rest / rest_sum * (1.0 - cat_weight)
        rest[cat_index] = cat_weight
        cat_sweeps.append(rest)

    return np.vstack([previous_weight[None, :], identity, coarse, broad, np.asarray(cat_sweeps)])


def refine_weights(
    target: str,
    actual: np.ndarray,
    candidate_predictions: np.ndarray,
    initial_weight: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(RANDOM_STATE + 200 + TARGET_COLS.index(target))
    n_models = len(initial_weight)
    alpha = np.maximum(initial_weight * 1500.0, 0.5)
    dirichlet = rng.dirichlet(alpha, size=REFINE_SAMPLES)
    jitter = initial_weight[None, :] + rng.normal(0, 0.02, size=(REFINE_SAMPLES, n_models))
    jitter = np.clip(jitter, 0, None)
    zero_rows = jitter.sum(axis=1) == 0
    if zero_rows.any():
        jitter[zero_rows, :] = 1.0 / n_models
    jitter = jitter / jitter.sum(axis=1, keepdims=True)
    candidates = np.vstack([initial_weight[None, :], np.eye(n_models), dirichlet, jitter])
    return evaluate_weight_candidates(target, actual, candidate_predictions, candidates)


def optimize_group_weights(
    validation_by_run: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_labels = list(CANDIDATE_RUNS)
    previous_weights = load_previous_lightgbm_weights(candidate_labels)
    weight_rows = []
    metric_rows = []
    validation_prediction_rows = []

    for target_idx, target in enumerate(TARGET_COLS):
        base = validation_by_run[candidate_labels[0]]
        target_mask = base["target"] == target
        actual = base.loc[target_mask, "actual"].to_numpy(dtype=float)
        candidate_predictions = np.vstack(
            [
                validation_by_run[label].loc[target_mask, "prediction"].to_numpy(dtype=float)
                for label in candidate_labels
            ]
        )

        candidates = build_candidate_weights(target, candidate_labels, previous_weights[target_idx])
        initial_weight, initial_score, initial_mae = evaluate_weight_candidates(
            target,
            actual,
            candidate_predictions,
            candidates,
        )
        best_weight, best_score, best_mae = refine_weights(target, actual, candidate_predictions, initial_weight)

        ensemble_pred = np.clip(best_weight @ candidate_predictions, 0, CAPACITY_KWH[target])
        metrics = official_group_metrics(target, actual, ensemble_pred)
        metric_rows.append(
            {
                "target": target,
                "train_rows": 0,
                "valid_rows": int(len(actual)),
                "official_eval_rows": metrics["official_eval_rows"],
                "best_iteration": 0,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "normalized_mae": metrics["normalized_mae"],
                "official_nmae": metrics["official_nmae"],
                "official_one_minus_nmae": metrics["official_one_minus_nmae"],
                "official_ficr": metrics["official_ficr"],
                "official_score": metrics["official_score"],
            }
        )

        for label, weight in zip(candidate_labels, best_weight):
            weight_rows.append(
                {
                    "target": target,
                    "candidate": label,
                    "source_run_id": CANDIDATE_RUNS[label]["run_id"],
                    "weight": float(weight),
                    "coarse_grid_step": COARSE_GRID_STEP,
                    "initial_best_score": initial_score,
                    "initial_best_mae": initial_mae,
                    "refined_best_score": best_score,
                    "refined_best_mae": best_mae,
                }
            )

        target_predictions = pd.DataFrame(
            {
                "forecast_kst_dtm": base.loc[target_mask, "forecast_kst_dtm"].to_numpy(),
                "target": target,
                "actual": actual,
                "prediction": ensemble_pred,
                "residual": ensemble_pred - actual,
                "abs_error": np.abs(ensemble_pred - actual),
                "error_rate": np.abs(ensemble_pred - actual) / CAPACITY_KWH[target],
                "is_official_eval": actual >= CAPACITY_KWH[target] * 0.10,
            }
        )
        target_predictions["month"] = pd.to_datetime(target_predictions["forecast_kst_dtm"]).dt.month
        target_predictions["hour"] = pd.to_datetime(target_predictions["forecast_kst_dtm"]).dt.hour
        validation_prediction_rows.append(target_predictions)

        print(
            f"{target}: score={metrics['official_score']:.6f}, mae={metrics['mae']:.3f}, "
            f"weights={dict(zip(candidate_labels, np.round(best_weight, 4)))}"
        )

    return (
        pd.DataFrame(weight_rows),
        pd.DataFrame(metric_rows),
        pd.concat(validation_prediction_rows, ignore_index=True),
    )


def build_submission(weights: pd.DataFrame) -> pd.DataFrame:
    candidate_labels = list(CANDIDATE_RUNS)
    submissions = {}
    for label, spec in CANDIDATE_RUNS.items():
        path = spec["submit_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        df = read_csv(path)
        df["forecast_kst_dtm"] = pd.to_datetime(df["forecast_kst_dtm"])
        submissions[label] = df

    first = submissions[candidate_labels[0]]
    output = first[["forecast_id", "forecast_kst_dtm"]].copy()
    for label in candidate_labels[1:]:
        if not first[["forecast_id", "forecast_kst_dtm"]].equals(
            submissions[label][["forecast_id", "forecast_kst_dtm"]]
        ):
            raise ValueError(f"{label}: submission rows do not align with the baseline run.")

    for target in TARGET_COLS:
        target_weights = (
            weights.loc[weights["target"] == target]
            .set_index("candidate")
            .loc[candidate_labels, "weight"]
            .to_numpy(dtype=float)
        )
        pred_matrix = np.vstack([submissions[label][target].to_numpy(dtype=float) for label in candidate_labels])
        output[target] = np.clip(target_weights @ pred_matrix, 0, CAPACITY_KWH[target])

    return output


def summarize_source_metrics() -> pd.DataFrame:
    rows = []
    for label, spec in CANDIDATE_RUNS.items():
        metrics = read_csv(spec["validation_metrics_path"])
        for _, row in metrics.iterrows():
            rows.append(
                {
                    "candidate": label,
                    "source_run_id": spec["run_id"],
                    "target": row["target"],
                    "mae": row["mae"],
                    "official_one_minus_nmae": row["official_one_minus_nmae"],
                    "official_ficr": row["official_ficr"],
                    "official_score": row["official_score"],
                }
            )
    return pd.DataFrame(rows)


def model_description(weights: pd.DataFrame, metrics: pd.DataFrame, source_metrics: pd.DataFrame) -> str:
    mean_score = metrics["official_score"].mean()
    mean_mae = metrics["mae"].mean()
    weight_table = weights.pivot(index="target", columns="candidate", values="weight").reset_index()
    weight_md = markdown_table(weight_table, ".4f")
    source_summary = (
        source_metrics.groupby("candidate")
        .agg(mean_mae=("mae", "mean"), mean_score=("official_score", "mean"))
        .reset_index()
        .sort_values("mean_score", ascending=False)
    )
    source_md = markdown_table(source_summary, ".5f")
    metrics_md = markdown_table(
        metrics[["target", "mae", "official_one_minus_nmae", "official_ficr", "official_score"]],
        ".5f",
    )

    return f"""이 run은 기존 `lightgbm_weighted_ensemble` 후보에 순수 CatBoost 후보를 추가한 그룹별 weighted ensemble입니다.

기본 구조:
- 후보 run은 `lightgbm_initial`, `lightgbm_wind_features`, `lightgbm_high_wind_features`, `lightgbm_disagreement_features`, `catboost_high_wind_features`입니다.
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각 독립적으로 non-negative, sum=1 weight를 최적화합니다.
- CatBoost 후보는 `lightgbm_high_wind_features`와 같은 고풍속 feature set을 CatBoostRegressor로 학습한 예측값입니다.

Weight 최적화 방식:
- 2024 holdout validation prediction을 기준으로 DACON local group score를 직접 최대화했습니다.
- 기존 LightGBM weighted ensemble weight를 출발점으로 두고, CatBoost weight sweep, 0.05 coarse simplex grid, random Dirichlet 탐색, best 주변 refinement를 사용했습니다.
- 같은 score에서는 validation MAE가 더 낮은 weight를 선택했습니다.
- 최종 test 제출 예측에는 validation에서 선택된 그룹별 weight를 그대로 적용했습니다.

최종 validation 요약:
- 평균 MAE: `{mean_mae:.3f}`
- 평균 local validation score: `{mean_score:.6f}`

그룹별 최종 weight:

{weight_md}

후보 run 평균 validation 성능:

{source_md}

Ensemble 그룹별 validation 성능:

{metrics_md}

생성 산출물:
- 제출 파일: `open/catboost_weighted_ensemble_submit.csv`
- 모델/메타 디렉터리: `open/catboost_weighted_ensemble_models`
- weight 파일: `open/catboost_weighted_ensemble_models/weights.csv`
- 후보 run metric 요약: `open/catboost_weighted_ensemble_models/source_run_metrics.csv`
- validation metrics: `open/catboost_weighted_ensemble_models/validation_metrics.csv`
- validation residuals: `open/catboost_weighted_ensemble_models/validation_predictions.csv`
"""


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    validation_by_run = load_validation_stack()
    weights, validation_metrics, validation_predictions = optimize_group_weights(validation_by_run)
    submission = build_submission(weights)
    source_metrics = summarize_source_metrics()

    if submission[TARGET_COLS].isna().any().any():
        raise ValueError("Submission contains NaN predictions.")
    for target in TARGET_COLS:
        if (submission[target] < 0).any() or (submission[target] > CAPACITY_KWH[target]).any():
            raise ValueError(f"{target}: predictions exceed clipping bounds.")

    weights.to_csv(MODEL_DIR / "weights.csv", index=False, encoding="utf-8-sig")
    source_metrics.to_csv(MODEL_DIR / "source_run_metrics.csv", index=False, encoding="utf-8-sig")
    validation_metrics.to_csv(MODEL_DIR / "validation_metrics.csv", index=False)
    validation_predictions.to_csv(VALIDATION_PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    submission.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Saved: {OUTPUT_PATH}")
    print(submission.head().to_string(index=False))
    print("\nWeights:")
    print(weights.pivot(index="target", columns="candidate", values="weight").to_string())

    from report_results import create_run_report

    report_run = create_run_report(
        run_name="CatBoost Weighted Ensemble",
        run_id=RUN_ID,
        model_name="CatBoost Weighted Ensemble",
        model_version=MODEL_VERSION,
        model_description=model_description(weights, validation_metrics, source_metrics),
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=MODEL_DIR / "validation_metrics.csv",
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Updated dashboard: reports/dashboard.html ({report_run['run_id']})")


if __name__ == "__main__":
    main()

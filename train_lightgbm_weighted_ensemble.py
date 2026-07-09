from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA_DIR = Path("open")
MODEL_DIR = DATA_DIR / "lightgbm_weighted_ensemble_models"
OUTPUT_PATH = DATA_DIR / "lightgbm_weighted_ensemble_submit.csv"
VALIDATION_PREDICTIONS_PATH = MODEL_DIR / "validation_predictions.csv"
MODEL_VERSION = "lightgbm_weighted_ensemble_v1"
RUN_ID = "lightgbm_weighted_ensemble"

TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
RANDOM_STATE = 42
GRID_STEP = 0.01
REFINE_SAMPLES = 50000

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
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def official_group_metrics(target: str, actual: np.ndarray, forecast: np.ndarray) -> dict[str, Any]:
    capacity = CAPACITY_KWH[target]
    official_valid = actual >= capacity * 0.10
    actual_eval = actual[official_valid]
    forecast_eval = forecast[official_valid]
    if len(actual_eval):
        error_rate = np.abs(forecast_eval - actual_eval) / capacity
        official_nmae = float(np.mean(error_rate))
        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        official_ficr = float(np.sum(actual_eval * unit_price) / np.sum(actual_eval * 4.0))
        official_score = float(0.5 * (1 - official_nmae) + 0.5 * official_ficr)
    else:
        official_nmae = None
        official_ficr = None
        official_score = None

    mae = mean_absolute_error(actual, forecast)
    rmse = mean_squared_error(actual, forecast) ** 0.5
    return {
        "official_eval_rows": int(official_valid.sum()),
        "mae": float(mae),
        "rmse": float(rmse),
        "normalized_mae": float(mae / capacity),
        "official_nmae": official_nmae,
        "official_one_minus_nmae": None if official_nmae is None else float(1 - official_nmae),
        "official_ficr": official_ficr,
        "official_score": official_score,
    }


def score_batch(target: str, actual: np.ndarray, predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    capacity = CAPACITY_KWH[target]
    official_valid = actual >= capacity * 0.10
    actual_eval = actual[official_valid]
    pred_eval = predictions[:, official_valid]
    error_rate = np.abs(pred_eval - actual_eval[None, :]) / capacity
    one_minus_nmae = 1.0 - error_rate.mean(axis=1)
    unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
    )
    ficr = (unit_price * actual_eval[None, :]).sum(axis=1) / np.sum(actual_eval * 4.0)
    score = 0.5 * one_minus_nmae + 0.5 * ficr
    mae = np.abs(predictions - actual[None, :]).mean(axis=1)
    return score, mae


def simplex_grid(n_models: int, step: float) -> np.ndarray:
    units = int(round(1.0 / step))
    if n_models != 4:
        raise ValueError("simplex_grid currently expects four candidate models.")
    rows = []
    for a, b, c in combinations(range(units + 3), 3):
        weights = np.diff((-1, a, b, c, units + 3)) - 1
        rows.append(weights / units)
    return np.asarray(rows, dtype=float)


def evaluate_weight_candidates(
    target: str,
    actual: np.ndarray,
    candidate_predictions: np.ndarray,
    candidate_weights: np.ndarray,
    batch_size: int = 512,
) -> tuple[np.ndarray, float, float]:
    best_weight: np.ndarray | None = None
    best_score = -np.inf
    best_mae = np.inf
    pred_matrix = candidate_predictions.astype(float)

    for start in range(0, len(candidate_weights), batch_size):
        weights = candidate_weights[start : start + batch_size]
        ensemble_predictions = weights @ pred_matrix
        score, mae = score_batch(target, actual, ensemble_predictions)
        order = np.lexsort((mae, -score))
        idx = int(order[0])
        if score[idx] > best_score + 1e-12 or (abs(score[idx] - best_score) <= 1e-12 and mae[idx] < best_mae):
            best_score = float(score[idx])
            best_mae = float(mae[idx])
            best_weight = weights[idx].copy()

    if best_weight is None:
        raise ValueError(f"{target}: no candidate weights evaluated.")
    return best_weight, best_score, best_mae


def refine_weights(
    target: str,
    actual: np.ndarray,
    candidate_predictions: np.ndarray,
    initial_weight: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(RANDOM_STATE + TARGET_COLS.index(target))
    alpha = np.maximum(initial_weight * 1000.0, 0.5)
    dirichlet_samples = rng.dirichlet(alpha, size=REFINE_SAMPLES)
    jitter = initial_weight[None, :] + rng.normal(0, 0.015, size=(REFINE_SAMPLES, len(initial_weight)))
    jitter = np.clip(jitter, 0, None)
    jitter_sum = jitter.sum(axis=1, keepdims=True)
    zero_rows = jitter_sum[:, 0] == 0
    if zero_rows.any():
        jitter[zero_rows, :] = 1.0 / len(initial_weight)
        jitter_sum = jitter.sum(axis=1, keepdims=True)
    jitter = jitter / jitter_sum
    candidates = np.vstack(
        [
            initial_weight[None, :],
            np.eye(len(initial_weight)),
            dirichlet_samples,
            jitter,
        ]
    )
    return evaluate_weight_candidates(target, actual, candidate_predictions, candidates)


def load_validation_stack() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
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

    if base_keys is None:
        raise ValueError("No validation predictions were loaded.")
    return validation_by_run, base_keys


def optimize_group_weights(
    validation_by_run: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_labels = list(CANDIDATE_RUNS)
    grid = simplex_grid(len(candidate_labels), GRID_STEP)
    weight_rows = []
    metric_rows = []
    validation_prediction_rows = []

    for target in TARGET_COLS:
        base = validation_by_run[candidate_labels[0]]
        target_mask = base["target"] == target
        actual = base.loc[target_mask, "actual"].to_numpy(dtype=float)
        candidate_predictions = np.vstack(
            [
                validation_by_run[label].loc[target_mask, "prediction"].to_numpy(dtype=float)
                for label in candidate_labels
            ]
        )

        grid_weight, grid_score, grid_mae = evaluate_weight_candidates(target, actual, candidate_predictions, grid)
        best_weight, best_score, best_mae = refine_weights(target, actual, candidate_predictions, grid_weight)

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
                    "grid_step": GRID_STEP,
                    "grid_best_score": grid_score,
                    "grid_best_mae": grid_mae,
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


def markdown_table(df: pd.DataFrame, floatfmt: str = ".5f") -> str:
    formatted = df.copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(lambda value: format(float(value), floatfmt))
    headers = [str(col) for col in formatted.columns]
    rows = formatted.astype(str).values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---" for _ in headers]) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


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

    return f"""이 run은 기존 LightGBM 계열 run들의 validation 예측값을 사용해 그룹별 weighted ensemble을 만든 제출용 run입니다.

기본 구조:
- 새 LightGBM 모델을 다시 학습하지 않고, 이미 생성된 후보 run의 validation/test 예측값을 조합합니다.
- 후보 run은 `lightgbm_initial`, `lightgbm_wind_features`, `lightgbm_high_wind_features`, `lightgbm_disagreement_features`입니다.
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각 독립적으로 weight를 최적화합니다.
- weight는 non-negative이고 그룹별 합이 1이 되는 convex ensemble입니다.

Weight 최적화 방식:
- 2024 holdout validation prediction을 기준으로 DACON 로컬 평가 산식의 group score를 직접 최대화했습니다.
- 먼저 0.01 단위 simplex grid search를 수행하고, 해당 best weight 주변에서 고정 seed random refinement를 추가로 수행했습니다.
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
- 제출 파일: `open/lightgbm_weighted_ensemble_submit.csv`
- 모델/메타 디렉터리: `open/lightgbm_weighted_ensemble_models`
- weight 파일: `open/lightgbm_weighted_ensemble_models/weights.csv`
- 후보 run metric 요약: `open/lightgbm_weighted_ensemble_models/source_run_metrics.csv`
- validation metrics: `open/lightgbm_weighted_ensemble_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_weighted_ensemble_models/validation_predictions.csv`
"""


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    validation_by_run, _ = load_validation_stack()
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
        run_name="LightGBM Weighted Ensemble",
        run_id=RUN_ID,
        model_name="LightGBM Weighted Ensemble",
        model_version=MODEL_VERSION,
        model_description=model_description(weights, validation_metrics, source_metrics),
        prediction_path=OUTPUT_PATH,
        validation_metrics_path=MODEL_DIR / "validation_metrics.csv",
        validation_predictions_path=VALIDATION_PREDICTIONS_PATH,
    )
    print(f"Updated dashboard: reports/dashboard.html ({report_run['run_id']})")


if __name__ == "__main__":
    main()

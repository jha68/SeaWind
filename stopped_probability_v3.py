from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from analyze_scada_regimes import load_scada_long
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from validation_gbdt_v3 import FOLD_SCHEMA_VERSION, canonical_sha256, rolling_fold_definitions


RANDOM_STATE = 42
FEATURE_FAMILY = "spatial_core"
CACHE_SCHEMA_VERSION = "stopped_probability_v3_chronological_1"
METRIC_COLUMNS = (
    "target",
    "fold_id",
    "partition",
    "roc_auc",
    "average_precision",
    "brier",
    "calibration_applied",
    "raw_brier",
    "calibrated_brier",
)


def select_feature_frame(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    # Keep the stopped-probability unit surface usable with the lighter
    # LightGBM-only dependency set; full training already installs all families.
    from train_gbdt_candidates_v2 import select_feature_frame as select

    return select(frame, family)


@dataclass
class StoppedProbabilityBundle:
    fold_train: dict[tuple[str, str], pd.Series]
    fold_valid: dict[tuple[str, str], pd.Series]
    final_train: dict[str, pd.Series]
    test: dict[str, pd.Series]
    fold_train_prior_fallback: dict[tuple[str, str], pd.Series]
    fold_valid_prior_fallback: dict[tuple[str, str], pd.Series]
    final_train_prior_fallback: dict[str, pd.Series]
    test_prior_fallback: dict[str, pd.Series]
    classifier_metrics: pd.DataFrame
    fit_intervals: list[dict[str, Any]]
    cache_signature: str
    reused: bool = False


def make_classifier() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        metric="binary_logloss",
        n_estimators=500,
        learning_rate=0.035,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=0.05,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


def stopped_software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lightgbm": lgb.__version__,
        "scikit_learn": sklearn.__version__,
    }


def chronological_inner_blocks(
    times: pd.Series | pd.Index | np.ndarray,
    block_count: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return expanding blocks without splitting equal timestamps."""
    if block_count < 1:
        raise ValueError("block_count must be positive")
    normalized = pd.DatetimeIndex(pd.to_datetime(times))
    if normalized.isna().any():
        raise ValueError("chronological blocks require non-null timestamps")
    unique_times = pd.Index(normalized.unique()).sort_values()
    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    for predict_times in np.array_split(unique_times.to_numpy(), block_count):
        if not len(predict_times):
            continue
        predict_start = pd.Timestamp(predict_times[0])
        predict_mask = normalized.isin(pd.DatetimeIndex(predict_times))
        train_mask = normalized < predict_start
        blocks.append((np.flatnonzero(train_mask), np.flatnonzero(predict_mask)))
    return blocks


def _predict_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    values = np.asarray(model.predict_proba(x), dtype=float)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("classifier predict_proba must return two columns")
    return np.clip(values[:, 1], 0.0, 1.0)


def _crossfit_with_fallback(
    x: pd.DataFrame,
    labels: pd.Series,
    times: pd.Series | pd.Index | np.ndarray,
    model_factory: Callable[[], Any],
    block_count: int,
    *,
    interval_context: dict[str, Any] | None = None,
) -> tuple[pd.Series, pd.Series, list[dict[str, Any]]]:
    normalized_times = pd.DatetimeIndex(pd.to_datetime(times))
    if len(x) != len(labels) or len(x) != len(normalized_times):
        raise ValueError("x, labels, and times must have equal lengths")
    probabilities = pd.Series(np.nan, index=x.index, dtype=float)
    fallback = pd.Series(False, index=x.index, dtype=bool)
    intervals: list[dict[str, Any]] = []
    context = dict(interval_context or {})

    for block_number, (train_position, predict_position) in enumerate(
        chronological_inner_blocks(normalized_times, block_count), start=1
    ):
        predict_index = x.index.take(predict_position)
        predict_start = normalized_times.take(predict_position).min()
        eligible_position = train_position[
            labels.iloc[train_position].notna().to_numpy()
        ]
        if not len(eligible_position):
            probabilities.loc[predict_index] = 0.0
            fallback.loc[predict_index] = True
            continue

        train_index = x.index.take(eligible_position)
        y_train = labels.iloc[eligible_position].astype(int)
        train_times = normalized_times.take(eligible_position)
        train_end = train_times.max()
        if not train_end < predict_start:
            raise ValueError("stopped classifier chronology violation")

        if y_train.nunique() < 2:
            probabilities.loc[predict_index] = float(y_train.mean())
            fallback.loc[predict_index] = True
            fit_kind = "single_class_prior"
        else:
            model = model_factory()
            x_fit = x.loc[train_index].copy()
            x_fit.index = train_times
            x_predict = x.loc[predict_index].copy()
            x_predict.index = normalized_times.take(predict_position)
            model.fit(x_fit, y_train.to_numpy())
            probabilities.loc[predict_index] = _predict_probability(model, x_predict)
            fit_kind = "classifier"

        intervals.append(
            {
                **context,
                "block_number": block_number,
                "fit_kind": fit_kind,
                "train_rows": int(len(eligible_position)),
                "predict_rows": int(len(predict_position)),
                "train_start": train_times.min().isoformat(),
                "train_end": train_end.isoformat(),
                "predict_start": predict_start.isoformat(),
                "predict_end": normalized_times.take(predict_position).max().isoformat(),
            }
        )

    if probabilities.isna().any():
        raise ValueError("chronological cross-fit left missing probability rows")
    return probabilities.clip(0.0, 1.0), fallback, intervals


def expanding_crossfit_probability(
    x: pd.DataFrame,
    labels: pd.Series,
    times: pd.Series | pd.Index | np.ndarray,
    model_factory: Callable[[], Any] = make_classifier,
    block_count: int = 3,
) -> pd.Series:
    probabilities, _, _ = _crossfit_with_fallback(
        x, labels, times, model_factory, block_count
    )
    return probabilities


def stopped_classifier_metrics(
    actual: pd.Series | np.ndarray,
    probability: pd.Series | np.ndarray,
) -> dict[str, float | None]:
    y = pd.Series(actual, dtype=float)
    p = pd.Series(probability, dtype=float)
    valid = y.notna() & p.notna()
    y = y.loc[valid].astype(int)
    p = p.loc[valid].clip(0.0, 1.0)
    if y.empty:
        return {"roc_auc": None, "average_precision": None, "brier": None}
    brier = float(brier_score_loss(y, p))
    if y.nunique() < 2:
        return {"roc_auc": None, "average_precision": None, "brier": brier}
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": brier,
    }


def load_stopped_hourly(train_dir: Path) -> pd.DataFrame:
    """Build the V2 stopped label without a future-derived power curve."""
    scada = load_scada_long(train_dir).copy()
    valid = (
        ~scada["sensor_extreme"].fillna(True)
        & scada["wind_speed"].notna()
        & scada["power_norm"].notna()
    )
    scada["stopped_point"] = (
        valid & scada["wind_speed"].ge(4.0) & scada["power_norm"].le(0.03)
    ).astype(float)
    scada["forecast_kst_dtm"] = pd.to_datetime(scada["kst_dtm"]).dt.ceil("h")
    hourly = (
        scada.groupby(["group", "forecast_kst_dtm"], observed=False)
        .agg(
            stopped_or_fault=("stopped_point", "mean"),
            mean_wind_speed=("wind_speed", "mean"),
            scada_generation_kwh=("power_clipped_kwh_10m", "sum"),
        )
        .reset_index()
        .rename(columns={"group": "target"})
    )
    hourly["capacity_kwh"] = hourly["target"].map(CAPACITY_KWH)
    hourly["scada_capacity_factor"] = (
        hourly["scada_generation_kwh"] / hourly["capacity_kwh"]
    )
    hourly["stopped_label"] = (
        hourly["stopped_or_fault"].fillna(0.0).ge(0.45)
        | (
            hourly["mean_wind_speed"].ge(4.0)
            & hourly["scada_capacity_factor"].le(0.03)
        )
    ).astype(int)
    return hourly[["target", "forecast_kst_dtm", "stopped_label"]].sort_values(
        ["target", "forecast_kst_dtm"]
    ).reset_index(drop=True)


def _frame_hash(frame: pd.DataFrame) -> str:
    normalized = frame.copy()
    for column in normalized.columns:
        if pd.api.types.is_datetime64_any_dtype(normalized[column]):
            normalized[column] = normalized[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    hashed = pd.util.hash_pandas_object(normalized, index=True).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fold_payload(folds: list[Any]) -> list[dict[str, str]]:
    fields = ("target", "fold_id", "train_start", "train_end", "valid_start", "valid_end")
    return [
        {field: str(getattr(fold, field)) for field in fields}
        for fold in folds
    ]


def _cache_payload(bundle: Any, scada: pd.DataFrame, folds: list[Any]) -> dict[str, Any]:
    train_times = pd.DataFrame(
        {"forecast_kst_dtm": pd.to_datetime(bundle.base.train_df["forecast_kst_dtm"])}
    )
    test_times = pd.DataFrame(
        {"forecast_kst_dtm": pd.to_datetime(bundle.base.test_df["forecast_kst_dtm"])}
    )
    feature_hashes = {}
    target_availability_hashes = {}
    for target in TARGET_COLS:
        train_features = select_feature_frame(bundle.x_train[target], FEATURE_FAMILY)
        test_features = select_feature_frame(bundle.x_test[target], FEATURE_FAMILY)
        feature_hashes[target] = {
            "columns": canonical_sha256(list(train_features.columns)),
            "train": _frame_hash(train_features),
            "test": _frame_hash(test_features),
        }
        availability = pd.DataFrame(
            {"available": bundle.base.train_df[target].notna().astype(np.uint8)},
            index=bundle.base.train_df.index,
        )
        target_availability_hashes[target] = _frame_hash(availability)
    code_path = Path(__file__)
    code_hash = hashlib.sha256(code_path.read_bytes()).hexdigest()
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "folds": _fold_payload(folds),
        "feature_family": FEATURE_FAMILY,
        "train_time_hash": _frame_hash(train_times),
        "test_time_hash": _frame_hash(test_times),
        "scada_label_hash": _frame_hash(scada),
        "feature_hashes": feature_hashes,
        "target_availability_hashes": target_availability_hashes,
        "training_code_hash": code_hash,
        "random_state": RANDOM_STATE,
        "software_versions": stopped_software_versions(),
    }


def _labels_for_times(scada_target: pd.DataFrame, times: pd.DatetimeIndex) -> pd.Series:
    lookup = scada_target.drop_duplicates("forecast_kst_dtm", keep=False).set_index(
        "forecast_kst_dtm"
    )["stopped_label"]
    return pd.Series(times.map(lookup), index=np.arange(len(times)), dtype=float)


def _fit_then_predict(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    train_times: pd.DatetimeIndex,
    x_predict: pd.DataFrame,
    predict_times: pd.DatetimeIndex,
    *,
    context: dict[str, Any],
) -> tuple[pd.Series, pd.Series, dict[str, Any] | None]:
    if len(predict_times) == 0:
        return (
            pd.Series(dtype=float, index=x_predict.index),
            pd.Series(dtype=bool, index=x_predict.index),
            None,
        )
    predict_start = predict_times.min()
    eligible = y_train.notna().to_numpy() & (train_times < predict_start)
    if not eligible.any():
        return (
            pd.Series(0.0, index=x_predict.index, dtype=float),
            pd.Series(True, index=x_predict.index, dtype=bool),
            None,
        )
    eligible_position = np.flatnonzero(eligible)
    y_fit = y_train.iloc[eligible_position].astype(int)
    fit_times = train_times.take(eligible_position)
    train_end = fit_times.max()
    if not train_end < predict_start:
        raise ValueError("stopped classifier chronology violation")
    if y_fit.nunique() < 2:
        probability = np.full(len(x_predict), float(y_fit.mean()))
        fallback = True
        fit_kind = "single_class_prior"
    else:
        model = make_classifier()
        fit_frame = x_train.iloc[eligible_position].copy()
        fit_frame.index = fit_times
        predict_frame = x_predict.copy()
        predict_frame.index = predict_times
        model.fit(fit_frame, y_fit.to_numpy())
        probability = _predict_probability(model, predict_frame)
        fallback = False
        fit_kind = "classifier"
    interval = {
        **context,
        "fit_kind": fit_kind,
        "train_rows": int(len(eligible_position)),
        "predict_rows": int(len(predict_times)),
        "train_start": fit_times.min().isoformat(),
        "train_end": train_end.isoformat(),
        "predict_start": predict_start.isoformat(),
        "predict_end": predict_times.max().isoformat(),
    }
    return (
        pd.Series(probability, index=x_predict.index, dtype=float).clip(0.0, 1.0),
        pd.Series(fallback, index=x_predict.index, dtype=bool),
        interval,
    )


def _metric_row(
    *,
    target: str,
    fold_id: str,
    partition: str,
    actual: pd.Series,
    probability: pd.Series,
) -> dict[str, Any]:
    metrics = stopped_classifier_metrics(actual, probability)
    return {
        "target": target,
        "fold_id": fold_id,
        "partition": partition,
        **metrics,
        "calibration_applied": False,
        "raw_brier": metrics["brier"],
        "calibrated_brier": None,
    }


def _rows_from_bundle(result: StoppedProbabilityBundle, bundle: Any) -> pd.DataFrame:
    train_times = pd.to_datetime(bundle.base.train_df["forecast_kst_dtm"])
    test_times = pd.to_datetime(bundle.base.test_df["forecast_kst_dtm"])
    rows: list[pd.DataFrame] = []

    def append(
        scope: str,
        target: str,
        fold_id: str,
        partition: str,
        values: pd.Series,
        fallback: pd.Series,
        times: pd.Series,
    ) -> None:
        rows.append(
            pd.DataFrame(
                {
                    "scope": scope,
                    "target": target,
                    "fold_id": fold_id,
                    "partition": partition,
                    "row_index": values.index.astype(int),
                    "forecast_kst_dtm": pd.to_datetime(times.loc[values.index]).to_numpy(),
                    "p_stopped": values.to_numpy(dtype=float),
                    "prior_fallback": fallback.to_numpy(dtype=bool),
                }
            )
        )

    for key, values in result.fold_train.items():
        append("fold", key[0], key[1], "train", values, result.fold_train_prior_fallback[key], train_times)
    for key, values in result.fold_valid.items():
        append("fold", key[0], key[1], "valid", values, result.fold_valid_prior_fallback[key], train_times)
    for target, values in result.final_train.items():
        append("final", target, "final", "train", values, result.final_train_prior_fallback[target], train_times)
    for target, values in result.test.items():
        append("final", target, "final", "test", values, result.test_prior_fallback[target], test_times)
    return pd.concat(rows, ignore_index=True)


def _expected_probability_manifest(bundle: Any, folds: list[Any]) -> pd.DataFrame:
    train = bundle.base.train_df.copy()
    train["forecast_kst_dtm"] = pd.to_datetime(train["forecast_kst_dtm"])
    test_times = pd.to_datetime(bundle.base.test_df["forecast_kst_dtm"])
    rows: list[pd.DataFrame] = []

    def append(
        scope: str,
        target: str,
        fold_id: str,
        partition: str,
        index: pd.Index,
        times: pd.Series,
    ) -> None:
        rows.append(
            pd.DataFrame(
                {
                    "scope": scope,
                    "target": target,
                    "fold_id": fold_id,
                    "partition": partition,
                    "row_index": index.astype(int),
                    "forecast_kst_dtm": pd.to_datetime(times.loc[index]).to_numpy(),
                }
            )
        )

    for fold in folds:
        available = train[fold.target].notna()
        train_mask = (
            available
            & train["forecast_kst_dtm"].ge(fold.train_start)
            & train["forecast_kst_dtm"].lt(fold.train_end)
        )
        valid_mask = (
            available
            & train["forecast_kst_dtm"].ge(fold.valid_start)
            & train["forecast_kst_dtm"].lt(fold.valid_end)
        )
        append(
            "fold", fold.target, fold.fold_id, "train",
            train.index[train_mask], train["forecast_kst_dtm"],
        )
        append(
            "fold", fold.target, fold.fold_id, "valid",
            train.index[valid_mask], train["forecast_kst_dtm"],
        )
    for target in TARGET_COLS:
        final_index = train.index[train[target].notna()]
        append(
            "final", target, "final", "train",
            final_index, train["forecast_kst_dtm"],
        )
        append(
            "final", target, "final", "test",
            bundle.base.test_df.index, test_times,
        )
    return pd.concat(rows, ignore_index=True)


def _cache_rows_are_complete(
    probabilities: pd.DataFrame,
    metrics: pd.DataFrame,
    bundle: Any,
    folds: list[Any],
) -> bool:
    probability_keys = [
        "scope", "target", "fold_id", "partition", "row_index", "forecast_kst_dtm"
    ]
    actual = probabilities.loc[:, probability_keys].copy()
    expected = _expected_probability_manifest(bundle, folds)
    if actual.duplicated(probability_keys[:-1]).any():
        return False
    try:
        actual["row_index"] = actual["row_index"].astype(int)
        actual["forecast_kst_dtm"] = pd.to_datetime(actual["forecast_kst_dtm"])
    except (TypeError, ValueError):
        return False
    for frame in (actual, expected):
        frame.sort_values(probability_keys, inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if not actual.equals(expected):
        return False

    if tuple(metrics.columns) != METRIC_COLUMNS:
        return False
    metric_keys = ["target", "fold_id", "partition"]
    if metrics.duplicated(metric_keys).any():
        return False
    actual_metric_keys = {
        tuple(row)
        for row in metrics.loc[:, metric_keys].astype(str).itertuples(index=False, name=None)
    }
    expected_metric_keys = {
        (str(fold.target), str(fold.fold_id), "valid") for fold in folds
    }
    return actual_metric_keys == expected_metric_keys


def _load_cached_bundle(
    cache_dir: Path,
    signature: str,
    bundle: Any,
    folds: list[Any],
) -> StoppedProbabilityBundle | None:
    config_path = cache_dir / "cache_config.json"
    probabilities_path = cache_dir / "probabilities.csv"
    metrics_path = cache_dir / "stopped_classifier_metrics.csv"
    if not all(path.exists() for path in (config_path, probabilities_path, metrics_path)):
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("cache_signature") != signature:
        return None
    if config.get("probabilities_file_hash") != _file_hash(probabilities_path):
        return None
    if config.get("metrics_file_hash") != _file_hash(metrics_path):
        return None
    probabilities = pd.read_csv(probabilities_path, encoding="utf-8-sig")
    required = {
        "scope", "target", "fold_id", "partition", "row_index",
        "forecast_kst_dtm", "p_stopped", "prior_fallback",
    }
    if not required.issubset(probabilities.columns) or probabilities[list(required - {"p_stopped"})].isna().any().any():
        return None
    if not probabilities["p_stopped"].between(0.0, 1.0).all():
        return None

    metrics = pd.read_csv(metrics_path, encoding="utf-8-sig")
    if not _cache_rows_are_complete(probabilities, metrics, bundle, folds):
        return None

    def dictionaries(scope: str, partition: str, keyed: bool) -> tuple[dict[Any, pd.Series], dict[Any, pd.Series]]:
        part = probabilities[
            probabilities["scope"].eq(scope) & probabilities["partition"].eq(partition)
        ]
        values: dict[Any, pd.Series] = {}
        flags: dict[Any, pd.Series] = {}
        for (target, fold_id), group in part.groupby(["target", "fold_id"], sort=False):
            index = group["row_index"].astype(int)
            key: Any = (target, fold_id) if keyed else target
            values[key] = pd.Series(group["p_stopped"].to_numpy(float), index=index)
            flags[key] = pd.Series(group["prior_fallback"].astype(bool).to_numpy(), index=index)
        return values, flags

    fold_train, fold_train_flags = dictionaries("fold", "train", True)
    fold_valid, fold_valid_flags = dictionaries("fold", "valid", True)
    final_train, final_train_flags = dictionaries("final", "train", False)
    test, test_flags = dictionaries("final", "test", False)
    expected_fold_keys = {(fold.target, fold.fold_id) for fold in folds}
    if set(fold_train) != expected_fold_keys or set(fold_valid) != expected_fold_keys:
        return None
    if set(final_train) != set(TARGET_COLS) or set(test) != set(TARGET_COLS):
        return None
    return StoppedProbabilityBundle(
        fold_train=fold_train,
        fold_valid=fold_valid,
        final_train=final_train,
        test=test,
        fold_train_prior_fallback=fold_train_flags,
        fold_valid_prior_fallback=fold_valid_flags,
        final_train_prior_fallback=final_train_flags,
        test_prior_fallback=test_flags,
        classifier_metrics=metrics,
        fit_intervals=config.get("fit_intervals", []),
        cache_signature=signature,
        reused=True,
    )


def build_stopped_probability_bundle(
    bundle: Any,
    train_dir: Path,
    cache_dir: Path,
) -> StoppedProbabilityBundle:
    scada = load_stopped_hourly(train_dir).copy()
    scada["forecast_kst_dtm"] = pd.to_datetime(scada["forecast_kst_dtm"])
    if scada.duplicated(["target", "forecast_kst_dtm"]).any():
        raise ValueError("duplicate stopped SCADA target/timestamp labels")
    folds = list(rolling_fold_definitions())
    payload = _cache_payload(bundle, scada, folds)
    signature = canonical_sha256(payload)
    cached = _load_cached_bundle(cache_dir, signature, bundle, folds)
    if cached is not None:
        return cached

    labels_frame = bundle.base.train_df.copy()
    labels_frame["forecast_kst_dtm"] = pd.to_datetime(labels_frame["forecast_kst_dtm"])
    train_times_all = pd.DatetimeIndex(labels_frame["forecast_kst_dtm"])
    test_times_all = pd.DatetimeIndex(pd.to_datetime(bundle.base.test_df["forecast_kst_dtm"]))
    fold_train: dict[tuple[str, str], pd.Series] = {}
    fold_valid: dict[tuple[str, str], pd.Series] = {}
    fold_train_flags: dict[tuple[str, str], pd.Series] = {}
    fold_valid_flags: dict[tuple[str, str], pd.Series] = {}
    final_train: dict[str, pd.Series] = {}
    final_train_flags: dict[str, pd.Series] = {}
    test: dict[str, pd.Series] = {}
    test_flags: dict[str, pd.Series] = {}
    intervals: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    for target in TARGET_COLS:
        x_train = select_feature_frame(bundle.x_train[target], FEATURE_FAMILY).reset_index(drop=True)
        x_train.index = labels_frame.index
        x_test = select_feature_frame(bundle.x_test[target], FEATURE_FAMILY).reset_index(drop=True)
        x_test.index = bundle.base.test_df.index
        target_scada = scada[scada["target"].eq(target)].copy()
        stopped_labels = _labels_for_times(target_scada, train_times_all)
        stopped_labels.index = labels_frame.index

        for fold in [item for item in folds if item.target == target]:
            train_mask = (
                labels_frame[target].notna()
                & labels_frame["forecast_kst_dtm"].ge(fold.train_start)
                & labels_frame["forecast_kst_dtm"].lt(fold.train_end)
            )
            valid_mask = (
                labels_frame[target].notna()
                & labels_frame["forecast_kst_dtm"].ge(fold.valid_start)
                & labels_frame["forecast_kst_dtm"].lt(fold.valid_end)
            )
            train_index = labels_frame.index[train_mask]
            valid_index = labels_frame.index[valid_mask]
            key = (target, fold.fold_id)
            train_probability, train_fallback, train_intervals = _crossfit_with_fallback(
                x_train.loc[train_index],
                stopped_labels.loc[train_index],
                train_times_all.take(np.flatnonzero(train_mask.to_numpy())),
                make_classifier,
                3,
                interval_context={"target": target, "fold_id": fold.fold_id, "partition": "train"},
            )
            valid_probability, valid_fallback, valid_interval = _fit_then_predict(
                x_train.loc[train_index],
                stopped_labels.loc[train_index],
                train_times_all.take(np.flatnonzero(train_mask.to_numpy())),
                x_train.loc[valid_index],
                train_times_all.take(np.flatnonzero(valid_mask.to_numpy())),
                context={"target": target, "fold_id": fold.fold_id, "partition": "valid"},
            )
            fold_train[key] = train_probability
            fold_valid[key] = valid_probability
            fold_train_flags[key] = train_fallback
            fold_valid_flags[key] = valid_fallback
            intervals.extend(train_intervals)
            if valid_interval is not None:
                intervals.append(valid_interval)
            metric_rows.append(
                _metric_row(
                    target=target,
                    fold_id=fold.fold_id,
                    partition="valid",
                    actual=stopped_labels.loc[valid_index],
                    probability=valid_probability,
                )
            )

        eligible_target = labels_frame[target].notna()
        final_index = labels_frame.index[eligible_target]
        final_probability, final_fallback, final_intervals = _crossfit_with_fallback(
            x_train.loc[final_index],
            stopped_labels.loc[final_index],
            train_times_all.take(np.flatnonzero(eligible_target.to_numpy())),
            make_classifier,
            3,
            interval_context={"target": target, "fold_id": "final", "partition": "train"},
        )
        test_probability, test_fallback, test_interval = _fit_then_predict(
            x_train.loc[final_index],
            stopped_labels.loc[final_index],
            train_times_all.take(np.flatnonzero(eligible_target.to_numpy())),
            x_test,
            test_times_all,
            context={"target": target, "fold_id": "final", "partition": "test"},
        )
        final_train[target] = final_probability
        final_train_flags[target] = final_fallback
        test[target] = test_probability
        test_flags[target] = test_fallback
        intervals.extend(final_intervals)
        if test_interval is not None:
            intervals.append(test_interval)

    result = StoppedProbabilityBundle(
        fold_train=fold_train,
        fold_valid=fold_valid,
        final_train=final_train,
        test=test,
        fold_train_prior_fallback=fold_train_flags,
        fold_valid_prior_fallback=fold_valid_flags,
        final_train_prior_fallback=final_train_flags,
        test_prior_fallback=test_flags,
        classifier_metrics=pd.DataFrame(metric_rows),
        fit_intervals=intervals,
        cache_signature=signature,
        reused=False,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    probabilities_path = cache_dir / "probabilities.csv"
    metrics_path = cache_dir / "stopped_classifier_metrics.csv"
    _rows_from_bundle(result, bundle).to_csv(
        probabilities_path, index=False, encoding="utf-8-sig"
    )
    result.classifier_metrics.to_csv(
        metrics_path, index=False, encoding="utf-8-sig"
    )
    config = {
        **payload,
        "cache_signature": signature,
        "calibration_applied": False,
        "calibration_policy": "disabled unless chronological inner validation lowers Brier",
        "fit_intervals": intervals,
        "probabilities_file_hash": _file_hash(probabilities_path),
        "metrics_file_hash": _file_hash(metrics_path),
    }
    (cache_dir / "cache_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


__all__ = [
    "StoppedProbabilityBundle",
    "build_stopped_probability_bundle",
    "chronological_inner_blocks",
    "expanding_crossfit_probability",
    "load_stopped_hourly",
    "stopped_software_versions",
    "stopped_classifier_metrics",
]

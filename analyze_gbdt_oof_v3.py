from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation_gbdt_v3 import (
    CAPACITY_KWH,
    FOLD_SCHEMA_VERSION,
    fold_schema_fingerprint,
    official_group_metrics,
    oof_key_fingerprint,
)


FROZEN_OOF_ROWS = 48_265
FROZEN_OOF_KEY_FINGERPRINT = "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
FROZEN_FOLD_SCHEMA_FINGERPRINT = "62acf769342a531958e093fe9aa7a734e1b5d29e61827a1f10eca3f1ddfbe61d"
OOF_KEY_COLUMNS = ("target", "fold_id", "forecast_kst_dtm")
OOF_REQUIRED_COLUMNS = (*OOF_KEY_COLUMNS, "actual", "prediction")
ACTUAL_CF_BINS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01)
ACTUAL_CF_LABELS = ("<0.1", "0.1-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.01")
GFS_WIND_BINS = (-np.inf, 3.0, 5.0, 10.0, 18.0, np.inf)
GFS_WIND_LABELS = ("<3", "3-5", "5-10", "10-18", ">=18")
WEATHER_COLUMNS = (
    "forecast_kst_dtm",
    "gfs_ws100_mean",
    "ldaps_ws50_mean",
    "forecast_disagreement_index",
)


@dataclass(frozen=True)
class CandidateArtifact:
    candidate: str
    family: str
    role: str = "base"
    expected_oof_rows: int = FROZEN_OOF_ROWS
    expected_oof_key_fingerprint: str = FROZEN_OOF_KEY_FINGERPRINT
    config_fingerprint_field: str | None = "oof_key_fingerprint"
    require_frozen_config: bool = True
    directory: str | None = None
    config_file: str = "candidate_config.json"
    oof_file: str = "oof_predictions.csv"

    @property
    def model_dir(self) -> str:
        return self.directory or f"{self.candidate}_models"


def candidate_registry() -> tuple[CandidateArtifact, ...]:
    return (
        CandidateArtifact(
            "cat_group3_target_composed_v3",
            "catboost",
            "base",
            config_fingerprint_field="full_oof_key_fingerprint",
        ),
        CandidateArtifact(
            "xgb_group3_target_composed_v3",
            "xgboost",
            "base",
            config_fingerprint_field="full_oof_key_fingerprint",
        ),
        CandidateArtifact(
            "lgb_group3_target_composed_v3",
            "lightgbm",
            "base",
            config_fingerprint_field="full_oof_key_fingerprint",
        ),
        CandidateArtifact("lgb_spatial_l1_mixed_a225_b025_v3", "lightgbm", "base"),
        CandidateArtifact(
            "lgb_highwind_l1_v2",
            "lightgbm",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
        CandidateArtifact(
            "lgb_disagreement_l1_v2",
            "lightgbm",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
        CandidateArtifact(
            "xgb_highwind_abs_v2",
            "xgboost",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
        CandidateArtifact(
            "xgb_disagreement_abs_v2",
            "xgboost",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
    )


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _assert_finite_json(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"non-finite JSON constant at {path}")
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{index}]")


def _read_strict_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except OSError as exc:
        raise FileNotFoundError(f"Missing candidate config: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid candidate config JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Candidate config must be a JSON object: {path}")
    _assert_finite_json(payload)
    return payload


def _identity_values(config: Mapping[str, Any], key: str) -> list[Any]:
    values = []
    if key in config:
        values.append(config[key])
    nested = config.get("candidate")
    if isinstance(nested, Mapping) and key in nested:
        values.append(nested[key])
    return values


def _validate_config(config: Mapping[str, Any], artifact: CandidateArtifact) -> None:
    run_values = _identity_values(config, "run_id")
    if not run_values or any(value != artifact.candidate for value in run_values):
        raise ValueError(f"{artifact.candidate}: run identity mismatch")
    family_values = _identity_values(config, "family")
    if not family_values or any(value != artifact.family for value in family_values):
        raise ValueError(f"{artifact.candidate}: family identity mismatch")

    if artifact.require_frozen_config or "fold_schema_version" in config:
        if config.get("fold_schema_version") != FOLD_SCHEMA_VERSION:
            raise ValueError(f"{artifact.candidate}: fold schema version mismatch")
    if artifact.require_frozen_config or "fold_schema_fingerprint" in config:
        if config.get("fold_schema_fingerprint") != FROZEN_FOLD_SCHEMA_FINGERPRINT:
            raise ValueError(f"{artifact.candidate}: fold schema fingerprint mismatch")

    fingerprint_fields = {"oof_key_fingerprint", "full_oof_key_fingerprint"}
    configured_fields = fingerprint_fields.intersection(config)
    if artifact.config_fingerprint_field is not None:
        configured_fields.add(artifact.config_fingerprint_field)
    for field in sorted(configured_fields):
        if config.get(field) != artifact.expected_oof_key_fingerprint:
            raise ValueError(f"{artifact.candidate}: configured OOF fingerprint mismatch")


def _read_oof(path: Path, artifact: CandidateArtifact) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing candidate OOF predictions: {path}") from exc
    missing = [column for column in OOF_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{artifact.candidate}: missing OOF columns {missing}")

    frame = frame.copy()
    try:
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{artifact.candidate}: invalid OOF timestamps") from exc
    if frame[list(OOF_KEY_COLUMNS)].isna().any().any():
        raise ValueError(f"{artifact.candidate}: OOF keys contain null values")
    if frame.duplicated(list(OOF_KEY_COLUMNS)).any():
        raise ValueError(f"{artifact.candidate}: duplicate OOF keys")

    if len(frame) != artifact.expected_oof_rows:
        raise ValueError(
            f"{artifact.candidate}: OOF key fingerprint mismatch "
            f"(expected {artifact.expected_oof_rows} rows, found {len(frame)})"
        )
    unknown_targets = sorted(set(frame["target"].astype(str)).difference(CAPACITY_KWH))
    if unknown_targets:
        raise ValueError(f"{artifact.candidate}: unknown OOF targets {unknown_targets}")
    for column in ("actual", "prediction"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(frame["actual"].to_numpy(dtype=float)).all():
        raise ValueError(f"{artifact.candidate}: OOF requires finite actual values")
    if not np.isfinite(frame["prediction"].to_numpy(dtype=float)).all():
        raise ValueError(f"{artifact.candidate}: OOF requires finite predictions")

    capacities = frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    predictions = frame["prediction"].to_numpy(dtype=float)
    if ((predictions < 0.0) | (predictions > capacities)).any():
        raise ValueError(f"{artifact.candidate}: predictions outside capacity bounds")

    frame = frame.sort_values(list(OOF_KEY_COLUMNS)).reset_index(drop=True)
    actual_fingerprint = oof_key_fingerprint(frame)
    if actual_fingerprint != artifact.expected_oof_key_fingerprint:
        raise ValueError(
            f"{artifact.candidate}: OOF key fingerprint mismatch "
            f"(expected {artifact.expected_oof_key_fingerprint}, found {actual_fingerprint})"
        )
    return frame


def load_aligned_oof(
    registry: Sequence[CandidateArtifact],
    data_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    artifacts = tuple(registry)
    candidate_names = [artifact.candidate for artifact in artifacts]
    if len(candidate_names) != len(set(candidate_names)):
        raise ValueError("Candidate registry contains duplicate candidate identities")

    root = Path(data_dir)
    aligned: dict[str, pd.DataFrame] = {}
    reference_keys: pd.DataFrame | None = None
    reference_actual: np.ndarray | None = None
    reference_candidate: str | None = None
    for artifact in artifacts:
        model_dir = root / artifact.model_dir
        config = _read_strict_json(model_dir / artifact.config_file)
        _validate_config(config, artifact)
        frame = _read_oof(model_dir / artifact.oof_file, artifact)

        keys = frame.loc[:, list(OOF_KEY_COLUMNS)]
        actual = frame["actual"].to_numpy(dtype=float)
        if reference_keys is None:
            reference_keys = keys
            reference_actual = actual
            reference_candidate = artifact.candidate
        else:
            if not keys.equals(reference_keys):
                raise ValueError(f"{artifact.candidate}: OOF keys do not align with {reference_candidate}")
            if not np.array_equal(actual, reference_actual):
                raise ValueError(f"{artifact.candidate}: actual values do not match {reference_candidate}")

        capacities = frame["target"].map(CAPACITY_KWH).astype(float)
        frame["candidate"] = artifact.candidate
        frame["family"] = artifact.family
        frame["residual"] = frame["prediction"] - frame["actual"]
        frame["abs_error"] = frame["residual"].abs()
        frame["error_rate"] = frame["abs_error"] / capacities
        frame["is_official_eval"] = frame["actual"] >= capacities * 0.10
        aligned[artifact.candidate] = frame
    return aligned


def candidate_fold_scores(aligned: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candidate in sorted(aligned):
        frame = aligned[candidate]
        families = frame["family"].drop_duplicates().tolist()
        if len(families) != 1:
            raise ValueError(f"{candidate}: aligned OOF must contain exactly one family")
        family = str(families[0])
        for (target, fold_id), part in frame.groupby(["target", "fold_id"], sort=True):
            metrics = official_group_metrics(
                str(target),
                part["actual"].to_numpy(dtype=float),
                part["prediction"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "candidate": candidate,
                    "family": family,
                    "target": str(target),
                    "fold_id": str(fold_id),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def robust_score(values: Iterable[float]) -> float:
    scores = np.asarray(list(values), dtype=float)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Robust score requires finite fold scores")
    return float(scores.mean() - 0.3 * scores.std(ddof=0))


def _reference_aligned(aligned: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    if not aligned:
        raise ValueError("Aligned OOF mapping must not be empty")
    first_name = next(iter(aligned))
    reference = aligned[first_name].reset_index(drop=True).copy()
    missing = [column for column in OOF_REQUIRED_COLUMNS if column not in reference]
    if missing:
        raise ValueError(f"{first_name}: missing aligned OOF columns {missing}")
    reference["forecast_kst_dtm"] = pd.to_datetime(reference["forecast_kst_dtm"], errors="raise")
    reference_keys = reference.loc[:, list(OOF_KEY_COLUMNS)]
    reference_actual = reference["actual"].to_numpy(dtype=float)
    for candidate, raw_frame in aligned.items():
        frame = raw_frame.reset_index(drop=True).copy()
        candidate_missing = [column for column in OOF_REQUIRED_COLUMNS if column not in frame]
        if candidate_missing:
            raise ValueError(f"{candidate}: missing aligned OOF columns {candidate_missing}")
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
        if not frame.loc[:, list(OOF_KEY_COLUMNS)].equals(reference_keys):
            raise ValueError(f"{candidate}: diagnostic OOF keys are not aligned")
        if not np.array_equal(frame["actual"].to_numpy(dtype=float), reference_actual):
            raise ValueError(f"{candidate}: diagnostic actual values are not aligned")
    return reference


def _aligned_frame(aligned: Mapping[str, pd.DataFrame], candidate: str) -> pd.DataFrame:
    frame = aligned[candidate].reset_index(drop=True).copy()
    frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
    capacities = frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    actual = frame["actual"].to_numpy(dtype=float)
    prediction = frame["prediction"].to_numpy(dtype=float)
    frame["candidate"] = candidate
    if "family" not in frame:
        frame["family"] = candidate
    frame["residual"] = prediction - actual
    frame["abs_error"] = np.abs(frame["residual"].to_numpy(dtype=float))
    frame["error_rate"] = frame["abs_error"].to_numpy(dtype=float) / capacities
    frame["is_official_eval"] = actual >= capacities * 0.10
    return frame


def _prediction_matrix(aligned: Mapping[str, pd.DataFrame]) -> tuple[list[str], np.ndarray]:
    _reference_aligned(aligned)
    candidates = sorted(aligned)
    matrix = np.column_stack(
        [_aligned_frame(aligned, candidate)["prediction"].to_numpy(dtype=float) for candidate in candidates]
    )
    return candidates, matrix


def _weather_aligned(reference: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in WEATHER_COLUMNS if column not in weather]
    if missing:
        raise ValueError(f"Weather evidence is missing columns {missing}")
    normalized = weather.loc[:, list(WEATHER_COLUMNS)].copy()
    normalized["forecast_kst_dtm"] = pd.to_datetime(normalized["forecast_kst_dtm"], errors="raise")
    if normalized["forecast_kst_dtm"].duplicated().any():
        raise ValueError("Weather evidence must contain one row per timestamp")
    merged = reference.loc[:, ["forecast_kst_dtm"]].merge(
        normalized,
        on="forecast_kst_dtm",
        how="left",
        sort=False,
        validate="many_to_one",
    )
    value_columns = list(WEATHER_COLUMNS[1:])
    for column in value_columns:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    if not np.isfinite(merged[value_columns].to_numpy(dtype=float)).all():
        raise ValueError("Weather evidence must align to every OOF row with finite values")
    return merged


def _duplicate_safe_quantiles(values: pd.Series, quantiles: int) -> pd.Series:
    result = pd.Series(index=values.index, dtype=object)
    valid = values.notna()
    count = int(valid.sum())
    if count == 0:
        return result
    bins = min(quantiles, count)
    ranks = values.loc[valid].rank(method="first")
    labels = [f"Q{index}" for index in range(1, bins + 1)]
    result.loc[valid] = pd.qcut(ranks, q=bins, labels=labels).astype(str)
    return result


def _top_decile(values: pd.Series) -> pd.Series:
    mask = pd.Series(False, index=values.index)
    valid = values.notna()
    if valid.any():
        mask.loc[valid] = values.loc[valid].rank(method="first", pct=True).gt(0.90)
    return mask


def _safe_correlation(left: np.ndarray, right: np.ndarray, *, method: str) -> float:
    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    if left_values.size < 2:
        return 0.0
    if method == "spearman":
        left_values = pd.Series(left_values).rank(method="average").to_numpy(dtype=float)
        right_values = pd.Series(right_values).rank(method="average").to_numpy(dtype=float)
    left_std = float(left_values.std(ddof=0))
    right_std = float(right_values.std(ddof=0))
    if left_std == 0.0 and right_std == 0.0:
        return 1.0 if np.array_equal(left_values, right_values) else 0.0
    if left_std == 0.0 or right_std == 0.0:
        return 0.0
    return float(np.corrcoef(left_values, right_values)[0, 1])


def _official_fold_scores(
    frame: pd.DataFrame,
    prediction: np.ndarray,
) -> list[float]:
    scores: list[float] = []
    working = frame.loc[:, ["target", "fold_id", "actual"]].copy()
    working["prediction"] = np.asarray(prediction, dtype=float)
    for (target, _fold_id), part in working.groupby(["target", "fold_id"], sort=True):
        metrics = official_group_metrics(
            str(target),
            part["actual"].to_numpy(dtype=float),
            part["prediction"].to_numpy(dtype=float),
        )
        score = metrics["official_score"]
        if score is not None:
            scores.append(float(score))
    return scores


def _robust_official_score(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    scores = _official_fold_scores(frame, prediction)
    if not scores:
        raise ValueError("Diagnostic score requires at least one official-evaluation row")
    return robust_score(scores)


def official_top_errors(aligned: Mapping[str, pd.DataFrame], top_n: int = 20) -> pd.DataFrame:
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    _reference_aligned(aligned)
    rows: list[pd.DataFrame] = []
    for candidate in sorted(aligned):
        frame = _aligned_frame(aligned, candidate)
        for target, target_frame in frame.groupby("target", sort=True):
            for scope, eligible in (
                ("official", target_frame["is_official_eval"]),
                ("all", pd.Series(True, index=target_frame.index)),
            ):
                ranked = target_frame.loc[eligible].sort_values(
                    ["abs_error", "forecast_kst_dtm", "fold_id"],
                    ascending=[False, True, True],
                    kind="mergesort",
                )
                ranked = ranked.head(top_n).copy()
                ranked.insert(0, "scope", scope)
                ranked.insert(1, "rank", np.arange(1, len(ranked) + 1, dtype=int))
                ranked["target"] = str(target)
                rows.append(ranked)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def ficr_segment_summary(
    aligned: Mapping[str, pd.DataFrame],
    weather: pd.DataFrame | None = None,
) -> pd.DataFrame:
    reference = _reference_aligned(aligned)
    weather_values = _weather_aligned(reference, weather) if weather is not None else None
    rows: list[dict[str, Any]] = []
    class_order = ("failure", "not_scored", "success_3", "success_4")
    for candidate in sorted(aligned):
        frame = _aligned_frame(aligned, candidate)
        capacities = frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
        abs_error = frame["abs_error"].to_numpy(dtype=float)
        official = frame["is_official_eval"].to_numpy(dtype=bool)
        frame["ficr_class"] = np.select(
            [
                ~official,
                abs_error <= capacities * 0.06,
                abs_error <= capacities * 0.08,
            ],
            ["not_scored", "success_4", "success_3"],
            default="failure",
        )
        frame["actual_cf"] = frame["actual"].to_numpy(dtype=float) / capacities
        frame["prediction_cf"] = frame["prediction"].to_numpy(dtype=float) / capacities
        frame["month"] = frame["forecast_kst_dtm"].dt.month
        frame["hour"] = frame["forecast_kst_dtm"].dt.hour
        if weather_values is not None:
            for column in WEATHER_COLUMNS[1:]:
                frame[column] = weather_values[column].to_numpy(dtype=float)
        for (target, ficr_class), part in frame.groupby(["target", "ficr_class"], sort=True):
            row: dict[str, Any] = {
                "candidate": candidate,
                "family": str(part["family"].iloc[0]),
                "target": str(target),
                "ficr_class": str(ficr_class),
                "rows": int(len(part)),
                "actual_cf_mean": float(part["actual_cf"].mean()),
                "prediction_cf_mean": float(part["prediction_cf"].mean()),
                "months": ",".join(str(value) for value in sorted(part["month"].unique())),
                "hours": ",".join(str(value) for value in sorted(part["hour"].unique())),
            }
            if weather_values is not None:
                row.update(
                    {
                        "gfs_ws100_mean": float(part["gfs_ws100_mean"].mean()),
                        "ldaps_ws50_mean": float(part["ldaps_ws50_mean"].mean()),
                        "forecast_disagreement_mean": float(part["forecast_disagreement_index"].mean()),
                    }
                )
            rows.append(row)
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["_class_order"] = result["ficr_class"].map({value: index for index, value in enumerate(class_order)})
    return result.sort_values(["candidate", "target", "_class_order"], kind="mergesort").drop(
        columns="_class_order"
    ).reset_index(drop=True)


def _pair_evidence_frame(aligned: Mapping[str, pd.DataFrame], weather: pd.DataFrame) -> pd.DataFrame:
    reference = _reference_aligned(aligned)
    evidence = reference.loc[:, list(OOF_KEY_COLUMNS) + ["actual"]].copy()
    capacities = evidence["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    evidence["is_official_eval"] = evidence["actual"].to_numpy(dtype=float) >= capacities * 0.10
    evidence["month"] = evidence["forecast_kst_dtm"].dt.month.astype(int)
    evidence["hour"] = evidence["forecast_kst_dtm"].dt.hour.astype(int)
    evidence["actual_cf_bin"] = pd.cut(
        evidence["actual"].to_numpy(dtype=float) / capacities,
        bins=ACTUAL_CF_BINS,
        labels=ACTUAL_CF_LABELS,
        include_lowest=True,
        right=False,
    ).astype(str)
    weather_values = _weather_aligned(reference, weather)
    evidence["gfs_wind_bin"] = pd.cut(
        weather_values["gfs_ws100_mean"],
        bins=GFS_WIND_BINS,
        labels=GFS_WIND_LABELS,
        include_lowest=True,
        right=False,
    ).astype(str)
    evidence["disagreement_quintile"] = _duplicate_safe_quantiles(
        weather_values["forecast_disagreement_index"], 5
    )
    return evidence


def pair_win_loss(aligned: Mapping[str, pd.DataFrame], weather: pd.DataFrame) -> pd.DataFrame:
    evidence = _pair_evidence_frame(aligned, weather)
    dimensions = (
        "target",
        "month",
        "hour",
        "actual_cf_bin",
        "gfs_wind_bin",
        "disagreement_quintile",
    )
    rows: list[dict[str, Any]] = []
    for candidate_a, candidate_b in combinations(sorted(aligned), 2):
        abs_error_a = _aligned_frame(aligned, candidate_a)["abs_error"].to_numpy(dtype=float)
        abs_error_b = _aligned_frame(aligned, candidate_b)["abs_error"].to_numpy(dtype=float)
        pair = evidence.copy()
        pair["delta_abs_error"] = abs_error_a - abs_error_b
        pair = pair[pair["is_official_eval"]].copy()
        pair["_fold_label"] = _fold_labels(pair)
        for dimension in dimensions:
            for fold_scope, fold_part in [("__all__", pair), *list(pair.groupby("_fold_label", sort=True))]:
                for segment, part in fold_part.groupby(dimension, sort=True, observed=True):
                    delta = part["delta_abs_error"].to_numpy(dtype=float)
                    rows.append(
                        {
                            "candidate_a": candidate_a,
                            "candidate_b": candidate_b,
                            "fold_id": str(fold_scope),
                            "dimension": dimension,
                            "segment": str(segment),
                            "rows": int(len(part)),
                            "candidate_a_wins": int((delta < 0.0).sum()),
                            "candidate_b_wins": int((delta > 0.0).sum()),
                            "ties": int((delta == 0.0).sum()),
                            "candidate_a_win_rate": float(np.mean(delta < 0.0)),
                            "candidate_b_win_rate": float(np.mean(delta > 0.0)),
                            "mean_delta_abs_error": float(delta.mean()),
                            "median_delta_abs_error": float(np.median(delta)),
                        }
                    )
    return pd.DataFrame(rows).sort_values(
        ["candidate_a", "candidate_b", "dimension", "fold_id", "segment"], kind="mergesort"
    ).reset_index(drop=True)


def _pair_scope_rows(reference: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    scopes: list[tuple[str, pd.Series]] = [("__overall__", pd.Series(True, index=reference.index))]
    for target in sorted(reference["target"].astype(str).unique()):
        scopes.append((target, reference["target"].astype(str).eq(target)))
    return scopes


def pair_diagnostics(aligned: Mapping[str, pd.DataFrame], grid_step: float = 0.05) -> pd.DataFrame:
    if grid_step <= 0.0 or grid_step > 1.0 or not np.isclose(round(1.0 / grid_step) * grid_step, 1.0):
        raise ValueError("grid_step must divide one exactly")
    reference = _reference_aligned(aligned)
    predictions = {
        candidate: _aligned_frame(aligned, candidate)["prediction"].to_numpy(dtype=float)
        for candidate in sorted(aligned)
    }
    actual = reference["actual"].to_numpy(dtype=float)
    capacities = reference["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    official = actual >= capacities * 0.10
    grid = np.linspace(0.0, 1.0, int(round(1.0 / grid_step)) + 1)
    rows: list[dict[str, Any]] = []
    for candidate_a, candidate_b in combinations(sorted(aligned), 2):
        prediction_a = predictions[candidate_a]
        prediction_b = predictions[candidate_b]
        residual_a = prediction_a - actual
        residual_b = prediction_b - actual
        for target, scope_mask in _pair_scope_rows(reference):
            mask = scope_mask.to_numpy(dtype=bool)
            correlation_mask = mask & official
            scoped_frame = reference.loc[mask].reset_index(drop=True)
            scoped_a = prediction_a[mask]
            scoped_b = prediction_b[mask]
            score_a = _robust_official_score(scoped_frame, scoped_a)
            score_b = _robust_official_score(scoped_frame, scoped_b)
            grid_scores: list[tuple[float, float]] = []
            for weight_a in grid:
                blend = weight_a * scoped_a + (1.0 - weight_a) * scoped_b
                grid_scores.append((float(weight_a), _robust_official_score(scoped_frame, blend)))
            best_weight_a, best_pair_score = sorted(grid_scores, key=lambda item: (-item[1], item[0]))[0]
            best_atomic_score = max(score_a, score_b)
            best_atomic_candidate = candidate_a if score_a >= score_b else candidate_b
            rows.append(
                {
                    "target": target,
                    "candidate_a": candidate_a,
                    "candidate_b": candidate_b,
                    "official_rows": int(correlation_mask.sum()),
                    "prediction_pearson": _safe_correlation(
                        prediction_a[correlation_mask], prediction_b[correlation_mask], method="pearson"
                    ),
                    "residual_pearson": _safe_correlation(
                        residual_a[correlation_mask], residual_b[correlation_mask], method="pearson"
                    ),
                    "residual_spearman": _safe_correlation(
                        residual_a[correlation_mask], residual_b[correlation_mask], method="spearman"
                    ),
                    "score_a": score_a,
                    "score_b": score_b,
                    "best_atomic_candidate": best_atomic_candidate,
                    "best_atomic_score": best_atomic_score,
                    "best_weight_a": best_weight_a,
                    "best_weight_b": float(1.0 - best_weight_a),
                    "best_pair_score": best_pair_score,
                    "pair_gain": float(best_pair_score - best_atomic_score),
                    "grid_step": float(grid_step),
                }
            )
    return pd.DataFrame(rows).sort_values(["candidate_a", "candidate_b", "target"], kind="mergesort").reset_index(
        drop=True
    )


def _oracle_row(
    reference: pd.DataFrame,
    predictions: Mapping[str, np.ndarray],
    row_mask: np.ndarray,
    candidate_names: Sequence[str],
    *,
    scope: str,
    segment: str,
    family: str,
) -> dict[str, Any]:
    scoped_frame = reference.loc[row_mask].reset_index(drop=True)
    scoped_actual = scoped_frame["actual"].to_numpy(dtype=float)
    matrix = np.column_stack([predictions[candidate][row_mask] for candidate in candidate_names])
    closest = np.abs(matrix - scoped_actual[:, None]).argmin(axis=1)
    oracle_prediction = matrix[np.arange(len(scoped_actual)), closest]
    oracle_score = _robust_official_score(scoped_frame, oracle_prediction)
    atomic_scores = {
        candidate: _robust_official_score(scoped_frame, predictions[candidate][row_mask])
        for candidate in candidate_names
    }
    best_candidate, best_score = sorted(atomic_scores.items(), key=lambda item: (-item[1], item[0]))[0]
    capacities = scoped_frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    official_rows = int((scoped_actual >= capacities * 0.10).sum())
    return {
        "scope": scope,
        "segment": segment,
        "family": family,
        "rows": int(len(scoped_frame)),
        "official_rows": official_rows,
        "candidate_count": int(len(candidate_names)),
        "oracle_score": oracle_score,
        "best_single_candidate": best_candidate,
        "best_single_score": best_score,
        "oracle_gain": float(oracle_score - best_score),
    }


def oracle_summary(aligned: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    reference = _reference_aligned(aligned)
    candidates = sorted(aligned)
    predictions = {
        candidate: _aligned_frame(aligned, candidate)["prediction"].to_numpy(dtype=float) for candidate in candidates
    }
    families = {
        candidate: str(_aligned_frame(aligned, candidate)["family"].iloc[0]) for candidate in candidates
    }
    all_rows = np.ones(len(reference), dtype=bool)
    rows = [
        _oracle_row(
            reference,
            predictions,
            all_rows,
            candidates,
            scope="overall",
            segment="__overall__",
            family="__all__",
        )
    ]
    for target in sorted(reference["target"].astype(str).unique()):
        mask = reference["target"].astype(str).eq(target).to_numpy(dtype=bool)
        rows.append(
            _oracle_row(
                reference,
                predictions,
                mask,
                candidates,
                scope="target",
                segment=target,
                family="__all__",
            )
        )
    months = reference["forecast_kst_dtm"].dt.month
    for month in sorted(months.unique()):
        mask = months.eq(month).to_numpy(dtype=bool)
        rows.append(
            _oracle_row(
                reference,
                predictions,
                mask,
                candidates,
                scope="month",
                segment=str(int(month)),
                family="__all__",
            )
        )
    for family in sorted(set(families.values())):
        family_candidates = [candidate for candidate in candidates if families[candidate] == family]
        rows.append(
            _oracle_row(
                reference,
                predictions,
                all_rows,
                family_candidates,
                scope="family",
                segment=family,
                family=family,
            )
        )
    return pd.DataFrame(rows)


def spread_diagnostics(aligned: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    reference = _reference_aligned(aligned)
    candidates, matrix = _prediction_matrix(aligned)
    family_by_candidate = {
        candidate: str(_aligned_frame(aligned, candidate)["family"].iloc[0]) for candidate in candidates
    }
    family_means = []
    for family in sorted(set(family_by_candidate.values())):
        indexes = [index for index, candidate in enumerate(candidates) if family_by_candidate[candidate] == family]
        family_means.append(matrix[:, indexes].mean(axis=1))
    family_matrix = np.column_stack(family_means)
    spread_values = {
        "pred_std": matrix.std(axis=1, ddof=0),
        "pred_range": matrix.max(axis=1) - matrix.min(axis=1),
        "family_mean_spread": family_matrix.max(axis=1) - family_matrix.min(axis=1),
    }
    actual = reference["actual"].to_numpy(dtype=float)
    capacities = reference["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    consensus_abs_error = np.abs(matrix.mean(axis=1) - actual)
    ficr_failure = (consensus_abs_error > capacities * 0.08).astype(float)
    official = actual >= capacities * 0.10
    rows: list[dict[str, Any]] = []
    scopes = [("__overall__", np.ones(len(reference), dtype=bool))]
    scopes.extend(
        (
            target,
            reference["target"].astype(str).eq(target).to_numpy(dtype=bool),
        )
        for target in sorted(reference["target"].astype(str).unique())
    )
    for target, scope_mask in scopes:
        mask = scope_mask & official
        for metric, raw_values in spread_values.items():
            values = raw_values[mask]
            errors = consensus_abs_error[mask]
            failures = ficr_failure[mask]
            top = _top_decile(pd.Series(values)).to_numpy(dtype=bool)
            mean_error = float(errors.mean()) if len(errors) else 0.0
            top_error = float(errors[top].mean()) if top.any() else 0.0
            rows.append(
                {
                    "target": target,
                    "spread_metric": metric,
                    "official_rows": int(mask.sum()),
                    "abs_error_spearman": _safe_correlation(values, errors, method="spearman"),
                    "ficr_failure_spearman": _safe_correlation(values, failures, method="spearman"),
                    "top_decile_rows": int(top.sum()),
                    "mean_abs_error": mean_error,
                    "top_decile_abs_error": top_error,
                    "top_decile_error_lift": float(top_error / mean_error) if mean_error > 0.0 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def condition_masks(
    aligned: Mapping[str, pd.DataFrame],
    weather: pd.DataFrame,
) -> dict[str, pd.Series]:
    reference = _reference_aligned(aligned)
    weather_values = _weather_aligned(reference, weather)
    _candidates, matrix = _prediction_matrix(aligned)
    capacities = reference["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    normalized_spread = (matrix / capacities[:, None]).max(axis=1) - (matrix / capacities[:, None]).min(axis=1)
    group3 = reference["target"].astype(str).eq("kpx_group_3")

    disagreement_top = pd.Series(False, index=reference.index)
    disagreement_top.loc[group3] = _top_decile(
        weather_values.loc[group3, "forecast_disagreement_index"]
    ).to_numpy(dtype=bool)
    spread_top = pd.Series(False, index=reference.index)
    spread_series = pd.Series(normalized_spread, index=reference.index)
    for _target, indexes in reference.groupby("target", sort=True).groups.items():
        spread_top.loc[indexes] = _top_decile(spread_series.loc[indexes]).to_numpy(dtype=bool)

    return {
        "group3_disagreement_top_decile": disagreement_top.astype(bool),
        "group3_low_wind_5": (
            group3
            & weather_values["gfs_ws100_mean"].le(5.0)
            & weather_values["ldaps_ws50_mean"].le(5.0)
        ).astype(bool),
        "high_wind_risk_18": (
            weather_values["gfs_ws100_mean"].ge(18.0) | weather_values["ldaps_ws50_mean"].ge(18.0)
        ).astype(bool),
        "prediction_spread_top_decile": spread_top.astype(bool),
    }


def _fold_labels(frame: pd.DataFrame) -> pd.Series:
    duplicated_fold_targets = frame.groupby("fold_id")["target"].nunique().gt(1)
    needs_target = frame["fold_id"].map(duplicated_fold_targets).fillna(False)
    labels = frame["fold_id"].astype(str).copy()
    labels.loc[needs_target] = (
        frame.loc[needs_target, "target"].astype(str) + "/" + frame.loc[needs_target, "fold_id"].astype(str)
    )
    return labels


def conditional_expert_gate(
    aligned: Mapping[str, pd.DataFrame],
    masks: Mapping[str, pd.Series],
    *,
    oracle_gain: float,
    min_win_rate: float = 0.55,
    min_folds: int = 2,
    min_rows: int = 200,
) -> pd.DataFrame:
    reference = _reference_aligned(aligned)
    candidates = sorted(aligned)
    abs_errors = {
        candidate: _aligned_frame(aligned, candidate)["abs_error"].to_numpy(dtype=float)
        for candidate in candidates
    }
    capacities = reference["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    official = reference["actual"].to_numpy(dtype=float) >= capacities * 0.10
    fold_labels = _fold_labels(reference)
    rows: list[dict[str, Any]] = []
    for condition, raw_mask in masks.items():
        if len(raw_mask) != len(reference):
            raise ValueError(f"Condition {condition} does not align to OOF rows")
        if isinstance(raw_mask, pd.Series) and not raw_mask.index.equals(reference.index):
            raise ValueError(f"Condition {condition} does not align to OOF rows")
        condition_mask = pd.Series(np.asarray(raw_mask), index=reference.index).fillna(False).to_numpy(dtype=bool)
        eligible_rows = condition_mask & official
        for candidate_a, candidate_b in combinations(candidates, 2):
            for winner, loser in ((candidate_a, candidate_b), (candidate_b, candidate_a)):
                fold_rates: dict[str, float] = {}
                fold_rows: dict[str, int] = {}
                for fold_label in sorted(fold_labels[eligible_rows].unique()):
                    fold_mask = eligible_rows & fold_labels.eq(fold_label).to_numpy(dtype=bool)
                    count = int(fold_mask.sum())
                    fold_rows[str(fold_label)] = count
                    fold_rates[str(fold_label)] = float(
                        np.mean(abs_errors[winner][fold_mask] < abs_errors[loser][fold_mask])
                    )
                support_labels = [
                    label for label, rate in fold_rates.items() if rate >= min_win_rate and fold_rows[label] >= min_rows
                ]
                all_rows_sufficient = bool(fold_rows) and all(count >= min_rows for count in fold_rows.values())
                eligible = bool(
                    oracle_gain >= 0.005
                    and len(support_labels) >= min_folds
                    and all_rows_sufficient
                )
                if oracle_gain < 0.005:
                    reason = "oracle gain below 0.005"
                elif not all_rows_sufficient:
                    reason = f"condition requires at least {min_rows} official rows in every fold"
                elif len(support_labels) < min_folds:
                    reason = f"win rate requires at least {min_folds} independent folds at {min_win_rate:.0%}"
                else:
                    reason = "eligible conditional expert direction"
                qualifying_counts = [fold_rows[label] for label in support_labels]
                rows.append(
                    {
                        "condition": str(condition),
                        "winner": winner,
                        "loser": loser,
                        "eligible": eligible,
                        "reason": reason,
                        "oracle_gain": float(oracle_gain),
                        "qualifying_folds": int(len(support_labels)),
                        "min_qualifying_rows": int(min(qualifying_counts)) if qualifying_counts else 0,
                        "fold_win_rates": fold_rates,
                        "fold_official_rows": fold_rows,
                    }
                )
    return pd.DataFrame(rows).sort_values(["condition", "winner", "loser"], kind="mergesort").reset_index(drop=True)


def _pair_lookup(pair_table: pd.DataFrame, candidate_a: str, candidate_b: str) -> pd.Series | None:
    pair = pair_table
    if "target" in pair:
        overall = pair[pair["target"].eq("__overall__")]
        if not overall.empty:
            pair = overall
    matches = pair[
        (pair["candidate_a"].eq(candidate_a) & pair["candidate_b"].eq(candidate_b))
        | (pair["candidate_a"].eq(candidate_b) & pair["candidate_b"].eq(candidate_a))
    ]
    if matches.empty:
        return None
    return matches.sort_values(["pair_gain", "residual_pearson"], ascending=[False, True], kind="mergesort").iloc[0]


def select_ensemble_pool(
    registry: Sequence[CandidateArtifact],
    fold_scores: pd.DataFrame,
    pair_table: pd.DataFrame,
) -> pd.DataFrame:
    artifacts = tuple(registry)
    score_column = "official_score"
    if score_column not in fold_scores:
        raise ValueError("Fold scores must include official_score")
    candidate_robust: dict[str, float] = {}
    for candidate, part in fold_scores.groupby("candidate", sort=False):
        candidate_robust[str(candidate)] = robust_score(part[score_column].to_numpy(dtype=float))

    decisions: dict[str, dict[str, Any]] = {}
    base_candidates = [artifact.candidate for artifact in artifacts if artifact.role == "base"]
    retained_base = list(base_candidates)
    for artifact in artifacts:
        decisions[artifact.candidate] = {
            "candidate": artifact.candidate,
            "family": artifact.family,
            "role": artifact.role,
            "selected": artifact.role == "base",
            "reason": "fixed base retained" if artifact.role == "base" else "diagnostic gate not evaluated",
            "robust_score": candidate_robust.get(artifact.candidate),
            "residual_pearson": None,
            "pair_gain": None,
        }

    for candidate_a, candidate_b in combinations(base_candidates, 2):
        if candidate_a not in retained_base or candidate_b not in retained_base:
            continue
        evidence = _pair_lookup(pair_table, candidate_a, candidate_b)
        if evidence is None:
            continue
        correlation = float(evidence["residual_pearson"])
        pair_gain = float(evidence["pair_gain"])
        if correlation >= 0.98 and pair_gain < 0.0005:
            score_a = candidate_robust.get(candidate_a, -np.inf)
            score_b = candidate_robust.get(candidate_b, -np.inf)
            if score_a < score_b:
                dropped, retained = candidate_a, candidate_b
            elif score_b < score_a:
                dropped, retained = candidate_b, candidate_a
            else:
                dropped, retained = candidate_b, candidate_a
            retained_base.remove(dropped)
            decisions[dropped].update(
                {
                    "selected": False,
                    "reason": f"redundant with {retained}; lower robust score",
                    "residual_pearson": correlation,
                    "pair_gain": pair_gain,
                }
            )

    diagnostic_evidence: dict[str, tuple[float, float, str] | None] = {}
    qualifying_diagnostic_evidence: dict[str, tuple[float, float, str] | None] = {}
    for artifact in artifacts:
        if artifact.role != "diagnostic":
            continue
        evidence_rows: list[tuple[float, float, str]] = []
        for base_candidate in retained_base:
            evidence = _pair_lookup(pair_table, artifact.candidate, base_candidate)
            if evidence is None:
                continue
            evidence_rows.append(
                (float(evidence["pair_gain"]), float(evidence["residual_pearson"]), base_candidate)
            )
        ordered_evidence = sorted(evidence_rows, key=lambda item: (-item[0], item[1], item[2]))
        diagnostic_evidence[artifact.candidate] = ordered_evidence[0] if ordered_evidence else None
        qualifying = [item for item in ordered_evidence if item[1] < 0.98 and item[0] >= 0.0005]
        qualifying_diagnostic_evidence[artifact.candidate] = qualifying[0] if qualifying else None

    eligible_diagnostics = [
        (evidence[0], artifact_index, artifact.candidate)
        for artifact_index, artifact in enumerate(artifacts)
        if artifact.role == "diagnostic"
        and (evidence := qualifying_diagnostic_evidence[artifact.candidate]) is not None
    ]
    chosen_diagnostic = (
        sorted(eligible_diagnostics, key=lambda item: (-item[0], item[1], item[2]))[0][2]
        if eligible_diagnostics
        else None
    )
    for artifact in artifacts:
        if artifact.role != "diagnostic":
            continue
        raw_evidence = diagnostic_evidence[artifact.candidate]
        qualifying_evidence = qualifying_diagnostic_evidence[artifact.candidate]
        if raw_evidence is None:
            decisions[artifact.candidate].update(
                {"selected": False, "reason": "diagnostic excluded: no retained-base pair evidence"}
            )
            continue
        evidence = qualifying_evidence or raw_evidence
        pair_gain, correlation, base_candidate = evidence
        decisions[artifact.candidate].update(
            {"residual_pearson": correlation, "pair_gain": pair_gain}
        )
        if artifact.candidate == chosen_diagnostic:
            decisions[artifact.candidate].update(
                {
                    "selected": True,
                    "reason": f"diagnostic retained against {base_candidate}: diversity and pair-gain gates passed",
                }
            )
        elif qualifying_evidence is not None:
            decisions[artifact.candidate].update(
                {"selected": False, "reason": f"diagnostic excluded: lower pair gain than {chosen_diagnostic}"}
            )
        elif correlation >= 0.98:
            decisions[artifact.candidate].update(
                {"selected": False, "reason": "diagnostic excluded: residual correlation is not below 0.98"}
            )
        elif pair_gain < 0.0005:
            decisions[artifact.candidate].update(
                {"selected": False, "reason": "diagnostic excluded: pair gain is below 0.0005"}
            )
        else:
            raise RuntimeError(f"{artifact.candidate}: inconsistent diagnostic gate evidence")

    ordered_rows = [decisions[artifact.candidate] for artifact in artifacts]
    ordered_rows.extend(
        [
            {
                "candidate": "objective_diversity",
                "family": "objective_diversity",
                "role": "unavailable",
                "selected": False,
                "reason": "objective diversity unavailable: no trusted full-OOF Huber/L2/RMSE artifact",
                "robust_score": None,
                "residual_pearson": None,
                "pair_gain": None,
            },
            {
                "candidate": "p_stopped",
                "family": "stopped_probability",
                "role": "excluded",
                "selected": False,
                "reason": "stopped excluded: Phase 2 power gate failed",
                "robust_score": None,
                "residual_pearson": None,
                "pair_gain": None,
            },
            {
                "candidate": "p_cutout",
                "family": "cutout_probability",
                "role": "excluded",
                "selected": False,
                "reason": "cutout excluded: zero valid audit folds",
                "robust_score": None,
                "residual_pearson": None,
                "pair_gain": None,
            },
        ]
    )
    return pd.DataFrame(ordered_rows)


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return value


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): _json_value(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _resolve_diagnostics_registry(
    aligned: Mapping[str, pd.DataFrame],
    supplied: Sequence[CandidateArtifact] | None,
) -> tuple[CandidateArtifact, ...]:
    aligned_names = set(aligned)
    if supplied is None:
        canonical = candidate_registry()
        canonical_names = {artifact.candidate for artifact in canonical}
        unknown = sorted(aligned_names.difference(canonical_names))
        if unknown:
            raise ValueError(f"Explicit candidate registry required for non-canonical candidates {unknown}")
        artifacts = tuple(artifact for artifact in canonical if artifact.candidate in aligned_names)
    else:
        artifacts = tuple(supplied)

    artifact_names = [artifact.candidate for artifact in artifacts]
    if len(artifact_names) != len(set(artifact_names)):
        raise ValueError("Diagnostics registry contains duplicate candidate identities")
    if set(artifact_names) != aligned_names:
        raise ValueError("Diagnostics registry candidates must exactly match aligned OOF candidates")
    for artifact in artifacts:
        families = _aligned_frame(aligned, artifact.candidate)["family"].astype(str).unique()
        if len(families) != 1 or families[0] != artifact.family:
            raise ValueError(f"{artifact.candidate}: diagnostics registry family mismatch")
    return artifacts


def build_diagnostics_payload(
    aligned: Mapping[str, pd.DataFrame],
    weather: pd.DataFrame,
    *,
    registry: Sequence[CandidateArtifact] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    artifacts = _resolve_diagnostics_registry(aligned, registry)
    top_errors = official_top_errors(aligned)
    ficr_segments = ficr_segment_summary(aligned, weather)
    win_loss = pair_win_loss(aligned, weather)
    pairs = pair_diagnostics(aligned)
    oracle = oracle_summary(aligned)
    spread = spread_diagnostics(aligned)
    masks = condition_masks(aligned, weather)
    overall_oracle = oracle[oracle["scope"].eq("overall")]
    oracle_gain = float(overall_oracle.iloc[0]["oracle_gain"]) if not overall_oracle.empty else 0.0
    condition_gate = conditional_expert_gate(aligned, masks, oracle_gain=oracle_gain)
    pool = select_ensemble_pool(artifacts, candidate_fold_scores(aligned), pairs)
    return {
        "top_errors": _json_records(top_errors),
        "ficr_segments": _json_records(ficr_segments),
        "pair_win_loss": _json_records(win_loss),
        "pair_diagnostics": _json_records(pairs),
        "oracle_summary": _json_records(oracle),
        "spread_diagnostics": _json_records(spread),
        "condition_gate": _json_records(condition_gate),
        "pool_selection": _json_records(pool),
    }


if fold_schema_fingerprint() != FROZEN_FOLD_SCHEMA_FINGERPRINT:
    raise RuntimeError("validation_gbdt_v3 fold schema fingerprint drifted from the frozen Phase 3 value")


__all__ = [
    "ACTUAL_CF_BINS",
    "FROZEN_FOLD_SCHEMA_FINGERPRINT",
    "FROZEN_OOF_KEY_FINGERPRINT",
    "FROZEN_OOF_ROWS",
    "GFS_WIND_BINS",
    "CandidateArtifact",
    "build_diagnostics_payload",
    "candidate_fold_scores",
    "candidate_registry",
    "condition_masks",
    "conditional_expert_gate",
    "ficr_segment_summary",
    "load_aligned_oof",
    "official_top_errors",
    "oracle_summary",
    "pair_diagnostics",
    "pair_win_loss",
    "robust_score",
    "select_ensemble_pool",
    "spread_diagnostics",
]

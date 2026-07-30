"""Reusable Stage-4 evidence construction for bounded specialists."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cohorts import worst_eligible_cohort_delta
from .scoring import score_official


def score_delta(candidate: pd.DataFrame, parent: pd.DataFrame) -> float:
    return (
        score_official(candidate).official_total
        - score_official(parent).official_total
    )


def combined_nested_volume(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    primary_target: str,
) -> float:
    candidate_sum = 0.0
    parent_sum = 0.0
    for stage_id in ("F2", "F3"):
        candidate, parent = evaluated[stage_id]
        candidate_sum += float(
            candidate.loc[
                candidate["target"].astype(str).eq(primary_target),
                "final_prediction",
            ].sum()
        )
        parent_sum += float(
            parent.loc[
                parent["target"].astype(str).eq(primary_target),
                "final_prediction",
            ].sum()
        )
    if parent_sum == 0.0:
        raise ValueError("specialist parent volume is zero")
    return (candidate_sum - parent_sum) / parent_sum


def mean_absolute_correction(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    primary_target: str,
) -> float:
    values: list[np.ndarray] = []
    for stage_id in ("F2", "F3"):
        candidate, parent = evaluated[stage_id]
        candidate_values = candidate.loc[
            candidate["target"].astype(str).eq(primary_target),
            "final_prediction",
        ].to_numpy(dtype=np.float64)
        parent_values = parent.loc[
            parent["target"].astype(str).eq(primary_target),
            "final_prediction",
        ].to_numpy(dtype=np.float64)
        if len(candidate_values) != len(parent_values):
            raise ValueError("specialist nested target row count differs")
        values.append(np.abs(candidate_values - parent_values))
    return float(np.mean(np.concatenate(values)))


def build_target_audit(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> tuple[pd.DataFrame, float]:
    rows: list[dict[str, object]] = []
    for stage_id, (candidate, parent) in evaluated.items():
        for target in sorted(candidate["target"].astype(str).unique()):
            rows.append(
                {
                    "stage_id": stage_id,
                    "target": target,
                    "total_delta": score_delta(
                        candidate.loc[
                            candidate["target"].astype(str).eq(target)
                        ],
                        parent.loc[parent["target"].astype(str).eq(target)],
                    ),
                }
            )
    result = pd.DataFrame(rows)
    return result, float(result["total_delta"].min())


def build_hard_cohort_audit(
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    state: pd.DataFrame,
    schema: dict[str, object],
    calibration: object,
    *,
    wind_column: str,
) -> tuple[pd.DataFrame, float]:
    dimensions = schema["dimensions"]
    wind_boundaries = dimensions["wind_bin"]["boundaries"]
    cf_boundaries = dimensions["capacity_factor_bin"]["boundaries"]
    weather = state.loc[
        :,
        ["target", "forecast_kst_dtm", wind_column],
    ].drop_duplicates(["target", "forecast_kst_dtm"])
    key = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    rows: list[dict[str, object]] = []
    for stage_id, (candidate, parent) in evaluated.items():
        joined = parent.loc[
            :, [*key, "actual", "capacity", "is_official", "final_prediction"]
        ].merge(
            candidate.loc[:, [*key, "final_prediction"]],
            on=key,
            how="inner",
            suffixes=("_parent", "_candidate"),
            validate="one_to_one",
        )
        joined = joined.merge(
            weather,
            on=["target", "forecast_kst_dtm"],
            how="left",
            validate="many_to_one",
        )
        timestamp = pd.to_datetime(joined["forecast_kst_dtm"], errors="raise")
        joined["month"] = timestamp.dt.month.astype(str)
        joined["wind_bin"] = pd.cut(
            joined[wind_column],
            wind_boundaries,
            right=False,
            include_lowest=True,
        ).astype(str)
        joined["capacity_factor_bin"] = pd.cut(
            joined["actual"] / joined["capacity"],
            cf_boundaries[:-1] + [float(cf_boundaries[-1]) + 1e-12],
            right=False,
            include_lowest=True,
        ).astype(str)
        joined["operational_day_id"] = (
            timestamp - pd.Timedelta(hours=1)
        ).dt.strftime("%Y-%m-%d")
        for target, target_rows in joined.groupby("target", sort=True):
            for dimension in ("month", "wind_bin", "capacity_factor_bin"):
                for value, group in target_rows.groupby(
                    dimension,
                    observed=True,
                ):
                    official = group.loc[group["is_official"].astype(bool)]
                    official_rows = int(len(official))
                    days = int(official["operational_day_id"].nunique())
                    delta = float("nan")
                    if official_rows:
                        common = group.loc[
                            :, [*key, "actual", "capacity", "is_official"]
                        ]
                        delta = score_delta(
                            common.assign(
                                final_prediction=group[
                                    "final_prediction_candidate"
                                ].to_numpy()
                            ),
                            common.assign(
                                final_prediction=group[
                                    "final_prediction_parent"
                                ].to_numpy()
                            ),
                        )
                    rows.append(
                        {
                            "cohort_id": (
                                f"{stage_id}:{target}:{dimension}:{value}"
                            ),
                            "stage_id": stage_id,
                            "target": target,
                            "dimension": dimension,
                            "value": str(value),
                            "total_delta": delta,
                            "official_rows": official_rows,
                            "operational_days": days,
                            "bootstrap_day_blocks": days,
                            "hard_gate_dimension": str(value) != "nan",
                        }
                    )
    result = pd.DataFrame(rows)
    worst = worst_eligible_cohort_delta(result, calibration)
    return result, worst

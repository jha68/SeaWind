from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from validation_gbdt_v2 import CAPACITY_KWH


FROZEN_V5_CONSTANTS = {
    "robust_score_tolerance": -0.0005,
    "mean_score_material_gain": 0.0003,
    "ficr_material_gain": 0.0006,
    "minimum_material_oracle_gain": 0.0012,
    "worst_target_score_tolerance": -0.0010,
    "worst_hard_cohort_score_tolerance": -0.0020,
    "prediction_volume_warning_fraction": 0.05,
    "prediction_volume_block_fraction": 0.10,
    "g3_near_zero_threshold": 0.04,
}

ERROR_BAND_LABELS = ("le_4", "4_to_6", "6_to_8", "8_to_10", "10_to_15", "15_to_20", "gt_20")


def _capacity(target: str) -> float:
    try:
        return float(CAPACITY_KWH[target])
    except KeyError as exc:
        raise ValueError(f"Unknown target: {target}") from exc


def _capacities(frame: pd.DataFrame) -> np.ndarray:
    if "capacity" in frame:
        return frame["capacity"].to_numpy(dtype=float)
    return frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)


def official_mask(target: str, actual: np.ndarray) -> np.ndarray:
    return np.asarray(actual, dtype=float) >= 0.10 * _capacity(target)


def signed_error_rate(target: str, actual: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    return (np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float)) / _capacity(target)


def absolute_error_rate(target: str, actual: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    return np.abs(signed_error_rate(target, actual, prediction))


def ficr_class(rates: np.ndarray) -> np.ndarray:
    values = np.asarray(rates, dtype=float)
    return np.select((values <= 0.06, values <= 0.08), (4, 3), default=0).astype(int)


def error_rate_band(rates: np.ndarray) -> pd.Categorical:
    return pd.cut(
        np.asarray(rates, dtype=float),
        bins=(-np.inf, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, np.inf),
        labels=ERROR_BAND_LABELS,
        right=True,
        ordered=True,
    )


def capacity_normalized_bias(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    capacities = _capacities(frame)
    return float(np.mean((frame["prediction"].to_numpy(dtype=float) - frame["actual"].to_numpy(dtype=float)) / capacities))


def apply_capped_correction(
    target: str,
    prediction: np.ndarray,
    raw_delta: np.ndarray,
    cap_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    capacity = _capacity(target)
    if cap_fraction < 0:
        raise ValueError("cap_fraction must be non-negative")
    prediction_values = np.asarray(prediction, dtype=float)
    raw_values = np.asarray(raw_delta, dtype=float)
    if prediction_values.shape != raw_values.shape:
        raise ValueError("prediction and raw_delta must have identical shapes")
    capped_delta = np.clip(raw_values, -cap_fraction * capacity, cap_fraction * capacity)
    corrected = np.clip(prediction_values + capped_delta, 0.0, capacity)
    return corrected, corrected - prediction_values


def _official_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "actual", "prediction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")
    result = frame.copy()
    result["capacity"] = _capacities(result)
    result["signed_error_rate"] = (result["prediction"] - result["actual"]) / result["capacity"]
    result["absolute_error_rate"] = result["signed_error_rate"].abs()
    result["is_official"] = result["actual"] >= 0.10 * result["capacity"]
    result["ficr_class"] = ficr_class(result["absolute_error_rate"].to_numpy())
    return result.loc[result["is_official"]].copy()


def summarize_official_metrics(frame: pd.DataFrame) -> dict[str, float]:
    official = _official_frame(frame)
    if official.empty:
        return {
            "official_eval_rows": 0,
            "official_nmae": float("nan"),
            "official_one_minus_nmae": float("nan"),
            "official_ficr": float("nan"),
            "official_score": float("nan"),
        }
    nmae = float(official["absolute_error_rate"].mean())
    denominator = float((4.0 * official["actual"]).sum())
    ficr = float((official["actual"] * official["ficr_class"]).sum() / denominator)
    return {
        "official_eval_rows": int(len(official)),
        "official_nmae": nmae,
        "official_one_minus_nmae": 1.0 - nmae,
        "official_ficr": ficr,
        "official_score": 0.5 * (1.0 - nmae) + 0.5 * ficr,
    }


def summarize_directional_boundary_mass(frame: pd.DataFrame) -> pd.DataFrame:
    official = _official_frame(frame)
    columns = [
        "target",
        "band",
        "error_direction",
        "correction_direction",
        "row_count",
        "actual_mass",
        "actual_weighted_share",
    ]
    if official.empty:
        return pd.DataFrame(columns=columns)
    signed = official["signed_error_rate"]
    specifications = (
        ("near_6", "over", "down", signed.gt(0.06) & signed.le(0.07)),
        ("near_6", "under", "up", signed.ge(-0.07) & signed.lt(-0.06)),
        ("near_8", "over", "down", signed.gt(0.08) & signed.le(0.10)),
        ("near_8", "under", "up", signed.ge(-0.10) & signed.lt(-0.08)),
        ("hard_tail", "over", "down", signed.gt(0.20)),
        ("hard_tail", "under", "up", signed.lt(-0.20)),
    )
    denominator = float(official["actual"].sum())
    rows: list[dict[str, object]] = []
    for band, error_direction, correction_direction, mask in specifications:
        for target, target_rows in official.loc[mask].groupby("target", sort=True):
            actual_mass = float(target_rows["actual"].sum())
            rows.append(
                {
                    "target": target,
                    "band": band,
                    "error_direction": error_direction,
                    "correction_direction": correction_direction,
                    "row_count": int(len(target_rows)),
                    "actual_mass": actual_mass,
                    "actual_weighted_share": actual_mass / denominator if denominator else 0.0,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def _transition(before: int, after: int) -> str | None:
    if before == 3 and after == 4:
        return "3_to_4"
    if before == 0 and after == 3:
        return "0_to_3"
    if before == 0 and after == 4:
        return "0_to_4"
    return None


def summarize_cap_recovery(frame: pd.DataFrame, caps: tuple[float, ...]) -> pd.DataFrame:
    official = _official_frame(frame)
    columns = [
        "target",
        "cohort",
        "cap_fraction",
        "correction_direction",
        "transition",
        "recoverable_rows",
        "recoverable_actual_mass",
        "recoverable_value",
        "oracle_gain_under_cap",
        "recoverable_probability",
        "expected_recoverable_value",
    ]
    if official.empty:
        return pd.DataFrame(columns=columns)
    denominator = float((4.0 * official["actual"]).sum())
    rows: list[dict[str, object]] = []
    for cap_fraction in caps:
        if cap_fraction < 0:
            raise ValueError("caps must be non-negative")
        working = official.copy()
        corrected_parts: list[pd.Series] = []
        for target, target_rows in working.groupby("target", sort=False):
            raw_delta = target_rows["actual"].to_numpy(dtype=float) - target_rows["prediction"].to_numpy(dtype=float)
            corrected, _ = apply_capped_correction(
                str(target),
                target_rows["prediction"].to_numpy(dtype=float),
                raw_delta,
                float(cap_fraction),
            )
            corrected_parts.append(pd.Series(corrected, index=target_rows.index))
        corrected_prediction = pd.concat(corrected_parts).sort_index()
        after_rate = (corrected_prediction - working["actual"]).abs() / working["capacity"]
        working["after_class"] = ficr_class(after_rate.to_numpy())
        working["transition"] = [
            _transition(int(before), int(after))
            for before, after in zip(working["ficr_class"], working["after_class"])
        ]
        working["correction_direction"] = np.where(working["signed_error_rate"] > 0, "over", "under")
        recovered = working.loc[working["transition"].notna()].copy()
        for (target, direction, transition), group in recovered.groupby(
            ["target", "correction_direction", "transition"], sort=True
        ):
            value = float((group["actual"] * (group["after_class"] - group["ficr_class"])).sum())
            eligible = working.loc[(working["target"] == target) & (working["correction_direction"] == direction)]
            rows.append(
                {
                    "target": target,
                    "cohort": "all_official",
                    "cap_fraction": float(cap_fraction),
                    "correction_direction": direction,
                    "transition": transition,
                    "recoverable_rows": int(len(group)),
                    "recoverable_actual_mass": float(group["actual"].sum()),
                    "recoverable_value": value,
                    "oracle_gain_under_cap": value / denominator if denominator else 0.0,
                    "recoverable_probability": float(len(group) / len(eligible)) if len(eligible) else 0.0,
                    "expected_recoverable_value": value,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def optimistic_boundary_gain_ceiling(frame: pd.DataFrame) -> float:
    official = _official_frame(frame)
    if official.empty:
        return 0.0
    rate = official["absolute_error_rate"]
    selected = official.loc[(rate.gt(0.06) & rate.le(0.07)) | (rate.gt(0.08) & rate.le(0.10))].copy()
    if selected.empty:
        return 0.0
    recoverable_units = 4 - selected["ficr_class"]
    denominator = float((4.0 * official["actual"]).sum())
    return float((selected["actual"] * recoverable_units).sum() / denominator)


def actual_weighted_migration(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    if len(before) != len(after):
        raise ValueError("before and after must have identical row counts")
    before_official = _official_frame(before)
    after_official = _official_frame(after)
    if not before_official.index.equals(after_official.index):
        raise ValueError("before and after official evaluation keys differ")
    working = pd.DataFrame(
        {
            "target": before_official["target"],
            "actual": before_official["actual"],
            "before_class": before_official["ficr_class"].astype(int),
            "after_class": after_official["ficr_class"].astype(int),
        }
    )
    rows: list[dict[str, object]] = []
    for (target, before_class, after_class), group in working.groupby(
        ["target", "before_class", "after_class"], sort=True
    ):
        actual_mass = float(group["actual"].sum())
        rows.append(
            {
                "target": target,
                "before_class": int(before_class),
                "after_class": int(after_class),
                "row_count": int(len(group)),
                "actual_mass": actual_mass,
                "settlement_delta_value": actual_mass * (int(after_class) - int(before_class)),
            }
        )
    return pd.DataFrame(rows)


def reconcile_migration_delta(before: pd.DataFrame, after: pd.DataFrame) -> float:
    migration = actual_weighted_migration(before, after)
    official = _official_frame(before)
    denominator = float((4.0 * official["actual"]).sum())
    if denominator == 0:
        return 0.0
    return float(migration["settlement_delta_value"].sum() / denominator)

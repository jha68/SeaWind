from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PhaseAuditResult:
    passed: bool
    feature_count_parity: bool
    target_scope_parity: bool
    probability_simplex_parity: bool
    identity_parity: bool
    phase_formula_max_abs_delta: float
    effective_correction_max_abs_delta: float
    clipping_formula_max_abs_delta: float


def _shift(values: np.ndarray, shift: int) -> np.ndarray:
    result = values.copy()
    if shift > 0:
        result[shift:] = values[:-shift]
    elif shift < 0:
        magnitude = -shift
        result[:-magnitude] = values[magnitude:]
    return result


def _mix(
    values: np.ndarray,
    probability: np.ndarray,
    shifts: Sequence[int],
) -> np.ndarray:
    shifted = np.vstack([_shift(values, int(shift)) for shift in shifts])
    return probability @ shifted


def _operational_day(series: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(series, errors="raise")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("Asia/Seoul")
    else:
        timestamps = timestamps.dt.tz_convert("Asia/Seoul")
    return (timestamps - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d")


def audit_phase_prediction(
    prediction: pd.DataFrame,
    diagnostics: pd.DataFrame,
    *,
    feature_count: int,
    expected_target_scope: tuple[str, ...],
    numeric_tolerance: float,
) -> PhaseAuditResult:
    required = {
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "anchor_prediction",
        "phase_mix_prediction",
        "phase_weight",
        "preclip_prediction",
        "effective_correction",
        "final_prediction",
        "clipping_delta",
    }
    missing = sorted(required - set(prediction.columns))
    if missing:
        raise ValueError(f"phase audit prediction missing columns: {missing}")
    working = prediction.copy()
    working["operational_day_id"] = _operational_day(
        working["forecast_kst_dtm"]
    )
    shifts = (-2, -1, 0, 1, 2)
    q_columns = (
        "q_advance_2h",
        "q_advance_1h",
        "q_identity",
        "q_delay_1h",
        "q_delay_2h",
    )
    formula_delta: list[float] = []
    correction_delta: list[float] = []
    identity_parity = True
    simplex_parity = True
    modified_targets: set[str] = set()
    group_columns = [
        "protocol_id",
        "target",
        "fold_id",
        "operational_day_id",
    ]
    for group_key, group in working.groupby(group_columns, sort=True):
        matching = diagnostics.copy()
        for column, value in zip(group_columns, group_key, strict=True):
            matching = matching.loc[matching[column] == value]
        if matching.empty:
            anchor = group["anchor_prediction"].to_numpy(dtype=np.float64)
            exact_boundary_identity = (
                np.array_equal(
                    group["phase_mix_prediction"].to_numpy(dtype=np.float64),
                    anchor,
                )
                and np.array_equal(
                    group["preclip_prediction"].to_numpy(dtype=np.float64),
                    anchor,
                )
                and np.array_equal(
                    group["final_prediction"].to_numpy(dtype=np.float64),
                    anchor,
                )
                and np.count_nonzero(
                    group["effective_correction"].to_numpy(dtype=np.float64)
                )
                == 0
                and np.count_nonzero(
                    group["clipping_delta"].to_numpy(dtype=np.float64)
                )
                == 0
            )
            if not exact_boundary_identity:
                raise ValueError(
                    "phase diagnostics missing for a non-identity day: "
                    f"{group_key}"
                )
            formula_delta.append(0.0)
            correction_delta.append(0.0)
            continue
        if len(matching) != 1:
            raise ValueError(
                f"phase diagnostics do not map one-to-one to day: {group_key}"
            )
        diagnostic = matching.iloc[0]
        probability = diagnostic.loc[list(q_columns)].to_numpy(dtype=np.float64)
        if (
            not np.isfinite(probability).all()
            or np.any(probability < 0.0)
            or not np.isclose(
                probability.sum(), 1.0, rtol=0.0, atol=numeric_tolerance
            )
        ):
            simplex_parity = False
        ordered = group.sort_values("forecast_kst_dtm")
        anchor = ordered["anchor_prediction"].to_numpy(dtype=np.float64)
        expected_mix = _mix(anchor, probability, shifts)
        weight = ordered["phase_weight"].to_numpy(dtype=np.float64)
        expected_preclip = (1.0 - weight) * anchor + weight * expected_mix
        formula_delta.append(
            float(
                np.max(
                    np.abs(
                        ordered["preclip_prediction"].to_numpy(dtype=np.float64)
                        - expected_preclip
                    )
                )
            )
        )
        correction_delta.append(
            float(
                np.max(
                    np.abs(
                        ordered["effective_correction"].to_numpy(
                            dtype=np.float64
                        )
                        - (expected_preclip - anchor)
                    )
                )
            )
        )
        target = str(group_key[1])
        if target in expected_target_scope:
            modified_targets.add(target)
        else:
            identity_parity &= bool(
                np.array_equal(
                    ordered["preclip_prediction"].to_numpy(dtype=np.float64),
                    anchor,
                )
            )
        if str(diagnostic["fallback_reason"]) != "NONE":
            identity_parity &= bool(
                np.array_equal(
                    ordered["preclip_prediction"].to_numpy(dtype=np.float64),
                    anchor,
                )
            )
    clipping_delta = float(
        np.max(
            np.abs(
                prediction["clipping_delta"].to_numpy(dtype=np.float64)
                - (
                    prediction["final_prediction"].to_numpy(dtype=np.float64)
                    - prediction["preclip_prediction"].to_numpy(dtype=np.float64)
                )
            )
        )
    )
    feature_parity = feature_count == 43
    scope_parity = modified_targets == set(expected_target_scope)
    max_formula = max(formula_delta, default=float("inf"))
    max_correction = max(correction_delta, default=float("inf"))
    passed = (
        feature_parity
        and scope_parity
        and simplex_parity
        and identity_parity
        and max_formula <= numeric_tolerance
        and max_correction <= numeric_tolerance
        and clipping_delta <= numeric_tolerance
    )
    return PhaseAuditResult(
        passed=passed,
        feature_count_parity=feature_parity,
        target_scope_parity=scope_parity,
        probability_simplex_parity=simplex_parity,
        identity_parity=identity_parity,
        phase_formula_max_abs_delta=max_formula,
        effective_correction_max_abs_delta=max_correction,
        clipping_formula_max_abs_delta=clipping_delta,
    )


def compose_with_frozen_phase_q(
    *,
    original_parent_profile: np.ndarray,
    amplitude_corrected_profile: np.ndarray,
    frozen_q: np.ndarray,
    shifts: Sequence[int],
    phase_weight: float,
) -> np.ndarray:
    original = np.asarray(original_parent_profile, dtype=np.float64)
    amplitude = np.asarray(amplitude_corrected_profile, dtype=np.float64)
    probability = np.asarray(frozen_q, dtype=np.float64)
    if original.shape != amplitude.shape or original.shape != (24,):
        raise ValueError("original and amplitude profiles must align to 24 rows")
    if probability.shape != (len(shifts),):
        raise ValueError("frozen q does not match action set")
    if not np.isclose(probability.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("frozen q is not a probability simplex")
    mixed = _mix(amplitude, probability, shifts)
    return (1.0 - phase_weight) * amplitude + phase_weight * mixed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independently audit phase output.")
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--feature-count", type=int, required=True)
    parser.add_argument("--target-scope", nargs="+", required=True)
    parser.add_argument("--numeric-tolerance", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = audit_phase_prediction(
        pd.read_parquet(args.prediction),
        pd.read_parquet(args.diagnostics),
        feature_count=args.feature_count,
        expected_target_scope=tuple(args.target_scope),
        numeric_tolerance=args.numeric_tolerance,
    )
    args.output.write_text(
        json.dumps(asdict(result), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

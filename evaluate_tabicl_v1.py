from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from validation_gbdt_v2 import official_group_metrics


KEY_COLUMNS = ("target", "fold_id", "forecast_kst_dtm")
OUTPUT_TYPES = ("mean", "median")
FEATURE_ROLES = ("primary_compact", "shadow_full")


@dataclass(frozen=True)
class EvaluationPolicy:
    anchor_run_id: str = "gbdt_weighted_ensemble_v3"
    blend_weight: float = 0.30
    primary_cap_fraction: float = 0.08
    shadow_cap_fraction: float = 0.06
    robust_std_penalty: float = 0.30
    primary_output_type: str = "mean"
    tri_blend_promotable: bool = False


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    if finite.sum() < 2:
        return None
    left = left[finite]
    right = right[finite]
    if np.ptp(left) == 0.0 or np.ptp(right) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _validate_source(
    frame: pd.DataFrame,
    *,
    label: str,
    prediction_columns: tuple[str, ...],
) -> pd.DataFrame:
    required = {*KEY_COLUMNS, "actual", *prediction_columns}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    result = frame.loc[:, list(KEY_COLUMNS) + ["actual", *prediction_columns]].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if result[list(KEY_COLUMNS)].duplicated().any():
        raise ValueError(f"{label} contains duplicate OOF keys")
    numeric = result.loc[:, ["actual", *prediction_columns]].to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(numeric).all():
        raise ValueError(f"{label} contains non-finite values")
    return result.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)


def merge_oof_sources(
    anchor: pd.DataFrame,
    tabicl_frames: Iterable[pd.DataFrame],
    *,
    target: str,
) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    anchor_valid = _validate_source(
        anchor, label="V3 anchor", prediction_columns=("prediction",)
    )
    anchor_valid = anchor_valid.loc[anchor_valid["target"].eq(target)].copy()
    prediction_columns = tuple(
        column
        for output_type in OUTPUT_TYPES
        for column in (
            f"prediction_{output_type}",
            f"prediction_{output_type}_raw",
        )
    )
    parts = [
        _validate_source(
            frame,
            label=f"TabICL[{index}]",
            prediction_columns=prediction_columns,
        )
        for index, frame in enumerate(tabicl_frames)
    ]
    if not parts:
        raise ValueError("at least one TabICL OOF frame is required")
    tabicl = _validate_source(
        pd.concat(parts, ignore_index=True),
        label="combined TabICL",
        prediction_columns=prediction_columns,
    )
    if set(tabicl["target"]) != {target}:
        raise ValueError("TabICL sources contain unexpected targets")
    merged = tabicl.merge(
        anchor_valid,
        on=list(KEY_COLUMNS),
        how="left",
        suffixes=("_tabicl", "_v3"),
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("TabICL OOF keys are absent from the V3 anchor")
    if not np.array_equal(
        merged["actual_tabicl"].to_numpy(dtype=np.float64),
        merged["actual_v3"].to_numpy(dtype=np.float64),
    ):
        raise ValueError("actual labels differ between TabICL and V3 OOF")
    result = merged.drop(columns=["_merge", "actual_v3"]).rename(
        columns={
            "actual_tabicl": "actual",
            "prediction": "v3_prediction",
        }
    )
    capacity = float(CAPACITY_KWH[target])
    bounded_columns = [
        "v3_prediction",
        *(f"prediction_{output_type}" for output_type in OUTPUT_TYPES),
    ]
    for column in bounded_columns:
        values = result[column].to_numpy(dtype=np.float64)
        if ((values < 0.0) | (values > capacity)).any():
            raise ValueError(f"{column} is not capacity-clipped")
    for fold_id, rows in result.groupby("fold_id", sort=True):
        if not rows["forecast_kst_dtm"].is_monotonic_increasing:
            raise ValueError(f"timestamps are not monotonic for {fold_id}")
    return result.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)


def bounded_prediction(
    anchor: np.ndarray,
    candidate: np.ndarray,
    *,
    capacity: float,
    blend_weight: float,
    cap_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    anchor = np.asarray(anchor, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if anchor.shape != candidate.shape:
        raise ValueError("anchor and candidate shapes differ")
    if not np.isfinite(anchor).all() or not np.isfinite(candidate).all():
        raise ValueError("bounded correction inputs must be finite")
    raw_delta = candidate - anchor
    capped_delta = np.clip(
        raw_delta, -cap_fraction * capacity, cap_fraction * capacity
    )
    prediction = np.clip(anchor + blend_weight * capped_delta, 0.0, capacity)
    return prediction, raw_delta, capped_delta


def _metrics(target: str, frame: pd.DataFrame, column: str) -> dict[str, Any]:
    result = official_group_metrics(
        target,
        frame["actual"].to_numpy(dtype=np.float64),
        frame[column].to_numpy(dtype=np.float64),
    )
    return {
        "official_score": float(result["official_score"]),
        "official_one_minus_nmae": float(result["official_one_minus_nmae"]),
        "official_ficr": float(result["official_ficr"]),
        "mae_kwh": float(result["mae"]),
        "official_eval_rows": int(result["official_eval_rows"]),
    }


def _ficr_class(
    actual: np.ndarray, prediction: np.ndarray, capacity: float
) -> np.ndarray:
    error_rate = np.abs(prediction - actual) / capacity
    return np.select(
        [error_rate <= 0.06, error_rate <= 0.08], [4, 3], default=0
    ).astype(np.int8)


def _candidate_catalog(
    feature_role: str, policy: EvaluationPolicy
) -> list[dict[str, Any]]:
    if feature_role not in FEATURE_ROLES:
        raise ValueError(f"unknown TabICL feature role: {feature_role}")
    catalog: list[dict[str, Any]] = [
        {
            "candidate": "v3",
            "column": "v3_prediction",
            "output_type": "anchor",
            "variant": "anchor",
            "selection_role": "incumbent",
            "non_promotable_diagnostic": False,
        }
    ]
    for output_type in OUTPUT_TYPES:
        selection_role = (
            "promotion_decision"
            if feature_role == "primary_compact"
            and output_type == policy.primary_output_type
            else "diagnostic_only"
        )
        catalog.extend(
            [
                {
                    "candidate": f"tabicl_{output_type}_standalone",
                    "column": f"prediction_{output_type}",
                    "output_type": output_type,
                    "variant": "standalone",
                    "selection_role": "diagnostic_only",
                    "non_promotable_diagnostic": True,
                },
                {
                    "candidate": f"tabicl_{output_type}_unbounded_l030",
                    "column": f"tabicl_{output_type}_unbounded_l030",
                    "output_type": output_type,
                    "variant": "unbounded",
                    "selection_role": "diagnostic_only",
                    "non_promotable_diagnostic": True,
                },
                {
                    "candidate": f"tabicl_{output_type}_bounded_l030_c008",
                    "column": f"tabicl_{output_type}_bounded_l030_c008",
                    "output_type": output_type,
                    "variant": "bounded_primary",
                    "selection_role": selection_role,
                    "non_promotable_diagnostic": selection_role
                    != "promotion_decision",
                },
                {
                    "candidate": f"tabicl_{output_type}_bounded_l030_c006",
                    "column": f"tabicl_{output_type}_bounded_l030_c006",
                    "output_type": output_type,
                    "variant": "bounded_shadow",
                    "selection_role": "diagnostic_only",
                    "non_promotable_diagnostic": True,
                },
            ]
        )
    return catalog


def evaluate(
    merged: pd.DataFrame,
    *,
    target: str,
    feature_role: str,
    policy: EvaluationPolicy = EvaluationPolicy(),
) -> dict[str, pd.DataFrame]:
    capacity = float(CAPACITY_KWH[target])
    frame = merged.copy()
    for output_type in OUTPUT_TYPES:
        source = frame[f"prediction_{output_type}"].to_numpy(dtype=np.float64)
        anchor = frame["v3_prediction"].to_numpy(dtype=np.float64)
        frame[f"tabicl_{output_type}_unbounded_l030"] = np.clip(
            anchor + policy.blend_weight * (source - anchor), 0.0, capacity
        )
        for suffix, cap in (
            ("c008", policy.primary_cap_fraction),
            ("c006", policy.shadow_cap_fraction),
        ):
            prediction, _, _ = bounded_prediction(
                anchor,
                source,
                capacity=capacity,
                blend_weight=policy.blend_weight,
                cap_fraction=cap,
            )
            frame[f"tabicl_{output_type}_bounded_l030_{suffix}"] = prediction

    catalog = _candidate_catalog(feature_role, policy)
    fold_rows: list[dict[str, Any]] = []
    for fold_id, rows in frame.groupby("fold_id", sort=True):
        v3 = _metrics(target, rows, "v3_prediction")
        v3_volume = float(rows["v3_prediction"].sum())
        for spec in catalog:
            metrics = _metrics(target, rows, spec["column"])
            fold_rows.append(
                {
                    "target": target,
                    "fold_id": fold_id,
                    **{key: spec[key] for key in spec if key != "column"},
                    **metrics,
                    "score_delta_vs_v3": metrics["official_score"]
                    - v3["official_score"],
                    "volume_ratio_vs_v3": (
                        float(rows[spec["column"]].sum()) / v3_volume - 1.0
                        if v3_volume != 0.0
                        else None
                    ),
                }
            )
    fold_metrics = pd.DataFrame(fold_rows)

    pooled_rows: list[dict[str, Any]] = []
    v3_pooled = _metrics(target, frame, "v3_prediction")
    v3_volume = float(frame["v3_prediction"].sum())
    for spec in catalog:
        metrics = _metrics(target, frame, spec["column"])
        pooled_rows.append(
            {
                "target": target,
                **{key: spec[key] for key in spec if key != "column"},
                **metrics,
                "score_delta_vs_v3": metrics["official_score"]
                - v3_pooled["official_score"],
                "mae_delta_vs_v3_kwh": metrics["mae_kwh"]
                - v3_pooled["mae_kwh"],
                "volume_ratio_vs_v3": (
                    float(frame[spec["column"]].sum()) / v3_volume - 1.0
                    if v3_volume != 0.0
                    else None
                ),
            }
        )
    pooled_metrics = pd.DataFrame(pooled_rows)

    robust_rows: list[dict[str, Any]] = []
    for candidate, rows in fold_metrics.groupby("candidate", sort=False):
        scores = rows["official_score"].to_numpy(dtype=np.float64)
        mean = float(scores.mean())
        std = float(scores.std(ddof=0))
        robust_rows.append(
            {
                "candidate": candidate,
                "output_type": rows["output_type"].iloc[0],
                "variant": rows["variant"].iloc[0],
                "selection_role": rows["selection_role"].iloc[0],
                "non_promotable_diagnostic": bool(
                    rows["non_promotable_diagnostic"].iloc[0]
                ),
                "mean_score": mean,
                "score_std": std,
                "robust_score": mean - policy.robust_std_penalty * std,
                "positive_fold_count": int((rows["score_delta_vs_v3"] > 0).sum()),
                "fold_count": int(len(rows)),
                "minimum_fold_delta": float(rows["score_delta_vs_v3"].min()),
            }
        )
    robust_metrics = pd.DataFrame(robust_rows)
    v3_robust = float(
        robust_metrics.loc[robust_metrics["candidate"].eq("v3"), "robust_score"].iloc[0]
    )
    robust_metrics["robust_delta_vs_v3"] = (
        robust_metrics["robust_score"] - v3_robust
    )

    diagnostic_rows: list[dict[str, Any]] = []
    for scope, rows in [
        *( (str(fold_id), group) for fold_id, group in frame.groupby("fold_id", sort=True) ),
        ("POOLED", frame),
    ]:
        actual = rows["actual"].to_numpy(dtype=np.float64)
        anchor = rows["v3_prediction"].to_numpy(dtype=np.float64)
        for output_type in OUTPUT_TYPES:
            candidate = rows[f"prediction_{output_type}"].to_numpy(dtype=np.float64)
            raw = rows[f"prediction_{output_type}_raw"].to_numpy(dtype=np.float64)
            raw_delta = candidate - anchor
            anchor_residual = actual - anchor
            candidate_residual = actual - candidate
            diagnostic_rows.append(
                {
                    "target": target,
                    "scope": scope,
                    "output_type": output_type,
                    "prediction_correlation_with_v3": _safe_correlation(anchor, candidate),
                    "residual_correlation_with_v3": _safe_correlation(
                        anchor_residual, candidate_residual
                    ),
                    "raw_delta_mean_kwh": float(raw_delta.mean()),
                    "raw_delta_abs_mean_kwh": float(np.abs(raw_delta).mean()),
                    "primary_cap_row_count": int(
                        (np.abs(raw_delta) > policy.primary_cap_fraction * capacity).sum()
                    ),
                    "primary_cap_row_fraction": float(
                        (np.abs(raw_delta) > policy.primary_cap_fraction * capacity).mean()
                    ),
                    "shadow_cap_row_count": int(
                        (np.abs(raw_delta) > policy.shadow_cap_fraction * capacity).sum()
                    ),
                    "shadow_cap_row_fraction": float(
                        (np.abs(raw_delta) > policy.shadow_cap_fraction * capacity).mean()
                    ),
                    "model_clip_row_count": int((raw != candidate).sum()),
                    "model_clip_row_fraction": float((raw != candidate).mean()),
                    "model_clip_max_abs_kwh": float(np.abs(raw - candidate).max()),
                    "model_clip_mean_abs_kwh": float(np.abs(raw - candidate).mean()),
                }
            )
    correction_diagnostics = pd.DataFrame(diagnostic_rows)

    transition_rows: list[dict[str, Any]] = []
    for fold_id, rows in frame.groupby("fold_id", sort=True):
        official = rows.loc[rows["actual"] >= 0.10 * capacity]
        before = _ficr_class(
            official["actual"].to_numpy(dtype=np.float64),
            official["v3_prediction"].to_numpy(dtype=np.float64),
            capacity,
        )
        for output_type in OUTPUT_TYPES:
            after_column = f"tabicl_{output_type}_bounded_l030_c008"
            after = _ficr_class(
                official["actual"].to_numpy(dtype=np.float64),
                official[after_column].to_numpy(dtype=np.float64),
                capacity,
            )
            for source_price in (4, 3, 0):
                for target_price in (4, 3, 0):
                    if source_price == target_price:
                        continue
                    mask = (before == source_price) & (after == target_price)
                    transition_rows.append(
                        {
                            "target": target,
                            "fold_id": fold_id,
                            "output_type": output_type,
                            "candidate": after_column,
                            "transition": f"{source_price}_to_{target_price}",
                            "row_count": int(mask.sum()),
                            "actual_mass_kwh": float(official.loc[mask, "actual"].sum()),
                            "is_requested_boundary_transition": bool(
                                (source_price == 0 and target_price in {3, 4})
                                or (source_price in {3, 4} and target_price == 0)
                            ),
                        }
                    )
    ficr_transitions = pd.DataFrame(transition_rows)
    return {
        "predictions": frame,
        "fold_metrics": fold_metrics,
        "pooled_metrics": pooled_metrics,
        "robust_metrics": robust_metrics,
        "correction_diagnostics": correction_diagnostics,
        "ficr_transitions": ficr_transitions,
    }


def write_results(
    result: dict[str, pd.DataFrame],
    *,
    target: str,
    feature_role: str,
    anchor_path: Path,
    tabicl_paths: list[Path],
    output_dir: Path,
    policy: EvaluationPolicy = EvaluationPolicy(),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_names = {
        "predictions": "evaluated_predictions.csv",
        "fold_metrics": "fold_metrics.csv",
        "pooled_metrics": "pooled_metrics.csv",
        "robust_metrics": "robust_metrics.csv",
        "correction_diagnostics": "correction_diagnostics.csv",
        "ficr_transitions": "ficr_transitions.csv",
    }
    for key, filename in artifact_names.items():
        result[key].to_csv(output_dir / filename, index=False)
    primary_id = "tabicl_mean_bounded_l030_c008"
    pooled = result["pooled_metrics"].set_index("candidate")
    robust = result["robust_metrics"].set_index("candidate")
    summary = {
        "analysis_type": "tabicl_v1_frozen_bounded_evaluation",
        "status": "EVALUATION_COMPLETE_NO_SUBMISSION",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "target": target,
        "feature_role": feature_role,
        "policy": asdict(policy),
        "promotion_decision_candidate": (
            primary_id if feature_role == "primary_compact" else None
        ),
        "primary_result": {
            "candidate": primary_id,
            "pooled_score_delta_vs_v3": float(
                pooled.loc[primary_id, "score_delta_vs_v3"]
            ),
            "robust_delta_vs_v3": float(
                robust.loc[primary_id, "robust_delta_vs_v3"]
            ),
            "positive_fold_count": int(
                robust.loc[primary_id, "positive_fold_count"]
            ),
            "minimum_fold_delta": float(
                robust.loc[primary_id, "minimum_fold_delta"]
            ),
            "non_promotable_diagnostic": feature_role != "primary_compact",
        },
        "tri_blend_contract": {
            "evaluated": False,
            "non_promotable_diagnostic": True,
            "reason": "no frozen nested-confirmation contract",
        },
        "cross_target_gate": {
            "g1_failure_may_stop_g1_g2": True,
            "g3_f1_independent_pilot_required": True,
            "g1_failure_must_not_stop_g3_f1": True,
        },
        "input_sha256": {
            "evaluator": file_sha256(Path(__file__).resolve()),
            "anchor_oof": file_sha256(anchor_path),
            "tabicl_oof": {
                str(path): file_sha256(path) for path in tabicl_paths
            },
        },
        "artifacts": artifact_names,
        "submission_created": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen TabICL standalone and bounded OOF candidates."
    )
    parser.add_argument("--target", choices=TARGET_COLS, required=True)
    parser.add_argument("--feature-role", choices=FEATURE_ROLES, required=True)
    parser.add_argument("--anchor-oof", type=Path, required=True)
    parser.add_argument("--tabicl-oof", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merged = merge_oof_sources(
        pd.read_csv(args.anchor_oof),
        [pd.read_csv(path) for path in args.tabicl_oof],
        target=args.target,
    )
    result = evaluate(
        merged,
        target=args.target,
        feature_role=args.feature_role,
    )
    summary = write_results(
        result,
        target=args.target,
        feature_role=args.feature_role,
        anchor_path=args.anchor_oof,
        tabicl_paths=args.tabicl_oof,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()


__all__ = [
    "EvaluationPolicy",
    "bounded_prediction",
    "evaluate",
    "merge_oof_sources",
    "write_results",
]

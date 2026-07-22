from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from validation_gbdt_v2 import official_group_metrics
from xrfm_v1_contract import file_sha256


KEYS = ["target", "fold_id", "forecast_kst_dtm"]


def _metrics(target: str, actual: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    return official_group_metrics(target, actual, prediction)


def _tariff(actual: np.ndarray, prediction: np.ndarray, capacity: float) -> np.ndarray:
    error = np.abs(prediction - actual) / capacity
    return np.select([error <= 0.06, error <= 0.08], [4, 3], default=0).astype(
        np.int8
    )


def _bounded(
    anchor: np.ndarray,
    candidate: np.ndarray,
    *,
    capacity: float,
    weight: float,
    cap_fraction: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    delta = candidate - anchor
    applied = delta if cap_fraction is None else np.clip(
        delta, -cap_fraction * capacity, cap_fraction * capacity
    )
    return np.clip(anchor + weight * applied, 0.0, capacity), applied


def _load_seed(path: Path, expected_target: str) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["forecast_kst_dtm"])
    required = {*KEYS, "actual", "prediction"}
    if not required.issubset(frame.columns):
        raise ValueError(f"missing xRFM prediction columns in {path}")
    if frame[KEYS].duplicated().any():
        raise ValueError(f"duplicate xRFM keys in {path}")
    if set(frame["target"]) != {expected_target}:
        raise ValueError(f"unexpected target in {path}")
    return frame[[*KEYS, "actual", "prediction"]].sort_values(KEYS).reset_index(
        drop=True
    )


def evaluate(
    *,
    target: str,
    anchor_path: Path,
    seed_paths: list[Path],
    runtime_catalog: Path,
    semantic_catalog: Path,
    output_dir: Path,
) -> dict[str, Any]:
    runtime = json.loads(runtime_catalog.read_text(encoding="utf-8"))
    semantic = json.loads(semantic_catalog.read_text(encoding="utf-8"))
    if runtime.get("runtime_finalized_before_score") is not True:
        raise ValueError("xRFM runtime was not finalized before scoring")
    if len(seed_paths) != 3:
        raise ValueError("frozen outer evaluation requires exactly three seeds")
    seeds = [_load_seed(path, target) for path in seed_paths]
    base = seeds[0].copy().rename(columns={"prediction": "prediction_seed_42"})
    for seed, frame in zip((43, 44), seeds[1:], strict=True):
        if not base[KEYS].equals(frame[KEYS]):
            raise ValueError("outer seed row keys/order differ")
        if not np.array_equal(
            base["actual"].to_numpy(), frame["actual"].to_numpy()
        ):
            raise ValueError("outer seed actual labels differ")
        base[f"prediction_seed_{seed}"] = frame["prediction"].to_numpy()

    anchor = pd.read_csv(anchor_path, parse_dates=["forecast_kst_dtm"])
    anchor = anchor.loc[
        anchor["target"].eq(target) & anchor["fold_id"].eq(base["fold_id"].iloc[0]),
        [*KEYS, "actual", "prediction"],
    ].rename(columns={"actual": "actual_anchor", "prediction": "v3_prediction"})
    if anchor[KEYS].duplicated().any():
        raise ValueError("duplicate V3 anchor keys")
    merged = base.merge(anchor, on=KEYS, how="outer", indicator=True, validate="one_to_one")
    if not merged["_merge"].eq("both").all():
        raise ValueError("xRFM and V3 outer keys do not match exactly")
    if not np.allclose(merged["actual"], merged["actual_anchor"], atol=0.0, rtol=0.0):
        raise ValueError("xRFM and V3 actual labels differ")
    merged = merged.drop(columns=["actual_anchor", "_merge"]).sort_values(KEYS)
    prediction_columns = [f"prediction_seed_{seed}" for seed in (42, 43, 44)]
    merged["xrfm_seed_mean"] = merged[prediction_columns].mean(axis=1)
    capacity = float(CAPACITY_KWH[target])
    actual = merged["actual"].to_numpy(dtype=np.float64)
    v3 = merged["v3_prediction"].to_numpy(dtype=np.float64)
    xrfm = merged["xrfm_seed_mean"].to_numpy(dtype=np.float64)
    policy = semantic["portfolio"]
    weight = float(policy["blend_weight"])
    primary_cap = float(policy["primary_correction_cap_fraction"])
    shadow_cap = float(policy["shadow_correction_cap_fraction"])
    variants = {
        "v3": v3,
        "xrfm_standalone": xrfm,
        "xrfm_unbounded_l030": _bounded(
            v3, xrfm, capacity=capacity, weight=weight, cap_fraction=None
        )[0],
        "xrfm_bounded_l030_c008": _bounded(
            v3, xrfm, capacity=capacity, weight=weight, cap_fraction=primary_cap
        )[0],
        "xrfm_bounded_l030_c006": _bounded(
            v3, xrfm, capacity=capacity, weight=weight, cap_fraction=shadow_cap
        )[0],
    }
    for name, values in variants.items():
        if not np.isfinite(values).all() or ((values < 0) | (values > capacity)).any():
            raise ValueError(f"invalid prediction values for {name}")
        merged[name] = values

    anchor_metrics = _metrics(target, actual, v3)
    metric_rows = []
    for name, values in variants.items():
        metrics = _metrics(target, actual, values)
        metric_rows.append(
            {
                "candidate": name,
                **metrics,
                "score_delta_vs_v3": metrics["official_score"]
                - anchor_metrics["official_score"],
                "one_minus_nmae_delta_vs_v3": metrics["official_one_minus_nmae"]
                - anchor_metrics["official_one_minus_nmae"],
                "ficr_delta_vs_v3": metrics["official_ficr"]
                - anchor_metrics["official_ficr"],
            }
        )
    metric_frame = pd.DataFrame(metric_rows)

    pairwise = []
    for left, right in ((42, 43), (42, 44), (43, 44)):
        left_values = merged[f"prediction_seed_{left}"].to_numpy(dtype=np.float64)
        right_values = merged[f"prediction_seed_{right}"].to_numpy(dtype=np.float64)
        left_band = _tariff(actual, left_values, capacity)
        right_band = _tariff(actual, right_values, capacity)
        pairwise.append(
            {
                "seed_left": left,
                "seed_right": right,
                "prediction_max_abs_diff_over_capacity": float(
                    np.max(np.abs(left_values - right_values), initial=0.0) / capacity
                ),
                "tariff_band_flip_rows": int((left_band != right_band).sum()),
                "tariff_band_flip_actual_mass_kwh": float(
                    actual[left_band != right_band].sum()
                ),
                "official_score_abs_diff": abs(
                    _metrics(target, actual, left_values)["official_score"]
                    - _metrics(target, actual, right_values)["official_score"]
                ),
            }
        )
    reproducibility_pass = all(
        row["prediction_max_abs_diff_over_capacity"] <= 1e-5
        and row["tariff_band_flip_rows"] == 0
        and row["official_score_abs_diff"] <= 1e-7
        for row in pairwise
    )

    raw_delta = xrfm - v3
    primary_prediction = variants["xrfm_bounded_l030_c008"]
    primary_metrics = metric_frame.loc[
        metric_frame["candidate"].eq("xrfm_bounded_l030_c008")
    ].iloc[0]
    eligible = actual >= 0.10 * capacity
    before = _tariff(actual[eligible], v3[eligible], capacity)
    after = _tariff(actual[eligible], primary_prediction[eligible], capacity)
    eligible_actual = actual[eligible]
    transitions = []
    for source in (4, 3, 0):
        for destination in (4, 3, 0):
            if source == destination:
                continue
            mask = (before == source) & (after == destination)
            transitions.append(
                {
                    "transition": f"{source}_to_{destination}",
                    "row_count": int(mask.sum()),
                    "actual_mass_kwh": float(eligible_actual[mask].sum()),
                }
            )
    transition_frame = pd.DataFrame(transitions)
    recovered = transition_frame.loc[
        transition_frame["transition"].isin(["0_to_3", "0_to_4"]),
        "actual_mass_kwh",
    ].sum()
    lost = transition_frame.loc[
        transition_frame["transition"].isin(["3_to_0", "4_to_0"]),
        "actual_mass_kwh",
    ].sum()

    seed_rows = []
    for seed in (42, 43, 44):
        bounded_seed, _ = _bounded(
            v3,
            merged[f"prediction_seed_{seed}"].to_numpy(dtype=np.float64),
            capacity=capacity,
            weight=weight,
            cap_fraction=primary_cap,
        )
        metrics = _metrics(target, actual, bounded_seed)
        seed_rows.append(
            {
                "seed": seed,
                **metrics,
                "score_delta_vs_v3": metrics["official_score"]
                - anchor_metrics["official_score"],
                "ficr_delta_vs_v3": metrics["official_ficr"]
                - anchor_metrics["official_ficr"],
            }
        )
    seed_frame = pd.DataFrame(seed_rows)
    gate = semantic["expansion_gate"]
    integrity_pass = bool(reproducibility_pass)
    promotion_pass = bool(
        primary_metrics["score_delta_vs_v3"]
        > float(gate["bounded_official_delta_min_exclusive"])
        and int((seed_frame["score_delta_vs_v3"] > 0).sum())
        >= int(gate["bounded_positive_seed_count_min"])
        and primary_metrics["ficr_delta_vs_v3"] >= float(gate["ficr_delta_min"])
        and integrity_pass
    )
    diagnostics = {
        "raw_residual_correlation_with_v3": float(
            np.corrcoef(actual - v3, actual - xrfm)[0, 1]
        ),
        "raw_prediction_correlation_with_v3": float(np.corrcoef(v3, xrfm)[0, 1]),
        "primary_cap_row_count": int((np.abs(raw_delta) > primary_cap * capacity).sum()),
        "primary_cap_row_fraction": float(
            (np.abs(raw_delta) > primary_cap * capacity).mean()
        ),
        "zero_to_three_or_four_actual_mass_kwh": float(recovered),
        "three_or_four_to_zero_actual_mass_kwh": float(lost),
        "net_zero_band_migration_actual_mass_kwh": float(recovered - lost),
    }
    summary = {
        "schema_version": 1,
        "analysis_type": "xrfm_v1_frozen_bounded_outer_evaluation",
        "status": "EVALUATION_COMPLETE_NO_SUBMISSION",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "target": target,
        "fold_id": str(merged["fold_id"].iloc[0]),
        "rows": int(len(merged)),
        "policy": {
            "blend_weight": weight,
            "primary_cap_fraction": primary_cap,
            "shadow_cap_fraction": shadow_cap,
        },
        "primary_candidate": "xrfm_bounded_l030_c008",
        "primary_result": primary_metrics.to_dict(),
        "positive_seed_count": int((seed_frame["score_delta_vs_v3"] > 0).sum()),
        "reproducibility": {
            "pass": reproducibility_pass,
            "pairwise": pairwise,
        },
        "diagnostics": diagnostics,
        "promotion_gate_pass": promotion_pass,
        "promotion_gate": gate,
        "input_sha256": {
            "anchor": file_sha256(anchor_path),
            "runtime_catalog": file_sha256(runtime_catalog),
            "semantic_catalog": file_sha256(semantic_catalog),
            "seed_predictions": {
                str(seed): file_sha256(path)
                for seed, path in zip((42, 43, 44), seed_paths, strict=True)
            },
        },
        "evaluated_prediction_sha256": hashlib.sha256(
            primary_prediction.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "submission_created": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_dir / "evaluated_predictions.csv", index=False)
    metric_frame.to_csv(output_dir / "candidate_metrics.csv", index=False)
    seed_frame.to_csv(output_dir / "seed_metrics.csv", index=False)
    transition_frame.to_csv(output_dir / "ficr_transitions.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate frozen xRFM outer pilot.")
    parser.add_argument("--target", required=True)
    parser.add_argument("--anchor-oof", type=Path, required=True)
    parser.add_argument("--seed-prediction", type=Path, nargs=3, required=True)
    parser.add_argument("--runtime-catalog", type=Path, required=True)
    parser.add_argument("--semantic-catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(
            evaluate(
                target=args.target,
                anchor_path=args.anchor_oof,
                seed_paths=args.seed_prediction,
                runtime_catalog=args.runtime_catalog,
                semantic_catalog=args.semantic_catalog,
                output_dir=args.output_dir,
            ),
            ensure_ascii=False,
        )
    )


__all__ = ["evaluate"]

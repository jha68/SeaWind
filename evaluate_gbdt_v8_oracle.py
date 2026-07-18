from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from v8_selective_external_rescue import (
    V8CandidateCatalog,
    V8Contract,
    build_discovery_help_labels,
    build_incremental_residual_help_labels,
    ficr_unit_price,
    load_v8_candidate_catalog,
    load_v8_contract,
    official_metrics_on_aligned_rows,
)
from validation_gbdt_v2 import CAPACITY_KWH


OOF_KEYS = ("target", "fold_id", "forecast_kst_dtm")
G3_FOLDS = ("G3-F1", "G3-F2", "G3-F3")
F1_FOLD = "G3-F1"
G3_TARGET = "kpx_group_3"
PHASE1A_SURVIVOR_CAP = 2
F2_FOLD = "G3-F2"
F3_FOLD = "G3-F3"
MATCHED_STAGES = ("F2", "F3")
_RESIDUAL_RUN_TO_CANDIDATE = {
    "v8_g3_residual_ext_ecmwf_det_seed42": "ecmwf_det",
    "v8_g3_residual_ext_ecmwf_det_enfo_seed42": "ecmwf_det_enfo",
}
_DIRECT_DISCOVERY_MARKERS = ("discovery_", "direct_external")

_DIRECT_RUNS: dict[str, tuple[str, tuple[str, ...]]] = {
    "gefs_mean": ("g3a_lgb_both_gefs_mean", ("gefs_mean",)),
    "gefs_spread": ("g3a_lgb_both_gefs_spread", ("gefs_spread",)),
    "kma_safe": ("g3a_lgb_both_kma_safe", ("kma_safe",)),
    "ecmwf_det": ("g3a_lgb_both_ecmwf_det", ("ecmwf_det_g3",)),
    "ecmwf_enfo": ("g3a_lgb_both_ecmwf_enfo", ("ecmwf_enfo_g3",)),
    "ecmwf_det_enfo": (
        "g3a_lgb_both_ecmwf_det_enfo",
        ("ecmwf_det_g3", "ecmwf_enfo_g3"),
    ),
}

_EXPECTED_PROVENANCE_COLUMNS = {
    "run_id",
    "target",
    "feature",
    "block_id",
    "source_id",
    "independence_family",
    "source_lineage",
    "dtype",
}
_REQUIRED_UPSTREAM_REPLAY_COLUMNS = {
    "run_id",
    "replay_state",
    "same_oof_keys",
    "same_clipping_count",
    "same_feature_schema_hash",
    "same_training_row_fingerprint",
    "prediction_correlation",
    "mean_abs_prediction_delta_kwh",
    "p99_abs_prediction_delta_kwh",
    "max_abs_prediction_delta_kwh",
    "official_score_abs_delta",
    "volume_shift_abs",
}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_numeric(frame: pd.DataFrame, column: str, label: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="raise").astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: {column} must contain only finite values")
    return values


def canonical_g3_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Return a clipped, sorted G3 OOF frame with a strict row-key contract."""

    required = {*OOF_KEYS, "actual", "prediction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing OOF columns {sorted(missing)}")

    result = frame.loc[:, [*OOF_KEYS, "actual", "prediction"]].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    if result["forecast_kst_dtm"].isna().any():
        raise ValueError(f"{label}: forecast timestamp must be non-null")
    if not result["target"].notna().all() or not result["target"].eq(G3_TARGET).all():
        raise ValueError(f"{label}: OOF must contain only target={G3_TARGET}")
    if not result["fold_id"].notna().all() or not result["fold_id"].isin(G3_FOLDS).all():
        raise ValueError(f"{label}: OOF contains an invalid G3 fold_id")
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label}: OOF keys must be unique")
    if result["forecast_kst_dtm"].duplicated().any():
        raise ValueError(f"{label}: forecast timestamp must be unique for G3 OOF")

    result["actual"] = _finite_numeric(result, "actual", label)
    supplied_prediction = _finite_numeric(result, "prediction", label)
    if (result["actual"] < 0.0).any():
        raise ValueError(f"{label}: actual must be non-negative")

    if "prediction_raw" in frame.columns:
        raw_by_index = _finite_numeric(frame, "prediction_raw", label)
        result["prediction_raw"] = raw_by_index.loc[result.index]
        expected_stored = result["prediction_raw"].clip(
            lower=0.0, upper=CAPACITY_KWH[G3_TARGET]
        )
        if not np.allclose(
            supplied_prediction.to_numpy(),
            expected_stored.to_numpy(),
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(f"{label}: stored prediction violates capacity clipping")
    else:
        result["prediction_raw"] = supplied_prediction

    result["prediction"] = result["prediction_raw"].clip(
        lower=0.0, upper=CAPACITY_KWH[G3_TARGET]
    )
    result["was_clipped"] = result["prediction"].ne(result["prediction_raw"])
    result = result.sort_values(list(OOF_KEYS)).reset_index(drop=True)
    return result.loc[
        :,
        [*OOF_KEYS, "actual", "prediction", "prediction_raw", "was_clipped"],
    ]


def _keys_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    return left.loc[:, OOF_KEYS].equals(right.loc[:, OOF_KEYS])


def audit_native_replay_compatibility(
    anchor: pd.DataFrame, replay: pd.DataFrame
) -> dict[str, object]:
    """Apply the frozen G3A exact/compatibility replay thresholds to native OOF."""

    anchor_oof = canonical_g3_oof(anchor, "V3 anchor")
    replay_oof = canonical_g3_oof(replay, "G3A native replay")
    same_oof_keys = _keys_equal(anchor_oof, replay_oof)
    same_actual = bool(
        same_oof_keys
        and np.array_equal(
            anchor_oof["actual"].to_numpy(), replay_oof["actual"].to_numpy()
        )
    )
    base: dict[str, object] = {
        "same_oof_keys": same_oof_keys,
        "same_actual": same_actual,
        "anchor_rows": int(len(anchor_oof)),
        "replay_rows": int(len(replay_oof)),
    }
    if not same_oof_keys or not same_actual:
        return {
            **base,
            "replay_status": "REPLAY_FAILED",
            "integrity_pass": False,
        }

    anchor_prediction = anchor_oof["prediction"].to_numpy(dtype=float)
    replay_prediction = replay_oof["prediction"].to_numpy(dtype=float)
    absolute_delta = np.abs(replay_prediction - anchor_prediction)
    if np.array_equal(anchor_prediction, replay_prediction):
        correlation = 1.0
    else:
        correlation = float(np.corrcoef(anchor_prediction, replay_prediction)[0, 1])
    capacity = float(CAPACITY_KWH[G3_TARGET])
    anchor_metrics = official_metrics_on_aligned_rows(anchor_oof, "prediction")
    replay_metrics = official_metrics_on_aligned_rows(replay_oof, "prediction")
    official_score_abs_delta = abs(
        float(replay_metrics["official_score"])
        - float(anchor_metrics["official_score"])
    )
    volume_shift_abs = abs(
        float(replay_prediction.mean() - anchor_prediction.mean()) / capacity
    )
    diagnostics: dict[str, object] = {
        **base,
        "prediction_correlation": correlation,
        "mean_abs_prediction_delta_kwh": float(absolute_delta.mean()),
        "p99_abs_prediction_delta_kwh": float(np.quantile(absolute_delta, 0.99)),
        "max_abs_prediction_delta_kwh": float(absolute_delta.max()),
        "mean_abs_prediction_delta_capacity_fraction": float(
            absolute_delta.mean() / capacity
        ),
        "p99_abs_prediction_delta_capacity_fraction": float(
            np.quantile(absolute_delta, 0.99) / capacity
        ),
        "max_abs_prediction_delta_capacity_fraction": float(
            absolute_delta.max() / capacity
        ),
        "official_score_abs_delta": official_score_abs_delta,
        "volume_shift_abs": volume_shift_abs,
        "anchor_official_score": float(anchor_metrics["official_score"]),
        "replay_official_score": float(replay_metrics["official_score"]),
        "anchor_clipped_rows": int(anchor_oof["was_clipped"].sum()),
        "replay_clipped_rows": int(replay_oof["was_clipped"].sum()),
    }
    exact = (
        correlation >= 0.999999
        and diagnostics["mean_abs_prediction_delta_kwh"] <= 1e-6
        and diagnostics["p99_abs_prediction_delta_kwh"] <= 1e-5
        and diagnostics["max_abs_prediction_delta_kwh"] <= 1e-4
        and official_score_abs_delta <= 1e-12
        and volume_shift_abs <= 1e-9
    )
    compatible = (
        correlation >= 0.999
        and diagnostics["mean_abs_prediction_delta_capacity_fraction"] <= 0.001
        and diagnostics["p99_abs_prediction_delta_capacity_fraction"] <= 0.005
        and diagnostics["max_abs_prediction_delta_capacity_fraction"] <= 0.02
        and official_score_abs_delta <= 0.0005
        and volume_shift_abs <= 0.01
    )
    replay_status = (
        "EXACT_REPLAY"
        if exact
        else "COMPATIBILITY_REPLAY"
        if compatible
        else "REPLAY_FAILED"
    )
    return {
        **diagnostics,
        "replay_status": replay_status,
        "integrity_pass": replay_status != "REPLAY_FAILED",
    }


def _contains_forbidden_source(*values: object) -> bool:
    normalized = (
        re.sub(r"[^a-z0-9]+", "", str(value).lower()) for value in values
    )
    return any("openmeteo" in value for value in normalized)


def audit_candidate_inventory(
    root: Path, catalog: V8CandidateCatalog
) -> pd.DataFrame:
    """Inventory the six frozen direct candidates and reject forbidden provenance."""

    root = Path(root)
    rows: list[dict[str, object]] = []
    for block in catalog.direct_blocks:
        run_spec = _DIRECT_RUNS.get(block)
        if run_spec is None:
            rows.append(
                {
                    "candidate": block,
                    "run_id": None,
                    "artifact_path": None,
                    "oof_exists": False,
                    "config_exists": False,
                    "lineage_exists": False,
                    "forbidden_source_detected": False,
                    "oof_rows": 0,
                    "audit_pass": False,
                    "disposition": "REJECTED_UNKNOWN_CANDIDATE",
                }
            )
            continue
        run_id, expected_blocks = run_spec
        artifact = root / "reports" / "artifacts" / run_id
        oof_path = artifact / "oof_predictions.parquet"
        config_path = artifact / "candidate_config.json"
        lineage_path = artifact / "feature_lineage.csv"
        common: dict[str, object] = {
            "candidate": block,
            "run_id": run_id,
            "artifact_path": str(artifact.relative_to(root)),
            "oof_exists": oof_path.is_file(),
            "config_exists": config_path.is_file(),
            "lineage_exists": lineage_path.is_file(),
            "oof_sha256": _sha256(oof_path),
            "config_sha256": _sha256(config_path),
            "lineage_sha256": _sha256(lineage_path),
        }
        if not all(
            bool(common[column])
            for column in ("oof_exists", "config_exists", "lineage_exists")
        ):
            rows.append(
                {
                    **common,
                    "forbidden_source_detected": False,
                    "oof_rows": 0,
                    "audit_pass": False,
                    "disposition": "REJECTED_MISSING_ARTIFACT",
                }
            )
            continue

        try:
            config_text = config_path.read_text(encoding="utf-8")
            config = json.loads(config_text)
            lineage = pd.read_csv(lineage_path)
        except (OSError, UnicodeError, json.JSONDecodeError, pd.errors.ParserError):
            rows.append(
                {
                    **common,
                    "forbidden_source_detected": False,
                    "oof_rows": 0,
                    "audit_pass": False,
                    "disposition": "REJECTED_UNREADABLE_PROVENANCE",
                }
            )
            continue

        forbidden = _contains_forbidden_source(
            config_text,
            *lineage.columns.tolist(),
            *lineage.astype("string").fillna("").to_numpy().ravel().tolist(),
        )
        if forbidden:
            rows.append(
                {
                    **common,
                    "forbidden_source_detected": True,
                    "oof_rows": 0,
                    "audit_pass": False,
                    "disposition": "REJECTED_FORBIDDEN_SOURCE",
                }
            )
            continue

        missing_provenance_columns = sorted(
            _EXPECTED_PROVENANCE_COLUMNS.difference(lineage.columns)
        )
        if missing_provenance_columns:
            rows.append(
                {
                    **common,
                    "forbidden_source_detected": False,
                    "missing_provenance_columns": ",".join(
                        missing_provenance_columns
                    ),
                    "oof_rows": 0,
                    "audit_pass": False,
                    "disposition": "REJECTED_PROVENANCE_SCHEMA",
                }
            )
            continue

        candidate_config = config.get("candidate", {})
        config_valid = (
            isinstance(candidate_config, dict)
            and candidate_config.get("run_id") == run_id
            and candidate_config.get("family") == "lightgbm"
            and candidate_config.get("target") == catalog.target
            and tuple(candidate_config.get("blocks", ())) == expected_blocks
        )
        lineage_valid = (
            not lineage.empty
            and _EXPECTED_PROVENANCE_COLUMNS.issubset(lineage.columns)
            and lineage["run_id"].eq(run_id).all()
            and lineage["target"].eq(catalog.target).all()
            and set(lineage["block_id"].dropna().astype(str)) == set(expected_blocks)
        )
        if not config_valid or not lineage_valid:
            rows.append(
                {
                    **common,
                    "forbidden_source_detected": False,
                    "oof_rows": 0,
                    "audit_pass": False,
                    "disposition": "REJECTED_PROVENANCE_MISMATCH",
                }
            )
            continue
        try:
            oof = canonical_g3_oof(pd.read_parquet(oof_path), run_id)
        except (OSError, ValueError, TypeError, ImportError):
            rows.append(
                {
                    **common,
                    "forbidden_source_detected": False,
                    "oof_rows": 0,
                    "audit_pass": False,
                    "disposition": "REJECTED_INVALID_OOF",
                }
            )
            continue
        rows.append(
            {
                **common,
                "forbidden_source_detected": False,
                "oof_rows": int(len(oof)),
                "oof_f1_rows": int(oof["fold_id"].eq(F1_FOLD).sum()),
                "oof_fold_count": int(oof["fold_id"].nunique()),
                "audit_pass": True,
                "disposition": "ACCEPTED_PHASE_1A_INPUT",
            }
        )
    return pd.DataFrame(rows)


def _require_exact_alignment(
    anchor: pd.DataFrame, candidate: pd.DataFrame, label: str
) -> None:
    if not _keys_equal(anchor, candidate):
        raise ValueError(f"{label}: candidate OOF keys must exactly match anchor OOF keys")
    if not np.array_equal(
        anchor["actual"].to_numpy(), candidate["actual"].to_numpy()
    ):
        raise ValueError(f"{label}: candidate actual labels must exactly match anchor")


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def screen_direct_candidates(
    anchor: pd.DataFrame,
    candidates: Mapping[str, pd.DataFrame],
    contract: V8Contract,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Screen direct G3A forecasts on F1 only and return metrics plus row labels."""

    if contract.target != G3_TARGET:
        raise ValueError("V8 direct screening requires the frozen G3 contract")
    anchor_oof = canonical_g3_oof(anchor, "anchor")
    f1_anchor = anchor_oof.loc[anchor_oof["fold_id"].eq(F1_FOLD)].reset_index(
        drop=True
    )
    if f1_anchor.empty:
        raise ValueError("anchor contains no G3-F1 discovery rows")
    capacity = float(CAPACITY_KWH[G3_TARGET])
    metric_rows: list[dict[str, object]] = []
    label_parts: list[pd.DataFrame] = []

    for candidate_name in sorted(candidates):
        candidate_oof = canonical_g3_oof(
            candidates[candidate_name], f"candidate {candidate_name}"
        )
        _require_exact_alignment(anchor_oof, candidate_oof, candidate_name)
        f1_candidate = candidate_oof.loc[
            candidate_oof["fold_id"].eq(F1_FOLD)
        ].reset_index(drop=True)
        label_input = f1_anchor.loc[:, [*OOF_KEYS, "actual"]].copy()
        label_input["capacity"] = capacity
        label_input["anchor_prediction"] = f1_anchor["prediction"].to_numpy()
        label_input["direct_external_prediction"] = f1_candidate[
            "prediction"
        ].to_numpy()
        labels = build_discovery_help_labels(label_input)
        official_hard = labels["actual"].ge(contract.official_cf_min * capacity) & labels[
            "anchor_error_rate"
        ].gt(contract.ficr_boundaries["partial"])
        labels["hard_primary"] = official_hard
        for help_column in (
            "discovery_help_vs_anchor_ficr_any",
            "discovery_help_vs_anchor_nmae_material",
            "discovery_help_vs_anchor_strong",
        ):
            labels[help_column] = labels[help_column].astype(bool) & official_hard
        labels.insert(0, "candidate", candidate_name)
        labels["anchor_ficr_unit_price"] = ficr_unit_price(
            labels["anchor_error_rate"]
        )
        labels["direct_external_ficr_unit_price"] = ficr_unit_price(
            labels["direct_external_error_rate"]
        )
        labels["ficr_migration"] = (
            labels["anchor_ficr_unit_price"].astype(str)
            + "->"
            + labels["direct_external_ficr_unit_price"].astype(str)
        )
        label_parts.append(labels)

        hard = labels["hard_primary"].astype(bool)
        hard_rows = labels.loc[hard]
        error_gain = hard_rows["discovery_error_gain_vs_anchor"].astype(float)
        improved_rows = int(error_gain.gt(0.0).sum())
        material_gain_rows = int(error_gain.ge(contract.nmae_material_gain).sum())
        material_harm_rows = int(error_gain.le(-contract.nmae_material_gain).sum())
        positive = labels["discovery_help_vs_anchor_ficr_any"].astype(bool)
        positive_rows = labels.loc[positive]
        actual_weight_denominator = float(hard_rows["actual"].sum())
        actual_weighted_error_gain = (
            float((hard_rows["actual"] * error_gain).sum())
            / actual_weight_denominator
            if actual_weight_denominator > 0.0
            else 0.0
        )
        actual_weighted_ficr_gain = (
            float(
                (
                    hard_rows["actual"]
                    * hard_rows["discovery_ficr_unit_gain_vs_anchor"]
                ).sum()
            )
            / (4.0 * actual_weight_denominator)
            if actual_weight_denominator > 0.0
            else 0.0
        )

        anchor_metrics = official_metrics_on_aligned_rows(labels, "anchor_prediction")
        direct_metrics = official_metrics_on_aligned_rows(
            labels, "direct_external_prediction"
        )
        oracle_use_external = hard & labels[
            "direct_external_error_rate"
        ].lt(labels["anchor_error_rate"])
        labels["oracle_use_external"] = oracle_use_external
        labels["oracle_prediction"] = labels["anchor_prediction"].where(
            ~oracle_use_external, labels["direct_external_prediction"]
        )
        oracle_metrics = official_metrics_on_aligned_rows(labels, "oracle_prediction")
        metric_rows.append(
            {
                "candidate": candidate_name,
                "fold_id": F1_FOLD,
                "row_count": int(len(labels)),
                "hard_rows": int(hard.sum()),
                "hard_days": int(
                    labels.loc[hard, "forecast_kst_dtm"].dt.floor("D").nunique()
                ),
                "help_positive_rows": int(positive.sum()),
                "help_positive_days": int(
                    positive_rows["forecast_kst_dtm"].dt.floor("D").nunique()
                ),
                "improved_any_rows": improved_rows,
                "improved_any_rate": _safe_rate(improved_rows, int(hard.sum())),
                "material_gain_rows": material_gain_rows,
                "material_gain_rate": _safe_rate(
                    material_gain_rows, int(hard.sum())
                ),
                "material_harm_rows": material_harm_rows,
                "material_harm_rate": _safe_rate(
                    material_harm_rows, int(hard.sum())
                ),
                "error_gain_p10": float(error_gain.quantile(0.10))
                if not error_gain.empty
                else float("nan"),
                "error_gain_median": float(error_gain.median())
                if not error_gain.empty
                else float("nan"),
                "error_gain_mean": float(error_gain.mean())
                if not error_gain.empty
                else float("nan"),
                "actual_weighted_error_gain": actual_weighted_error_gain,
                "actual_weighted_ficr_gain": actual_weighted_ficr_gain,
                "anchor_official_score": float(anchor_metrics["official_score"]),
                "direct_official_score": float(direct_metrics["official_score"]),
                "direct_official_score_delta": float(
                    direct_metrics["official_score"] - anchor_metrics["official_score"]
                ),
                "oracle_switch_rows": int(oracle_use_external.sum()),
                "oracle_portfolio_score": float(oracle_metrics["official_score"]),
                "oracle_portfolio_equivalent_gain": float(
                    oracle_metrics["official_score"] - anchor_metrics["official_score"]
                ),
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("candidate").reset_index(drop=True)
    labels = pd.concat(label_parts, ignore_index=True).sort_values(
        ["candidate", *OOF_KEYS]
    ).reset_index(drop=True)
    return metrics, labels


def select_f1_survivors(
    metrics: pd.DataFrame, contract: V8Contract
) -> dict[str, object]:
    """Select at most two candidates from F1 evidence; later folds are ignored."""

    required = {
        "candidate",
        "fold_id",
        "help_positive_rows",
        "help_positive_days",
        "oracle_portfolio_equivalent_gain",
        "actual_weighted_error_gain",
        "error_gain_mean",
        "actual_weighted_ficr_gain",
        "material_gain_rate",
        "material_harm_rate",
    }
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"selection metrics missing columns: {sorted(missing)}")
    f1 = metrics.loc[metrics["fold_id"].eq(F1_FOLD), list(required)].copy()
    if f1["candidate"].duplicated().any():
        raise ValueError("selection metrics contain duplicate G3-F1 candidates")
    numeric_columns = [
        "help_positive_rows",
        "help_positive_days",
        "oracle_portfolio_equivalent_gain",
        "actual_weighted_error_gain",
        "error_gain_mean",
        "actual_weighted_ficr_gain",
        "material_gain_rate",
        "material_harm_rate",
    ]
    for column in numeric_columns:
        f1[column] = pd.to_numeric(f1[column], errors="raise")
        if not np.isfinite(f1[column].to_numpy(dtype=float)).all():
            raise ValueError(f"selection metric {column} must be finite")

    high_value = f1["oracle_portfolio_equivalent_gain"].ge(
        contract.discovery_oracle_gain_min
    )
    frequency_eligible = (
        high_value
        & f1["help_positive_rows"].ge(contract.discovery_min_rows)
        & f1["help_positive_days"].ge(contract.discovery_min_days)
    )
    opening_gates_pass = (
        f1["error_gain_mean"].gt(0.0)
        & f1["actual_weighted_ficr_gain"].gt(0.0)
        & f1["material_gain_rate"].gt(f1["material_harm_rate"])
    )
    eligible = frequency_eligible & opening_gates_pass
    ranked = f1.loc[eligible].sort_values(
        [
            "oracle_portfolio_equivalent_gain",
            "help_positive_rows",
            "actual_weighted_error_gain",
            "candidate",
        ],
        ascending=[False, False, False, True],
    )
    survivors = ranked["candidate"].astype(str).head(PHASE1A_SURVIVOR_CAP).tolist()
    if survivors:
        status = "PROMOTE_F1_SURVIVORS"
    elif bool((frequency_eligible & ~opening_gates_pass).any()):
        status = "FAILED_OPENING_GATES_HIGH_VALUE"
    elif bool(high_value.any()):
        status = "INSUFFICIENT_FREQUENCY_HIGH_VALUE"
    else:
        status = "NO_MATERIAL_ORACLE_VALUE"
    return {
        "status": status,
        "selection_fold": F1_FOLD,
        "promote_to_phase_1b": bool(survivors),
        "survivors": survivors,
        "survivor_cap": PHASE1A_SURVIVOR_CAP,
        "evaluated_f1_candidates": int(len(f1)),
        "high_value_candidates": int(high_value.sum()),
        "frequency_eligible_candidates": int(frequency_eligible.sum()),
        "opening_gate_pass_candidates": int(opening_gates_pass.sum()),
        "eligible_candidates": int(eligible.sum()),
        "thresholds": {
            "min_positive_rows": int(contract.discovery_min_rows),
            "min_positive_days": int(contract.discovery_min_days),
            "oracle_gain_min": float(contract.discovery_oracle_gain_min),
        },
    }


def _canonical_matched_residual_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {
        *OOF_KEYS,
        "stage",
        "actual",
        "anchor_prediction",
        "prediction",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing matched residual columns {sorted(missing)}")
    forbidden = sorted(
        column
        for column in frame.columns
        if any(marker in column for marker in _DIRECT_DISCOVERY_MARKERS)
    )
    if forbidden:
        raise ValueError(
            f"{label}: direct discovery columns are prohibited: {forbidden}"
        )
    keep = [
        *OOF_KEYS,
        "stage",
        "actual",
        "anchor_prediction",
        "prediction",
    ]
    if "run_id" in frame.columns:
        keep.insert(0, "run_id")
    result = frame.loc[:, keep].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    if result["forecast_kst_dtm"].isna().any():
        raise ValueError(f"{label}: forecast timestamp must be non-null")
    if not result["target"].notna().all() or not result["target"].eq(G3_TARGET).all():
        raise ValueError(f"{label}: matched residual OOF must be G3-only")
    expected_fold = result["stage"].map({"F2": F2_FOLD, "F3": F3_FOLD})
    if (
        result["stage"].isna().any()
        or not result["stage"].isin(MATCHED_STAGES).all()
        or not result["fold_id"].eq(expected_fold).all()
    ):
        raise ValueError(f"{label}: matched rows must contain only aligned F2/F3 stages")
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label}: matched residual OOF keys must be unique")
    for column in ("actual", "anchor_prediction", "prediction"):
        result[column] = _finite_numeric(result, column, label)
    capacity = float(CAPACITY_KWH[G3_TARGET])
    result["anchor_prediction"] = result["anchor_prediction"].clip(0.0, capacity)
    result["prediction"] = result["prediction"].clip(0.0, capacity)
    if "run_id" in result.columns:
        run_ids = result["run_id"].dropna().astype(str).unique().tolist()
        if len(run_ids) != 1:
            raise ValueError(f"{label}: run_id must be one non-null constant")
    return result.sort_values(list(OOF_KEYS)).reset_index(drop=True)


def _matched_candidate_name(external: pd.DataFrame) -> tuple[str, str]:
    if "run_id" not in external.columns:
        raise ValueError("external matched residual frame requires run_id provenance")
    run_ids = external["run_id"].dropna().astype(str).unique().tolist()
    if len(run_ids) != 1:
        raise ValueError("external matched residual run_id must be one non-null constant")
    run_id = run_ids[0]
    candidate = _RESIDUAL_RUN_TO_CANDIDATE.get(run_id)
    if candidate is None:
        prefix = "v8_g3_residual_ext_"
        suffix = "_seed42"
        if not (run_id.startswith(prefix) and run_id.endswith(suffix)):
            raise ValueError(f"unknown matched external residual run_id: {run_id}")
        candidate = run_id[len(prefix) : -len(suffix)]
    return candidate, run_id


def _matched_pair_fingerprint(frame: pd.DataFrame) -> str:
    columns = [
        *OOF_KEYS,
        "actual",
        "anchor_prediction",
        "base_only_residual_prediction",
        "external_residual_prediction",
    ]
    hashed = pd.util.hash_pandas_object(frame.loc[:, columns], index=False)
    return hashlib.sha256(hashed.to_numpy(dtype="uint64").tobytes()).hexdigest()


def _metric_prefix(metrics: Mapping[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}


def _matched_stage_metrics(
    labels: pd.DataFrame,
    *,
    candidate: str,
    stage: str,
    stage_role: str,
    contract: V8Contract,
) -> dict[str, object]:
    anchor_metrics = official_metrics_on_aligned_rows(labels, "anchor_prediction")
    base_metrics = official_metrics_on_aligned_rows(
        labels, "base_only_residual_prediction"
    )
    external_metrics = official_metrics_on_aligned_rows(
        labels, "external_residual_prediction"
    )
    hard = labels["hard_primary"].astype(bool)
    hard_rows = labels.loc[hard]
    hard_actual = hard_rows["actual"].astype(float)
    hard_actual_sum = float(hard_actual.sum())
    gain = hard_rows["incremental_external_error_gain_vs_base_only"].astype(float)
    material_help = gain.ge(contract.nmae_material_gain)
    material_harm = gain.le(-contract.nmae_material_gain)
    migration_value = float(hard_rows["incremental_ficr_gain_mass"].sum())
    weighted_gain = (
        float((hard_actual * gain).sum()) / hard_actual_sum
        if hard_actual_sum > 0.0
        else 0.0
    )
    return {
        "candidate": candidate,
        "stage": stage,
        "stage_role": stage_role,
        "row_count": int(len(labels)),
        "official_rows": int(labels["official"].sum()),
        "hard_rows": int(hard.sum()),
        "hard_actual_mass": hard_actual_sum,
        "actual_weighted_error_gain": weighted_gain,
        "incremental_ficr_migration_net_value": migration_value,
        "material_help_rows": int(material_help.sum()),
        "material_harm_rows": int(material_harm.sum()),
        "material_help_actual_mass": float(hard_actual.loc[material_help].sum()),
        "material_harm_actual_mass": float(hard_actual.loc[material_harm].sum()),
        **_metric_prefix(anchor_metrics, "anchor"),
        **_metric_prefix(base_metrics, "base_only"),
        **_metric_prefix(external_metrics, "external"),
        "external_minus_base_official_score_delta": float(
            external_metrics["official_score"] - base_metrics["official_score"]
        ),
        "external_minus_base_one_minus_nmae_delta": float(
            external_metrics["official_one_minus_nmae"]
            - base_metrics["official_one_minus_nmae"]
        ),
        "external_minus_base_ficr_delta": float(
            external_metrics["official_ficr"] - base_metrics["official_ficr"]
        ),
    }


def evaluate_matched_residual_pairs(
    anchor: pd.DataFrame,
    base_only: pd.DataFrame,
    external: pd.DataFrame,
    contract: V8Contract,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build F2/F3 deployment labels and row-pooled matched metrics."""

    if contract.target != G3_TARGET:
        raise ValueError("V8 matched residual evaluation requires the frozen G3 contract")
    for label, frame in (("anchor", anchor), ("base-only", base_only), ("external", external)):
        forbidden = sorted(
            column
            for column in frame.columns
            if any(marker in column for marker in _DIRECT_DISCOVERY_MARKERS)
        )
        if forbidden:
            raise ValueError(f"{label}: direct discovery columns are prohibited: {forbidden}")
    candidate, external_run_id = _matched_candidate_name(external)
    base_run_ids = base_only.get("run_id", pd.Series(dtype="object")).dropna().astype(str).unique().tolist()
    if base_run_ids != ["v8_g3_residual_base_only_seed42"]:
        raise ValueError("base-only matched residual run_id is not the frozen seed42 control")

    anchor_oof = canonical_g3_oof(anchor, "matched anchor")
    anchor_oof = anchor_oof.loc[
        anchor_oof["fold_id"].isin((F2_FOLD, F3_FOLD))
    ].reset_index(drop=True)
    base_oof = _canonical_matched_residual_oof(base_only, "base-only")
    external_oof = _canonical_matched_residual_oof(external, "external")
    if not _keys_equal(anchor_oof, base_oof) or not _keys_equal(anchor_oof, external_oof):
        raise ValueError("matched residual OOF keys must exactly match the anchor")
    if not (
        np.array_equal(anchor_oof["actual"].to_numpy(), base_oof["actual"].to_numpy())
        and np.array_equal(anchor_oof["actual"].to_numpy(), external_oof["actual"].to_numpy())
    ):
        raise ValueError("matched residual actual values must exactly match the anchor")
    if not (
        np.allclose(
            anchor_oof["prediction"].to_numpy(),
            base_oof["anchor_prediction"].to_numpy(),
            rtol=0.0,
            atol=1e-9,
        )
        and np.allclose(
            anchor_oof["prediction"].to_numpy(),
            external_oof["anchor_prediction"].to_numpy(),
            rtol=0.0,
            atol=1e-9,
        )
    ):
        raise ValueError("matched residual anchor predictions must exactly match")

    labels = anchor_oof.loc[:, [*OOF_KEYS, "actual"]].copy()
    labels["stage"] = labels["fold_id"].map({F2_FOLD: "F2", F3_FOLD: "F3"})
    labels["stage_role"] = labels["stage"].map(
        {"F2": "selection", "F3": "held_out"}
    )
    labels["capacity"] = float(CAPACITY_KWH[G3_TARGET])
    # Use the residual artifact's lossless parquet value after accepting only
    # sub-nanowatt-hour CSV serialization noise in the canonical anchor.
    labels["anchor_prediction"] = base_oof["anchor_prediction"].to_numpy()
    labels["base_only_residual_prediction"] = base_oof["prediction"].to_numpy()
    labels["external_residual_prediction"] = external_oof["prediction"].to_numpy()
    labels["external_residual_source"] = "matched_external_residual"
    labels = build_incremental_residual_help_labels(labels)
    labels["official"] = labels["actual"].ge(
        contract.official_cf_min * labels["capacity"]
    )
    labels["hard_primary"] = labels["official"] & labels["anchor_error_rate"].gt(
        contract.ficr_boundaries["partial"]
    )
    for column in (
        "incremental_external_help_vs_base_only_ficr_any",
        "incremental_external_help_vs_base_only_nmae_material",
        "incremental_external_help_vs_base_only_strong",
    ):
        labels[column] = labels[column].astype(bool) & labels["hard_primary"]
    labels["incremental_ficr_gain_mass"] = (
        labels["actual"] * labels["incremental_ficr_unit_gain"]
    ).where(labels["hard_primary"], 0.0)
    labels.insert(0, "candidate", candidate)
    labels["base_only_run_id"] = base_run_ids[0]
    labels["external_run_id"] = external_run_id
    labels["contract_sha256"] = contract.config_sha256
    fingerprint = _matched_pair_fingerprint(labels)
    labels["matched_pair_fingerprint"] = fingerprint

    metric_rows: list[dict[str, object]] = []
    for stage, role in (("F2", "selection"), ("F3", "held_out")):
        stage_labels = labels.loc[labels["stage"].eq(stage)].copy()
        if stage_labels.empty:
            raise ValueError(f"matched residual pair contains no {stage} rows")
        metric_rows.append(
            _matched_stage_metrics(
                stage_labels,
                candidate=candidate,
                stage=stage,
                stage_role=role,
                contract=contract,
            )
        )
    metric_rows.append(
        _matched_stage_metrics(
            labels,
            candidate=candidate,
            stage="F2_F3_DESCRIPTIVE",
            stage_role="descriptive_only",
            contract=contract,
        )
    )
    metrics = pd.DataFrame(metric_rows)
    metrics["contract_sha256"] = contract.config_sha256
    metrics["matched_pair_fingerprint"] = fingerprint
    metrics["base_only_run_id"] = base_run_ids[0]
    metrics["external_run_id"] = external_run_id
    return labels.sort_values(["candidate", *OOF_KEYS]).reset_index(drop=True), metrics


def select_phase2_survivors(
    f1_metrics: pd.DataFrame,
    f2_metrics: pd.DataFrame,
    contract: V8Contract,
) -> dict[str, object]:
    """Freeze one F2-selected survivor; legacy first argument is intentionally ignored."""

    del f1_metrics
    required = {
        "candidate",
        "stage",
        "stage_role",
        "external_minus_base_official_score_delta",
        "actual_weighted_error_gain",
        "incremental_ficr_migration_net_value",
        "material_help_actual_mass",
        "material_harm_actual_mass",
    }
    missing = required.difference(f2_metrics.columns)
    if missing:
        raise ValueError(f"Phase 2 selection metrics missing columns: {sorted(missing)}")
    selection = f2_metrics.loc[
        f2_metrics["stage"].eq("F2") & f2_metrics["stage_role"].eq("selection"),
        list(required),
    ].copy()
    if selection.empty:
        raise ValueError("Phase 2 selection requires F2 selection evidence")
    if selection["candidate"].duplicated().any():
        raise ValueError("Phase 2 selection contains duplicate F2 candidates")
    numeric = sorted(required.difference({"candidate", "stage", "stage_role"}))
    for column in numeric:
        selection[column] = pd.to_numeric(selection[column], errors="raise")
        if not np.isfinite(selection[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Phase 2 selection metric {column} must be finite")
    gates = (
        selection["external_minus_base_official_score_delta"].ge(0.0)
        & selection["actual_weighted_error_gain"].gt(0.0)
        & selection["incremental_ficr_migration_net_value"].gt(0.0)
        & selection["material_help_actual_mass"].gt(
            selection["material_harm_actual_mass"]
        )
    )
    ranked = selection.loc[gates].sort_values(
        [
            "external_minus_base_official_score_delta",
            "incremental_ficr_migration_net_value",
            "actual_weighted_error_gain",
            "candidate",
        ],
        ascending=[False, False, False, True],
    )
    candidates = ranked["candidate"].astype(str).tolist()
    payload: dict[str, object] = {
        "version": "gbdt_v8_phase2_survivors_v1",
        "status": (
            "PHASE2_OPEN_SINGLE_F2_SURVIVOR"
            if candidates
            else "PHASE2_CLOSED_NO_ELIGIBLE_SURVIVOR"
        ),
        "selection_stage": "F2",
        "selection_role": "selection",
        "phase2_opened": bool(candidates),
        "selected_for_f3": candidates[0] if candidates else None,
        "exploratory_next_lineage": candidates[1] if len(candidates) > 1 else None,
        "eligible_candidates": candidates,
        "evaluated_candidates": int(len(selection)),
        "gates": {
            "external_minus_base_official_score_delta_min": 0.0,
            "actual_weighted_error_gain_strictly_positive": True,
            "incremental_ficr_migration_net_value_strictly_positive": True,
            "material_help_actual_mass_must_exceed_harm": True,
        },
        "contract_sha256": contract.config_sha256,
        "f3_evidence_used": False,
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    payload["selection_sha256"] = hashlib.sha256(encoded).hexdigest()
    return payload


def _read_oof_path(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def run_phase1b_matched_residual_evaluation(
    root: Path,
    *,
    anchor_path: Path | None = None,
    external_run_ids: tuple[str, ...] = tuple(_RESIDUAL_RUN_TO_CANDIDATE),
) -> dict[str, object]:
    """Evaluate the three local matched residual artifacts and persist canonical evidence."""

    root = Path(root).resolve()
    contract = load_v8_contract(root / "configs" / "gbdt_v8_hard_row_contract.json")
    base_path = (
        root
        / "reports"
        / "artifacts"
        / "v8_g3_residual_base_only_seed42"
        / "oof_predictions.parquet"
    )
    if anchor_path is None:
        anchor_path = (
            root / "reports" / "artifacts" / "gbdt_weighted_ensemble_v3" / "oof_predictions.csv"
        )
    anchor_path = Path(anchor_path)
    anchor_source = _read_oof_path(anchor_path)
    if "target" in anchor_source.columns:
        anchor_source = anchor_source.loc[anchor_source["target"].eq(G3_TARGET)].copy()
    base = pd.read_parquet(base_path)
    label_parts: list[pd.DataFrame] = []
    metric_parts: list[pd.DataFrame] = []
    input_hashes: dict[str, str | None] = {
        "anchor_oof_sha256": _sha256(anchor_path),
        "base_only_oof_sha256": _sha256(base_path),
    }
    for run_id in external_run_ids:
        if run_id not in _RESIDUAL_RUN_TO_CANDIDATE:
            raise ValueError(f"external run is outside the frozen Task 4 catalog: {run_id}")
        external_path = root / "reports" / "artifacts" / run_id / "oof_predictions.parquet"
        external = pd.read_parquet(external_path)
        labels, metrics = evaluate_matched_residual_pairs(
            anchor_source, base, external, contract
        )
        oof_sha = _sha256(external_path)
        labels["anchor_oof_sha256"] = input_hashes["anchor_oof_sha256"]
        labels["base_only_oof_sha256"] = input_hashes["base_only_oof_sha256"]
        labels["external_oof_sha256"] = oof_sha
        metrics["anchor_oof_sha256"] = input_hashes["anchor_oof_sha256"]
        metrics["base_only_oof_sha256"] = input_hashes["base_only_oof_sha256"]
        metrics["external_oof_sha256"] = oof_sha
        input_hashes[f"{run_id}_oof_sha256"] = oof_sha
        label_parts.append(labels)
        metric_parts.append(metrics)
    labels = pd.concat(label_parts, ignore_index=True).sort_values(
        ["candidate", *OOF_KEYS]
    ).reset_index(drop=True)
    metrics = pd.concat(metric_parts, ignore_index=True).sort_values(
        ["candidate", "stage"]
    ).reset_index(drop=True)
    selection = select_phase2_survivors(
        metrics.loc[metrics["stage"].eq("F3")], metrics, contract
    )

    analysis = root / "reports" / "analysis_runs"
    configs = root / "configs"
    analysis.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)
    labels_path = analysis / "gbdt_v8_incremental_residual_help_labels.parquet"
    metrics_path = analysis / "gbdt_v8_paired_residual_metrics.csv"
    survivors_path = configs / "gbdt_v8_phase2_survivors.json"
    status_path = analysis / "gbdt_v8_phase1b_status.json"
    labels.to_parquet(labels_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    survivors_path.write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    status = {
        "version": "gbdt_v8_phase1b_status_v1",
        "status": selection["status"],
        "selection_sha256": selection["selection_sha256"],
        "selected_for_f3": selection["selected_for_f3"],
        "exploratory_next_lineage": selection["exploratory_next_lineage"],
        "f2_is_sole_selection_evidence": True,
        "f3_is_held_out_descriptive": True,
        "pooled_f2_f3_is_descriptive_only": True,
        "input_hashes": input_hashes,
        "artifacts": {
            "labels": str(labels_path.relative_to(root)),
            "metrics": str(metrics_path.relative_to(root)),
            "survivors": str(survivors_path.relative_to(root)),
        },
    }
    status_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    status["artifacts_sha256"] = {
        "labels": _sha256(labels_path),
        "metrics": _sha256(metrics_path),
        "survivors": _sha256(survivors_path),
        "status": _sha256(status_path),
    }
    return {
        "selection": selection,
        "labels": labels,
        "metrics": metrics,
        "paths": {
            "labels": labels_path,
            "metrics": metrics_path,
            "survivors": survivors_path,
            "status": status_path,
        },
        "hashes": status["artifacts_sha256"],
    }


def _hard_row_ficr_migration(labels: pd.DataFrame) -> pd.DataFrame:
    required = {
        "candidate",
        "fold_id",
        "actual",
        "hard_primary",
        "anchor_ficr_unit_price",
        "direct_external_ficr_unit_price",
    }
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"discovery labels missing migration columns: {sorted(missing)}")
    hard = labels.loc[labels["hard_primary"].astype(bool)].copy()
    columns = [
        "candidate",
        "fold_id",
        "anchor_ficr_unit_price",
        "direct_external_ficr_unit_price",
        "ficr_migration",
        "row_count",
        "actual_sum",
        "ficr_unit_gain_sum",
        "actual_weighted_ficr_gain_mass",
    ]
    if hard.empty:
        return pd.DataFrame(columns=columns)
    hard["ficr_migration"] = (
        hard["anchor_ficr_unit_price"].astype(int).astype(str)
        + "->"
        + hard["direct_external_ficr_unit_price"].astype(int).astype(str)
    )
    hard["ficr_unit_gain"] = (
        hard["direct_external_ficr_unit_price"]
        - hard["anchor_ficr_unit_price"]
    )
    hard["actual_weighted_ficr_gain_mass"] = (
        hard["actual"] * hard["ficr_unit_gain"]
    )
    migration = (
        hard.groupby(
            [
                "candidate",
                "fold_id",
                "anchor_ficr_unit_price",
                "direct_external_ficr_unit_price",
                "ficr_migration",
            ],
            as_index=False,
            sort=True,
        )
        .agg(
            row_count=("actual", "size"),
            actual_sum=("actual", "sum"),
            ficr_unit_gain_sum=("ficr_unit_gain", "sum"),
            actual_weighted_ficr_gain_mass=(
                "actual_weighted_ficr_gain_mass",
                "sum",
            ),
        )
        .loc[:, columns]
    )
    return migration


def persist_phase0_phase1a_evidence(
    root: Path,
    *,
    integrity: Mapping[str, object],
    inventory: pd.DataFrame,
    metrics: pd.DataFrame,
    labels: pd.DataFrame,
) -> dict[str, Path]:
    """Overwrite the five canonical Phase 0/1A evidence artifacts."""

    root = Path(root)
    analysis_root = root / "reports" / "analysis_runs"
    analysis_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "integrity": analysis_root / "gbdt_v8_integrity_audit.json",
        "inventory": analysis_root / "gbdt_v8_candidate_inventory.csv",
        "metrics": analysis_root / "gbdt_v8_hard_row_oracle_metrics.csv",
        "migration": analysis_root / "gbdt_v8_hard_row_oracle_migration.csv",
        "labels": analysis_root / "gbdt_v8_discovery_help_labels.parquet",
    }
    if "help_label_source" not in labels.columns or not (
        labels["help_label_source"].notna().all()
        and labels["help_label_source"].eq("direct_external_forecast").all()
    ):
        raise ValueError(
            "Phase 1A labels must declare help_label_source=direct_external_forecast"
        )
    if "detector_target_eligible" not in labels.columns or not (
        labels["detector_target_eligible"].notna().all()
        and ~labels["detector_target_eligible"].astype(bool).any()
    ):
        raise ValueError(
            "Phase 1A labels must declare detector_target_eligible=false"
        )
    if "fold_id" not in labels.columns or not labels["fold_id"].eq(F1_FOLD).all():
        raise ValueError("Phase 1A labels must contain only G3-F1 rows")

    migration = _hard_row_ficr_migration(labels)
    integrity_text = json.dumps(
        dict(integrity),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    paths["integrity"].write_text(integrity_text, encoding="utf-8")
    inventory.to_csv(paths["inventory"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    migration.to_csv(paths["migration"], index=False)
    labels.to_parquet(paths["labels"], index=False)
    return paths


def _oof_key_fingerprint(frame: pd.DataFrame) -> str:
    normalized = frame.loc[:, OOF_KEYS].copy()
    normalized["forecast_kst_dtm"] = normalized["forecast_kst_dtm"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    payload = normalized.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_phase0_failure(
    root: Path, integrity: Mapping[str, object], inventory: pd.DataFrame
) -> dict[str, Path]:
    analysis_root = Path(root) / "reports" / "analysis_runs"
    analysis_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "integrity": analysis_root / "gbdt_v8_integrity_audit.json",
        "inventory": analysis_root / "gbdt_v8_candidate_inventory.csv",
    }
    for stale_name in (
        "gbdt_v8_hard_row_oracle_metrics.csv",
        "gbdt_v8_hard_row_oracle_migration.csv",
        "gbdt_v8_discovery_help_labels.parquet",
    ):
        (analysis_root / stale_name).unlink(missing_ok=True)
    paths["integrity"].write_text(
        json.dumps(
            dict(integrity),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    inventory.to_csv(paths["inventory"], index=False)
    return paths


def _reconcile_upstream_replay_evidence(
    root: Path, prediction_audit: Mapping[str, object]
) -> dict[str, object]:
    result = dict(prediction_audit)
    prediction_status = str(result["replay_status"])
    result["prediction_replay_status"] = prediction_status
    upstream_path = (
        Path(root)
        / "reports"
        / "analysis_runs"
        / "gbdt_g3_version_a_replay_metrics.csv"
    )
    if not upstream_path.is_file():
        result["upstream_replay_status"] = "MISSING_UPSTREAM_REPLAY_EVIDENCE"
        result["replay_status"] = "REPLAY_FAILED"
        result["integrity_pass"] = False
        return result
    result["upstream_replay_evidence_path"] = str(upstream_path.relative_to(root))
    result["upstream_replay_evidence_sha256"] = _sha256(upstream_path)
    try:
        upstream = pd.read_csv(upstream_path)
    except (OSError, pd.errors.ParserError):
        upstream = pd.DataFrame()
    missing_columns = sorted(_REQUIRED_UPSTREAM_REPLAY_COLUMNS.difference(upstream))
    if missing_columns:
        result["upstream_replay_status"] = "INVALID_UPSTREAM_EVIDENCE"
        result["missing_upstream_columns"] = missing_columns
        result["replay_status"] = "REPLAY_FAILED"
        result["integrity_pass"] = False
        return result
    matching = upstream.loc[
        upstream["run_id"].eq("g3a_lgb_native_replay")
    ].reset_index(drop=True)
    if len(matching) != 1:
        result["upstream_replay_status"] = "INVALID_UPSTREAM_EVIDENCE"
        result["replay_status"] = "REPLAY_FAILED"
        result["integrity_pass"] = False
        return result

    row = matching.iloc[0]
    upstream_status = str(row.get("replay_state", "INVALID_UPSTREAM_EVIDENCE"))
    def strict_true(value: object) -> bool:
        return bool(
            isinstance(value, (bool, np.bool_))
            and bool(value)
            or isinstance(value, str)
            and value.strip().lower() == "true"
        )

    upstream_integrity_flags_pass = all(
        strict_true(row[column])
        for column in (
            "same_oof_keys",
            "same_clipping_count",
            "same_feature_schema_hash",
            "same_training_row_fingerprint",
        )
    )
    diagnostics_match = True
    for column in (
        "prediction_correlation",
        "mean_abs_prediction_delta_kwh",
        "p99_abs_prediction_delta_kwh",
        "max_abs_prediction_delta_kwh",
        "official_score_abs_delta",
        "volume_shift_abs",
    ):
        diagnostics_match = diagnostics_match and bool(
            np.isclose(
                float(row[column]),
                float(result[column]),
                rtol=0.0,
                atol=1e-12,
            )
        )
    upstream_pass = (
        upstream_integrity_flags_pass
        and diagnostics_match
        and upstream_status in {"EXACT_REPLAY", "COMPATIBILITY_REPLAY"}
    )
    result["upstream_replay_status"] = upstream_status
    result["upstream_diagnostics_match"] = diagnostics_match
    if not bool(result["integrity_pass"]) or not upstream_pass:
        result["replay_status"] = "REPLAY_FAILED"
        result["integrity_pass"] = False
    elif (
        prediction_status == "COMPATIBILITY_REPLAY"
        or upstream_status == "COMPATIBILITY_REPLAY"
    ):
        result["replay_status"] = "COMPATIBILITY_REPLAY"
    else:
        result["replay_status"] = "EXACT_REPLAY"
    return result


def run_phase0_phase1a(root: Path) -> dict[str, object]:
    """Audit existing G3A artifacts, then execute the permitted F1-only screen."""

    root = Path(root).resolve()
    contract_path = root / "configs" / "gbdt_v8_hard_row_contract.json"
    catalog_path = root / "configs" / "gbdt_v8_external_candidate_catalog.json"
    contract = load_v8_contract(contract_path)
    catalog = load_v8_candidate_catalog(catalog_path)
    inventory = audit_candidate_inventory(root, catalog)

    anchor_path = (
        root
        / "open"
        / "lgb_spatial_l1_mixed_a225_b025_v3_models"
        / "oof_predictions.csv"
    )
    native_path = (
        root
        / "reports"
        / "artifacts"
        / "g3a_lgb_native_replay"
        / "oof_predictions.parquet"
    )
    anchor_source = pd.read_csv(anchor_path)
    if "target" in anchor_source.columns:
        anchor_source = anchor_source.loc[anchor_source["target"].eq(G3_TARGET)].copy()
    native_source = pd.read_parquet(native_path)
    anchor = canonical_g3_oof(anchor_source, "V3 G3 anchor")
    native = canonical_g3_oof(native_source, "G3A native replay")
    replay_audit = _reconcile_upstream_replay_evidence(
        root, audit_native_replay_compatibility(anchor, native)
    )

    candidates: dict[str, pd.DataFrame] = {}
    candidate_alignment: list[dict[str, object]] = []
    for block in catalog.direct_blocks:
        run_id, _ = _DIRECT_RUNS[block]
        path = (
            root
            / "reports"
            / "artifacts"
            / run_id
            / "oof_predictions.parquet"
        )
        if not path.is_file():
            candidate_alignment.append(
                {
                    "candidate": block,
                    "run_id": run_id,
                    "same_oof_keys": False,
                    "same_actual": False,
                    "alignment_pass": False,
                }
            )
            continue
        try:
            candidate = canonical_g3_oof(pd.read_parquet(path), run_id)
        except (OSError, ValueError, TypeError, ImportError):
            candidate_alignment.append(
                {
                    "candidate": block,
                    "run_id": run_id,
                    "same_oof_keys": False,
                    "same_actual": False,
                    "alignment_pass": False,
                }
            )
            continue
        same_keys = _keys_equal(native, candidate)
        same_actual = bool(
            same_keys
            and np.array_equal(
                native["actual"].to_numpy(), candidate["actual"].to_numpy()
            )
        )
        alignment_pass = same_keys and same_actual
        candidate_alignment.append(
            {
                "candidate": block,
                "run_id": run_id,
                "same_oof_keys": same_keys,
                "same_actual": same_actual,
                "alignment_pass": alignment_pass,
                "row_count": int(len(candidate)),
                "clipped_rows": int(candidate["was_clipped"].sum()),
                "oof_key_fingerprint": _oof_key_fingerprint(candidate),
            }
        )
        if alignment_pass:
            candidates[block] = candidate

    inventory_pass = bool(
        len(inventory) == len(catalog.direct_blocks)
        and inventory["audit_pass"].fillna(False).astype(bool).all()
    )
    alignment_pass = bool(
        len(candidate_alignment) == len(catalog.direct_blocks)
        and all(bool(row["alignment_pass"]) for row in candidate_alignment)
    )
    phase0_pass = bool(
        replay_audit["integrity_pass"] and inventory_pass and alignment_pass
    )
    integrity: dict[str, object] = {
        "version": "gbdt_v8_integrity_audit_v1",
        "target": contract.target,
        "fold_schema": contract.fold_schema,
        "contract_sha256": contract.config_sha256,
        "candidate_catalog_sha256": catalog.catalog_sha256,
        "phase0_status": "PASS" if phase0_pass else "FAIL",
        "phase1a_executed": False,
        "forbidden_open_meteo_detected": bool(
            inventory["forbidden_source_detected"].fillna(False).astype(bool).any()
        ),
        "anchor": {
            "path": str(anchor_path.relative_to(root)),
            "sha256": _sha256(anchor_path),
            "row_count": int(len(anchor)),
            "f1_rows": int(anchor["fold_id"].eq(F1_FOLD).sum()),
            "timestamp_unique": bool(~anchor["forecast_kst_dtm"].duplicated().any()),
            "clipped_rows": int(anchor["was_clipped"].sum()),
            "oof_key_fingerprint": _oof_key_fingerprint(anchor),
        },
        "native_replay": {
            "path": str(native_path.relative_to(root)),
            "sha256": _sha256(native_path),
            **replay_audit,
        },
        "candidate_inventory": {
            "expected_candidates": int(len(catalog.direct_blocks)),
            "accepted_candidates": int(
                inventory["audit_pass"].fillna(False).astype(bool).sum()
            ),
            "inventory_pass": inventory_pass,
        },
        "candidate_alignment": candidate_alignment,
    }
    if not phase0_pass:
        paths = _write_phase0_failure(root, integrity, inventory)
        return {
            "phase0_status": "FAIL",
            "phase1a_executed": False,
            "selection": None,
            "paths": paths,
        }

    metrics, labels = screen_direct_candidates(native, candidates, contract)
    selection = select_f1_survivors(metrics, contract)
    integrity["phase1a_executed"] = True
    integrity["phase1a"] = {
        "selection": selection,
        "metric_rows": int(len(metrics)),
        "discovery_label_rows": int(len(labels)),
        "discovery_label_fold": F1_FOLD,
        "help_label_source": "direct_external_forecast",
        "detector_target_eligible": False,
    }
    paths = persist_phase0_phase1a_evidence(
        root,
        integrity=integrity,
        inventory=inventory,
        metrics=metrics,
        labels=labels,
    )
    return {
        "phase0_status": "PASS",
        "phase1a_executed": True,
        "selection": selection,
        "paths": paths,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GBDT V8 Phase 0 integrity and Phase 1A direct audit"
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_phase0_phase1a(args.root)
    summary = {
        "phase0_status": result["phase0_status"],
        "phase1a_executed": result["phase1a_executed"],
        "selection": result["selection"],
        "paths": {key: str(path) for key, path in result["paths"].items()},
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False))


__all__ = [
    "audit_candidate_inventory",
    "audit_native_replay_compatibility",
    "canonical_g3_oof",
    "persist_phase0_phase1a_evidence",
    "run_phase0_phase1a",
    "screen_direct_candidates",
    "select_f1_survivors",
]


if __name__ == "__main__":
    main()

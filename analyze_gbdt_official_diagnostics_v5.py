from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_gbdt_monthly_residual_diagnostics_v4 import (
    OOF_KEYS,
    _build_weather_context,
    _discover_validation_runs,
    audit_oof,
    classify_family,
    normalize_oof,
)
from diagnostics_gbdt_v5 import (
    apply_frozen_policy,
    conditional_residual_correlation,
    daily_official_ficr_loss,
    family_winner_map,
    ficr_class_disagreement,
    generation_decomposition,
    official_top_days,
    official_year_month,
)
from metrics_gbdt_v5 import (
    ERROR_BAND_LABELS,
    FROZEN_V5_CONSTANTS,
    actual_weighted_migration,
    error_rate_band,
    ficr_class,
    optimistic_boundary_gain_ceiling,
    reconcile_migration_delta,
    summarize_cap_recovery,
    summarize_directional_boundary_mass,
    summarize_official_metrics,
)
from report_results import write_strict_json
from validation_gbdt_v2 import CAPACITY_KWH
from validation_gbdt_v3 import FOLD_SCHEMA_VERSION, oof_key_fingerprint


RUN_ID = "gbdt_official_ficr_diagnostics_v5"
EXPECTED_ANCHOR_FINGERPRINT = "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
CORE_RUN_IDS = (
    "gbdt_weighted_ensemble_v3",
    "cat_spatial_mae_genw_a225_v3",
    "lgb_spatial_l1_mixed_a225_b025_v3",
    "xgb_spatial_abs_genw_a225_v3",
)
PEAK_COHORTS = (
    ("kpx_group_1", "2023-12"),
    ("kpx_group_1", "2024-01"),
    ("kpx_group_2", "2023-12"),
    ("kpx_group_2", "2024-01"),
    ("kpx_group_3", "2023-11"),
    ("kpx_group_3", "2024-01"),
)

OUTPUT_SCHEMAS: dict[str, tuple[str, ...]] = {
    "gbdt_v5_official_year_month.csv": (
        "run_id", "family", "target", "year_month", "official_rows", "official_nmae",
        "official_one_minus_nmae", "official_ficr", "official_score", "capacity_normalized_bias", "actual_mass",
    ),
    "gbdt_v5_ficr_buckets.csv": (
        "target", "year_month", "error_band", "correction_direction", "ficr_class", "row_count", "actual_mass", "actual_weighted_share",
    ),
    "gbdt_v5_recoverable_ficr_mass.csv": (
        "target", "cohort", "cap_fraction", "correction_direction", "transition", "recoverable_rows",
        "recoverable_actual_mass", "recoverable_value", "oracle_gain_under_cap", "recoverable_probability", "expected_recoverable_value",
    ),
    "gbdt_v5_directional_boundary_mass.csv": (
        "target", "cohort", "band", "error_direction", "correction_direction", "row_count", "actual_mass", "actual_weighted_share",
    ),
    "gbdt_v5_cap_recovery.csv": (
        "target", "cohort", "cap_fraction", "correction_direction", "transition", "recoverable_rows",
        "recoverable_actual_mass", "recoverable_value", "oracle_gain_under_cap", "recoverable_probability", "expected_recoverable_value",
    ),
    "gbdt_v5_ficr_migration.csv": (
        "target", "cohort", "cap_fraction", "before_class", "after_class", "row_count", "actual_mass", "settlement_delta_value", "ficr_delta",
    ),
    "gbdt_v5_official_top_days.csv": (
        "target", "year_month", "date", "official_rows", "actual_mass", "absolute_error_sum", "ficr_loss_value", "rank",
    ),
    "gbdt_v5_official_generation_decomposition.csv": (
        "target", "cohort", "baseline_mode", "focus_rows", "baseline_rows", "focus_actual_mass", "baseline_actual_mass",
        "focus_error_rate", "baseline_error_rate", "observed_delta", "composition_effect", "within_bin_effect", "reconciliation_error", "matching_features",
    ),
    "gbdt_v5_baseline_sensitivity.csv": (
        "target", "cohort", "baseline_mode", "composition_share", "within_bin_share", "reconciliation_error",
    ),
    "gbdt_v5_peak_cohort_drilldowns.csv": (
        "target", "cohort", "official_rows", "actual_mass", "capacity_normalized_bias", "le_4_mass", "4_to_6_mass",
        "6_to_8_mass", "8_to_10_mass", "10_to_15_mass", "15_to_20_mass", "gt_20_mass", "optimistic_boundary_gain_ceiling",
    ),
    "gbdt_v5_conditional_correlation.csv": (
        "cohort", "target", "run_a", "run_b", "rows", "residual_correlation",
    ),
    "gbdt_v5_ficr_class_disagreement.csv": (
        "cohort", "target", "run_a", "run_b", "official_rows", "class_disagreement_rows", "class_disagreement_rate", "actual_weighted_disagreement",
    ),
    "gbdt_v5_family_winners.csv": (
        "cohort", "target", "winner_family", "winner_score", "runner_up_family", "runner_up_score",
    ),
}


@dataclass
class Phase01Result:
    inventory: pd.DataFrame
    tables: dict[str, pd.DataFrame]
    summary: dict[str, Any]
    metric_contract: dict[str, Any]
    report: str


def load_anchor_oof(root: Path, anchor_run_id: str) -> pd.DataFrame:
    run_path = Path(root) / "reports/runs" / f"{anchor_run_id}.json"
    payload = json.loads(run_path.read_text(encoding="utf-8"))
    prediction_path = Path(root) / str(payload["validation_predictions_path"])
    anchor = normalize_oof(prediction_path)
    fingerprint = oof_key_fingerprint(anchor[OOF_KEYS])
    anchor.attrs["oof_key_fingerprint"] = fingerprint
    if anchor_run_id == "gbdt_weighted_ensemble_v3":
        if len(anchor) != 48_265:
            raise ValueError(f"Frozen anchor row count changed: {len(anchor)}")
        if fingerprint != EXPECTED_ANCHOR_FINGERPRINT:
            raise ValueError(f"Frozen anchor fingerprint changed: {fingerprint}")
    return anchor


def discover_compatible_runs(root: Path, anchor: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for run_path in sorted((Path(root) / "reports/runs").glob("*.json")):
        try:
            payload = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        validation = payload.get("validation_deviation") or {}
        prediction_path = payload.get("validation_predictions_path")
        run_id = payload.get("run_id")
        if validation.get("available") is not True or not prediction_path or not run_id:
            continue
        path = Path(root) / str(prediction_path)
        status, reason = "compatible", ""
        row_count = 0
        if not path.exists():
            status, reason = "missing_artifact", f"validation OOF missing: {prediction_path}"
        else:
            try:
                candidate = normalize_oof(path)
                audit_oof(candidate, anchor)
                row_count = len(candidate)
            except (OSError, TypeError, ValueError) as error:
                status, reason = "excluded", str(error)
        rows.append(
            {
                "run_id": run_id,
                "family": classify_family(run_id),
                "validation_predictions_path": str(prediction_path),
                "status": status,
                "reason": reason,
                "row_count": row_count,
            }
        )
    return pd.DataFrame(rows).sort_values("run_id").reset_index(drop=True)


def _load_run(root: Path, inventory: pd.DataFrame, run_id: str) -> pd.DataFrame:
    record = inventory.loc[(inventory["run_id"] == run_id) & (inventory["status"] == "compatible")]
    if len(record) != 1:
        raise ValueError(f"Compatible run not found: {run_id}")
    return normalize_oof(Path(root) / str(record.iloc[0]["validation_predictions_path"]))


def _official_year_month_all(root: Path, inventory: pd.DataFrame) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []
    for record in inventory.loc[inventory["status"] == "compatible"].to_dict("records"):
        frame = normalize_oof(Path(root) / str(record["validation_predictions_path"]))
        table = official_year_month(frame)
        table.insert(0, "family", record["family"])
        table.insert(0, "run_id", record["run_id"])
        outputs.append(table)
    result = pd.concat(outputs, ignore_index=True)
    return result.loc[:, OUTPUT_SCHEMAS["gbdt_v5_official_year_month.csv"]]


def _anchor_context(root: Path, anchor: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    context = anchor.copy()
    context["capacity"] = context["target"].map(CAPACITY_KWH).astype(float)
    context["year_month"] = context["forecast_kst_dtm"].dt.strftime("%Y-%m")
    context["date"] = context["forecast_kst_dtm"].dt.strftime("%Y-%m-%d")
    context["signed_error_rate"] = (context["prediction"] - context["actual"]) / context["capacity"]
    context["absolute_error_rate"] = context["signed_error_rate"].abs()
    context["is_official"] = context["actual"] >= 0.10 * context["capacity"]
    weather_status: dict[str, Any] = {"available": False, "reason": "source unavailable"}
    try:
        weather = _build_weather_context(Path(root), context)
    except (OSError, TypeError, ValueError) as error:
        weather = None
        weather_status = {"available": False, "reason": str(error)}
    if weather is not None:
        weather_status = {
            "available": True,
            "reason": None,
            "missing_nwp_rows": int(weather.attrs.get("missing_nwp_rows", 0)),
            "missing_scada_rows": int(weather.attrs.get("missing_scada_rows", 0)),
        }
        context = context.merge(
            weather[
                [
                    *OOF_KEYS,
                    "gfs_local_wind",
                    "ldaps_local_wind",
                    "nwp_disagreement",
                    "scada_wind_speed",
                    "high_scada_wind",
                    "high_nwp_disagreement",
                ]
            ],
            on=OOF_KEYS,
            how="left",
            validate="one_to_one",
        )
        wind_bin = pd.cut(context["gfs_local_wind"], [-np.inf, 5, 8, 12, np.inf], labels=False).fillna(-1).astype(int)
        gap_bin = pd.cut(context["nwp_disagreement"], [-np.inf, 1, 3, 6, np.inf], labels=False).fillna(-1).astype(int)
        context["weather_regime"] = "w" + wind_bin.astype(str) + "_d" + gap_bin.astype(str)
    else:
        context["gfs_local_wind"] = np.nan
        context["ldaps_local_wind"] = np.nan
        context["nwp_disagreement"] = np.nan
        context["scada_wind_speed"] = np.nan
        context["high_scada_wind"] = False
        context["high_nwp_disagreement"] = False
        context["weather_regime"] = "not_available"

    stopped_path = Path(root) / "reports/analysis_runs/scada_stopped_classifier_v2_audit_predictions.csv"
    if stopped_path.exists():
        stopped = pd.read_csv(stopped_path, encoding="utf-8-sig")
        stopped["forecast_kst_dtm"] = pd.to_datetime(stopped["forecast_kst_dtm"])
        context = context.merge(
            stopped[[*OOF_KEYS, "predicted_label", "predicted_probability"]].rename(
                columns={"predicted_label": "stopped_proxy", "predicted_probability": "stopped_probability"}
            ),
            on=OOF_KEYS,
            how="left",
            validate="one_to_one",
        )
    else:
        context["stopped_proxy"] = np.nan
        context["stopped_probability"] = np.nan
    return context, weather_status


def _cohort_name(target: str, year_month: str) -> str:
    return f"{target}:{year_month}"


def _cohort_frames(context: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    result = [("all_official", context.loc[context["is_official"]].copy())]
    for target, year_month in PEAK_COHORTS:
        name = _cohort_name(target, year_month)
        result.append((name, context.loc[context["is_official"] & context["target"].eq(target) & context["year_month"].eq(year_month)].copy()))
    return result


def _ficr_buckets(context: pd.DataFrame) -> pd.DataFrame:
    official = context.loc[context["is_official"]].copy()
    official["error_band"] = error_rate_band(official["absolute_error_rate"].to_numpy()).astype(str)
    official["correction_direction"] = np.where(official["signed_error_rate"] > 0, "down", "up")
    official["ficr_class"] = ficr_class(official["absolute_error_rate"].to_numpy())
    grouped = official.groupby(["target", "year_month", "error_band", "correction_direction", "ficr_class"], as_index=False, observed=True).agg(
        row_count=("actual", "size"), actual_mass=("actual", "sum")
    )
    totals = grouped.groupby(["target", "year_month"])["actual_mass"].transform("sum")
    grouped["actual_weighted_share"] = grouped["actual_mass"] / totals
    return grouped.loc[:, OUTPUT_SCHEMAS["gbdt_v5_ficr_buckets.csv"]]


def _directional_and_recovery(context: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    directional_parts: list[pd.DataFrame] = []
    recovery_parts: list[pd.DataFrame] = []
    migration_parts: list[pd.DataFrame] = []
    for cohort, frame in _cohort_frames(context):
        if frame.empty:
            continue
        directional = summarize_directional_boundary_mass(frame)
        directional.insert(1, "cohort", cohort)
        directional_parts.append(directional)
        recovery = summarize_cap_recovery(frame, (0.01, 0.02, 0.03))
        recovery["cohort"] = cohort
        recovery_parts.append(recovery)
        for target, target_frame in frame.groupby("target", sort=True):
            for cap in (0.01, 0.02, 0.03):
                after = apply_frozen_policy(
                    target_frame,
                    {"kind": "oracle", "target": target, "cap_fraction": cap},
                )
                migration = actual_weighted_migration(target_frame, after)
                migration["cohort"] = cohort
                migration["cap_fraction"] = cap
                migration["ficr_delta"] = reconcile_migration_delta(target_frame, after)
                migration_parts.append(migration)
    directional = pd.concat(directional_parts, ignore_index=True)
    directional = directional.loc[:, OUTPUT_SCHEMAS["gbdt_v5_directional_boundary_mass.csv"]]
    recovery = pd.concat(recovery_parts, ignore_index=True)
    recovery = recovery.loc[:, OUTPUT_SCHEMAS["gbdt_v5_cap_recovery.csv"]]
    migration = pd.concat(migration_parts, ignore_index=True)
    migration = migration.loc[:, OUTPUT_SCHEMAS["gbdt_v5_ficr_migration.csv"]]
    return directional, recovery, migration


def _generation_tables(context: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for target, year_month in PEAK_COHORTS:
        mask = context["target"].eq(target) & context["year_month"].eq(year_month) & context["is_official"]
        analysis = context.loc[context["target"].eq(target) & context["is_official"]].copy()
        local_mask = analysis.index.isin(context.index[mask])
        for mode in ("same_fold_other_months", "cold_season", "same_calendar_month_cross_fold", "matched_cf_weather"):
            try:
                values = generation_decomposition(analysis, pd.Series(local_mask, index=analysis.index), mode)
                values["target"] = target
                values["cohort"] = _cohort_name(target, year_month)
                values["matching_features"] = "|".join(values["matching_features"])
                rows.append(values)
            except ValueError:
                continue
    decomposition = pd.DataFrame(rows)
    decomposition = decomposition.loc[:, OUTPUT_SCHEMAS["gbdt_v5_official_generation_decomposition.csv"]]
    sensitivity = decomposition[["target", "cohort", "baseline_mode", "observed_delta", "composition_effect", "within_bin_effect", "reconciliation_error"]].copy()
    denominator = sensitivity["observed_delta"].abs().replace(0.0, np.nan)
    sensitivity["composition_share"] = sensitivity["composition_effect"] / denominator
    sensitivity["within_bin_share"] = sensitivity["within_bin_effect"] / denominator
    sensitivity = sensitivity.loc[:, OUTPUT_SCHEMAS["gbdt_v5_baseline_sensitivity.csv"]]
    return decomposition, sensitivity


def _peak_drilldowns(context: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target, year_month in PEAK_COHORTS:
        cohort = context.loc[context["is_official"] & context["target"].eq(target) & context["year_month"].eq(year_month)].copy()
        if cohort.empty:
            continue
        cohort["error_band"] = error_rate_band(cohort["absolute_error_rate"].to_numpy()).astype(str)
        mass = cohort.groupby("error_band", observed=True)["actual"].sum().to_dict()
        row: dict[str, object] = {
            "target": target,
            "cohort": _cohort_name(target, year_month),
            "official_rows": int(len(cohort)),
            "actual_mass": float(cohort["actual"].sum()),
            "capacity_normalized_bias": float(cohort["signed_error_rate"].mean()),
            "optimistic_boundary_gain_ceiling": optimistic_boundary_gain_ceiling(cohort),
        }
        for band in ERROR_BAND_LABELS:
            row[f"{band}_mass"] = float(mass.get(band, 0.0))
        rows.append(row)
    return pd.DataFrame(rows).loc[:, OUTPUT_SCHEMAS["gbdt_v5_peak_cohort_drilldowns.csv"]]


def _core_tables(root: Path, inventory: pd.DataFrame, context: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    key_context = context[[*OOF_KEYS, "year_month", "is_official", "absolute_error_rate", "high_scada_wind", "stopped_proxy"]].copy()
    key_context["hard_peak"] = False
    for target, year_month in PEAK_COHORTS:
        key_context.loc[key_context["target"].eq(target) & key_context["year_month"].eq(year_month), "hard_peak"] = True
    key_context["near_6"] = key_context["absolute_error_rate"].between(0.055, 0.070, inclusive="both")
    key_context["near_8"] = key_context["absolute_error_rate"].between(0.075, 0.100, inclusive="both")
    parts = []
    for run_id in CORE_RUN_IDS:
        frame = _load_run(root, inventory, run_id).merge(key_context, on=OOF_KEYS, how="left", validate="one_to_one")
        frame["run_id"] = run_id
        frame["family"] = classify_family(run_id)
        parts.append(frame)
    core = pd.concat(parts, ignore_index=True)
    masks = {
        "all_official": core["is_official"].fillna(False),
        "hard_peak": core["is_official"].fillna(False) & core["hard_peak"].fillna(False),
        "near_6": core["is_official"].fillna(False) & core["near_6"].fillna(False),
        "near_8": core["is_official"].fillna(False) & core["near_8"].fillna(False),
        "high_wind": core["is_official"].fillna(False) & core["high_scada_wind"].fillna(False),
        "stopped_proxy": core["is_official"].fillna(False) & core["stopped_proxy"].eq(1),
    }
    correlations = conditional_residual_correlation(core, masks)
    disagreement_parts = []
    for cohort, mask in masks.items():
        subset = core.loc[mask].copy()
        if subset.empty:
            continue
        table = ficr_class_disagreement(subset)
        table.insert(0, "cohort", cohort)
        disagreement_parts.append(table)
    disagreement = pd.concat(disagreement_parts, ignore_index=True)
    winners = family_winner_map(core, masks)
    return (
        correlations.loc[:, OUTPUT_SCHEMAS["gbdt_v5_conditional_correlation.csv"]],
        disagreement.loc[:, OUTPUT_SCHEMAS["gbdt_v5_ficr_class_disagreement.csv"]],
        winners.loc[:, OUTPUT_SCHEMAS["gbdt_v5_family_winners.csv"]],
    )


def build_phase01(root: Path, anchor_run_id: str = "gbdt_weighted_ensemble_v3") -> Phase01Result:
    root = Path(root).resolve()
    anchor = load_anchor_oof(root, anchor_run_id)
    inventory = discover_compatible_runs(root, anchor)
    compatible = inventory.loc[inventory["status"] == "compatible"]
    if len(inventory) != 60 or len(compatible) != 58:
        raise RuntimeError(
            f"Expected 60 discovered / 58 recomputable runs, found {len(inventory)} / {len(compatible)}"
        )
    context, weather_status = _anchor_context(root, anchor)
    year_month = _official_year_month_all(root, inventory)
    buckets = _ficr_buckets(context)
    directional, recovery, migration = _directional_and_recovery(context)
    decomposition, sensitivity = _generation_tables(context)
    drilldowns = _peak_drilldowns(context)
    correlations, disagreements, winners = _core_tables(root, inventory, context)
    top_days = official_top_days(anchor, top_n=5).loc[:, OUTPUT_SCHEMAS["gbdt_v5_official_top_days.csv"]]
    tables = {
        "gbdt_v5_official_year_month.csv": year_month,
        "gbdt_v5_ficr_buckets.csv": buckets,
        "gbdt_v5_recoverable_ficr_mass.csv": recovery.copy(),
        "gbdt_v5_directional_boundary_mass.csv": directional,
        "gbdt_v5_cap_recovery.csv": recovery,
        "gbdt_v5_ficr_migration.csv": migration,
        "gbdt_v5_official_top_days.csv": top_days,
        "gbdt_v5_official_generation_decomposition.csv": decomposition,
        "gbdt_v5_baseline_sensitivity.csv": sensitivity,
        "gbdt_v5_peak_cohort_drilldowns.csv": drilldowns,
        "gbdt_v5_conditional_correlation.csv": correlations,
        "gbdt_v5_ficr_class_disagreement.csv": disagreements,
        "gbdt_v5_family_winners.csv": winners,
    }
    anchor_metrics = {
        target: summarize_official_metrics(anchor.loc[anchor["target"] == target])
        for target in sorted(anchor["target"].unique())
    }
    metric_contract = {
        "contract_version": "gbdt_v5_official_ficr_r3",
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "canonical_oof_rows": len(anchor),
        "canonical_oof_key_fingerprint": anchor.attrs["oof_key_fingerprint"],
        "official_rule": "actual >= 0.10 * capacity",
        "ficr_classes": {"inside_6": 4, "between_6_and_8": 3, "outside_8": 0},
        "error_bands": list(ERROR_BAND_LABELS),
        "cap_grid": [0.01, 0.02, 0.03],
        "clipping": "clip(prediction + capped_delta, 0, capacity)",
        "constants": FROZEN_V5_CONSTANTS,
    }
    summary = {
        "run_id": RUN_ID,
        "phase": "0-1",
        "data_quality": {
            "status": "PASS" if inventory["status"].eq("compatible").all() else "WARN",
            "discovered_run_count": int(len(inventory)),
            "compatible_run_count": int(inventory["status"].eq("compatible").sum()),
            "excluded_run_count": int(inventory["status"].eq("excluded").sum()),
            "missing_artifact_count": int(inventory["status"].eq("missing_artifact").sum()),
            "missing_artifact_runs": inventory.loc[
                inventory["status"].eq("missing_artifact"), "run_id"
            ].tolist(),
            "canonical_oof_rows": int(len(anchor)),
            "canonical_oof_key_fingerprint": anchor.attrs["oof_key_fingerprint"],
        },
        "anchor_metrics": anchor_metrics,
        "peak_cohorts": drilldowns.to_dict("records"),
        "weather_context": weather_status,
        "temporal_availability": {
            "G1_G2": "partial winter transfer: 2023-01/02 -> 2023-12/2024-01/02",
            "G3": "NOT_AVAILABLE for cross-winter; forward seasonal stability only",
        },
        "artifact_rows": {name: int(len(table)) for name, table in tables.items()},
    }
    report = _render_report(summary, drilldowns)
    return Phase01Result(inventory, tables, summary, metric_contract, report)


def _render_report(summary: dict[str, Any], drilldowns: pd.DataFrame) -> str:
    lines = [
        "# GBDT V5 Phase 0~1 Official/FiCR 진단",
        "",
        f"- 발견 run: {summary['data_quality']['discovered_run_count']}",
        f"- 원본 OOF 재검산 가능 run: {summary['data_quality']['compatible_run_count']}",
        f"- 원본 OOF 누락 run: {summary['data_quality']['missing_artifact_count']} (WARN)",
        f"- canonical OOF rows: {summary['data_quality']['canonical_oof_rows']:,}",
        f"- key fingerprint: `{summary['data_quality']['canonical_oof_key_fingerprint']}`",
        "- G1/G2 temporal evidence: partial winter transfer만 가능",
        "- G3 cross-winter: NOT_AVAILABLE, forward seasonal stability만 사용",
        "",
        "## Peak cohort boundary audit",
        "",
    ]
    for row in drilldowns.to_dict("records"):
        lines.append(
            f"- {row['cohort']}: bias={row['capacity_normalized_bias']:+.4f}, "
            f"8~10% actual mass={row['8_to_10_mass']:.1f}, "
            f"optimistic boundary gain ceiling={row['optimistic_boundary_gain_ceiling']:.6f}"
        )
    lines.extend(
        [
            "",
            "## 해석 계약",
            "",
            "- SCADA는 원인 감사용 teacher signal이며 inference feature가 아니다.",
            "- Phase 2 detector는 cap·방향별 recoverable failure를 inference-safe feature로 탐지해야 한다.",
            "- 현재 결과만으로 Phase 3 학습을 허가하지 않는다.",
        ]
    )
    return "\n".join(lines) + "\n"


def publish_phase01(result: Phase01Result, root: Path, run_id: str = RUN_ID) -> None:
    root = Path(root).resolve()
    analysis_dir = root / "reports/analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in result.tables.items():
        expected = list(OUTPUT_SCHEMAS[filename])
        if list(table.columns) != expected:
            raise ValueError(f"{filename} schema mismatch: {list(table.columns)}")
        table.to_csv(analysis_dir / filename, index=False, encoding="utf-8-sig")
    write_strict_json(analysis_dir / "gbdt_v5_metric_contract.json", result.metric_contract)
    write_strict_json(analysis_dir / f"{run_id}.json", result.summary)
    (root / "reports/gbdt_official_ficr_diagnostics_v5_report_ko.md").write_text(result.report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish GBDT V5 Phase 0~1 official/FiCR diagnostics")
    parser.add_argument("--anchor-run-id", default="gbdt_weighted_ensemble_v3")
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_phase01(args.workspace, args.anchor_run_id)
    publish_phase01(result, args.workspace, args.run_id)
    print(json.dumps(result.summary["data_quality"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

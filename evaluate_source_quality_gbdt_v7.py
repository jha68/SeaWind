from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from source_quality_gbdt_v7 import (
    AVAILABILITY_ARTIFACT_COLUMNS,
    AVAILABILITY_REQUIRED_COLUMNS,
    FORECAST_TIMESTAMP_COLUMN,
    contract_config_sha256,
)
from validation_gbdt_v2 import CAPACITY_KWH
from validation_gbdt_v3 import FoldDefinition, rolling_fold_definitions


ROUTE_BOTH_USABLE = "BOTH_USABLE"
ROUTE_LDAPS_UNAVAILABLE = "LDAPS_UNAVAILABLE"
ROUTE_GFS_UNAVAILABLE = "GFS_UNAVAILABLE"
ROUTE_BOTH_UNAVAILABLE = "BOTH_UNAVAILABLE"
ROUTE_MISSING_AVAILABILITY_EVIDENCE = "MISSING_AVAILABILITY_EVIDENCE"
MISSING_ROUTES = (
    ROUTE_LDAPS_UNAVAILABLE,
    ROUTE_GFS_UNAVAILABLE,
    ROUTE_BOTH_UNAVAILABLE,
)

INSUFFICIENT_NATURAL = "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE"
INSUFFICIENT_CONFIRMATORY = "SAFETY_ONLY_INSUFFICIENT_CONFIRMATORY_EVIDENCE"
PROMOTION_READY = "PROMOTION_EVIDENCE_READY"

MIN_TOTAL_DAYS = 30
MIN_TOTAL_ROWS = 200
MIN_CONFIRMATORY_DAYS = 10
MIN_CONFIRMATORY_ROWS = 60
MIN_CONFIRMATORY_ACTUAL_MASS_FRACTION = 0.005

COVERAGE_COLUMNS = (
    "target",
    "route",
    "fold",
    "year_month",
    "official_rows",
    "distinct_days",
    "actual_mass",
    "target_fold_actual_mass",
    "actual_mass_fraction",
)


def _strict_json_loads(content: bytes, source: Path) -> dict[str, object]:
    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite JSON constant {value}")

    try:
        payload = json.loads(content.decode("utf-8"), parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid strict JSON contract {source}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Phase 0A contract must be a JSON object: {source}")
    return payload


def _strict_json_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"Phase 0B decision is not strict JSON: {error}") from error
    return (serialized + "\n").encode("utf-8")


def load_frozen_phase0a_contract(path: Path) -> dict[str, object]:
    """Load and validate the immutable strict-JSON Phase 0A contract."""

    path = Path(path)
    payload = _strict_json_loads(path.read_bytes(), path)
    expected = contract_config_sha256(payload)
    if payload.get("config_sha256") != expected:
        raise ValueError("Phase 0A config_sha256 does not match contract content")
    availability_hash = payload.get("availability_sha256")
    if not isinstance(availability_hash, str) or len(availability_hash) != 64:
        raise ValueError("Phase 0A contract lacks a valid availability_sha256")
    return payload


def _kst_naive(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return parsed


def attach_oof_fold_roles(
    rows: pd.DataFrame,
    fold_definitions: Sequence[FoldDefinition],
) -> pd.DataFrame:
    """Attach each target's frozen rolling-fold evaluation role without duplication."""

    required = {"target", FORECAST_TIMESTAMP_COLUMN}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError("fold-role rows are missing columns: " + ", ".join(sorted(missing)))
    result = rows.copy()
    forecast = _kst_naive(result[FORECAST_TIMESTAMP_COLUMN])
    result[FORECAST_TIMESTAMP_COLUMN] = forecast
    result["fold_id"] = "pre_oof"
    result["fold"] = "pre_oof"
    assigned = pd.Series(False, index=result.index)
    for definition in fold_definitions:
        mask = (
            result["target"].astype(str).eq(definition.target)
            & forecast.ge(definition.valid_start)
            & forecast.lt(definition.valid_end)
        )
        if (assigned & mask).any():
            raise ValueError("overlapping target-specific OOF fold definitions")
        result.loc[mask, "fold_id"] = definition.fold_id
        result.loc[mask, "fold"] = definition.fold_id.rsplit("-", 1)[-1]
        assigned |= mask
    return result


def classify_raw_route(
    *,
    gfs_state: object,
    gfs_cutoff_ok: object,
    ldaps_state: object,
    ldaps_cutoff_ok: object,
) -> str:
    """Classify a raw deterministic route; only cutoff-safe `usable` is usable."""

    gfs_cutoff_safe = isinstance(gfs_cutoff_ok, (bool, np.bool_)) and bool(
        gfs_cutoff_ok
    )
    ldaps_cutoff_safe = isinstance(ldaps_cutoff_ok, (bool, np.bool_)) and bool(
        ldaps_cutoff_ok
    )
    known_states = {"usable", "degraded", "unusable"}
    if (
        str(gfs_state) not in known_states
        or str(ldaps_state) not in known_states
        or not isinstance(gfs_cutoff_ok, (bool, np.bool_))
        or not isinstance(ldaps_cutoff_ok, (bool, np.bool_))
    ):
        return ROUTE_MISSING_AVAILABILITY_EVIDENCE
    gfs_usable = str(gfs_state) in {"usable", "degraded"} and gfs_cutoff_safe
    ldaps_usable = (
        str(ldaps_state) in {"usable", "degraded"} and ldaps_cutoff_safe
    )
    if gfs_usable and ldaps_usable:
        return ROUTE_BOTH_USABLE
    if gfs_usable:
        return ROUTE_LDAPS_UNAVAILABLE
    if ldaps_usable:
        return ROUTE_GFS_UNAVAILABLE
    return ROUTE_BOTH_UNAVAILABLE


def _route_rows_from_availability(availability: pd.DataFrame) -> pd.DataFrame:
    keys = ["target", FORECAST_TIMESTAMP_COLUMN]
    required = {*keys, "source", "source_state", "cutoff_ok"}
    missing = required.difference(availability.columns)
    if missing:
        raise ValueError(
            "Phase 0A availability is missing routing columns: "
            + ", ".join(sorted(missing))
        )
    working = availability.copy()
    if "split" in working:
        working = working.loc[working["split"].astype(str).eq("train")]
    working[FORECAST_TIMESTAMP_COLUMN] = _kst_naive(working[FORECAST_TIMESTAMP_COLUMN])
    working["source"] = working["source"].astype(str).str.upper()
    working = working.loc[working["source"].isin(("GFS", "LDAPS"))]
    duplicate_key = [*keys, "source"]
    if working.duplicated(duplicate_key, keep=False).any():
        raise ValueError("Phase 0A availability contains duplicate target/source rows")

    states = working.pivot(index=keys, columns="source", values="source_state").reindex(
        columns=["GFS", "LDAPS"]
    )
    cutoffs = working.pivot(index=keys, columns="source", values="cutoff_ok").reindex(
        columns=["GFS", "LDAPS"]
    )
    output = states.rename(
        columns={"GFS": "gfs_state", "LDAPS": "ldaps_state"}
    ).join(
        cutoffs.rename(
            columns={"GFS": "gfs_cutoff_ok", "LDAPS": "ldaps_cutoff_ok"}
        )
    )
    output = output.reset_index()
    output["route"] = [
        classify_raw_route(
            gfs_state=row.gfs_state,
            gfs_cutoff_ok=row.gfs_cutoff_ok,
            ldaps_state=row.ldaps_state,
            ldaps_cutoff_ok=row.ldaps_cutoff_ok,
        )
        for row in output.itertuples(index=False)
    ]
    return output.sort_values(keys, kind="stable").reset_index(drop=True)


def _labels_long(labels: pd.DataFrame, capacities: Mapping[str, float]) -> pd.DataFrame:
    timestamp_column = (
        FORECAST_TIMESTAMP_COLUMN
        if FORECAST_TIMESTAMP_COLUMN in labels.columns
        else "kst_dtm"
        if "kst_dtm" in labels.columns
        else None
    )
    if timestamp_column is None:
        raise ValueError("labels lack kst_dtm/forecast_kst_dtm")
    missing_targets = sorted(set(capacities).difference(labels.columns))
    if missing_targets:
        raise ValueError("labels are missing targets: " + ", ".join(missing_targets))
    canonical = labels.loc[:, [timestamp_column, *capacities]].copy()
    canonical = canonical.rename(columns={timestamp_column: FORECAST_TIMESTAMP_COLUMN})
    canonical[FORECAST_TIMESTAMP_COLUMN] = _kst_naive(
        canonical[FORECAST_TIMESTAMP_COLUMN]
    )
    if canonical[FORECAST_TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError("labels contain duplicate forecast timestamps")
    return canonical.melt(
        id_vars=[FORECAST_TIMESTAMP_COLUMN],
        value_vars=list(capacities),
        var_name="target",
        value_name="actual",
    )


def official_coverage(
    rows: pd.DataFrame,
    labels: pd.DataFrame,
    capacities: Mapping[str, float],
) -> pd.DataFrame:
    """Join raw routing rows to labels and retain only official-evaluation rows."""

    required = {"target", FORECAST_TIMESTAMP_COLUMN, "route"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError("coverage rows are missing columns: " + ", ".join(sorted(missing)))
    routes = rows.copy()
    routes[FORECAST_TIMESTAMP_COLUMN] = _kst_naive(routes[FORECAST_TIMESTAMP_COLUMN])
    keys = ["target", FORECAST_TIMESTAMP_COLUMN]
    if routes.duplicated(keys).any():
        raise ValueError("coverage rows contain duplicate target/timestamp keys")
    route_targets = sorted(set(routes["target"].astype(str)))
    unknown_targets = sorted(set(route_targets).difference(capacities))
    if unknown_targets:
        raise ValueError("coverage rows contain unknown targets: " + ", ".join(unknown_targets))
    selected_capacities = {
        target: capacity
        for target, capacity in capacities.items()
        if target in labels.columns
    }
    missing_route_labels = sorted(set(route_targets).difference(selected_capacities))
    if missing_route_labels:
        raise ValueError(
            "labels are missing route targets: " + ", ".join(missing_route_labels)
        )
    merged = _labels_long(labels, selected_capacities).merge(
        routes,
        on=keys,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    merged["route"] = merged["route"].fillna(
        ROUTE_MISSING_AVAILABILITY_EVIDENCE
    )
    merged["actual"] = pd.to_numeric(merged["actual"], errors="coerce")
    merged["capacity"] = merged["target"].map(capacities).astype(float)
    finite = np.isfinite(merged["actual"]) & np.isfinite(merged["capacity"])
    official = finite & merged["actual"].ge(0.10 * merged["capacity"])
    result = merged.loc[official].copy()
    result["date"] = result[FORECAST_TIMESTAMP_COLUMN].dt.strftime("%Y-%m-%d")
    result["year_month"] = result[FORECAST_TIMESTAMP_COLUMN].dt.strftime("%Y-%m")
    return result.sort_values(keys, kind="stable").reset_index(drop=True)


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if np.isfinite(parsed) else default


def _safe_int(value: object, default: int = 0) -> int:
    parsed = _safe_float(value, float(default))
    return int(parsed) if parsed >= 0 else default


def classify_missingness_evidence(summary: Mapping[str, Any]) -> str:
    """Apply the frozen overall and F2/F3 evidence minima fail-closed."""

    if (
        _safe_int(summary.get("total_days")) < MIN_TOTAL_DAYS
        or _safe_int(summary.get("total_rows")) < MIN_TOTAL_ROWS
    ):
        return INSUFFICIENT_NATURAL
    for fold in ("F2", "F3"):
        fold_summary = summary.get(fold)
        if not isinstance(fold_summary, Mapping):
            return INSUFFICIENT_CONFIRMATORY
        if (
            _safe_int(fold_summary.get("days")) < MIN_CONFIRMATORY_DAYS
            or _safe_int(fold_summary.get("rows")) < MIN_CONFIRMATORY_ROWS
            or _safe_float(fold_summary.get("actual_mass_fraction"))
            < MIN_CONFIRMATORY_ACTUAL_MASS_FRACTION
        ):
            return INSUFFICIENT_CONFIRMATORY
    return PROMOTION_READY


def _coverage_summary(official: pd.DataFrame) -> pd.DataFrame:
    if official.empty:
        return pd.DataFrame(columns=COVERAGE_COLUMNS)
    eligible = official.loc[official["fold"].isin(("F1", "F2", "F3"))].copy()
    if eligible.empty:
        return pd.DataFrame(columns=COVERAGE_COLUMNS)
    denominators = (
        eligible.groupby(["target", "fold"], sort=True, as_index=False)["actual"]
        .sum()
        .rename(columns={"actual": "target_fold_actual_mass"})
    )
    coverage = (
        eligible.groupby(
            ["target", "route", "fold", "year_month"],
            sort=True,
            as_index=False,
        )
        .agg(
            official_rows=("actual", "size"),
            distinct_days=("date", "nunique"),
            actual_mass=("actual", "sum"),
        )
        .merge(denominators, on=["target", "fold"], validate="many_to_one")
    )
    coverage["actual_mass_fraction"] = coverage["actual_mass"].div(
        coverage["target_fold_actual_mass"]
    )
    if not np.isfinite(
        coverage[["actual_mass", "target_fold_actual_mass", "actual_mass_fraction"]]
        .to_numpy(dtype=float)
    ).all():
        raise ValueError("Phase 0B coverage contains non-finite mass values")
    return coverage.loc[:, COVERAGE_COLUMNS].sort_values(
        ["target", "route", "fold", "year_month"], kind="stable"
    ).reset_index(drop=True)


def _fold_evidence(rows: pd.DataFrame, fold: str) -> dict[str, object]:
    selected = rows.loc[rows["fold"].eq(fold)]
    affected_mass = float(selected["actual_mass"].sum()) if not selected.empty else 0.0
    denominators = selected["target_fold_actual_mass"].drop_duplicates()
    denominator = float(denominators.iloc[0]) if len(denominators) == 1 else 0.0
    return {
        "days": int(selected["distinct_days"].sum()),
        "rows": int(selected["official_rows"].sum()),
        "actual_mass": affected_mass,
        "target_fold_actual_mass": denominator,
        "actual_mass_fraction": affected_mass / denominator if denominator > 0 else 0.0,
    }


def _decision_payload(
    contract: Mapping[str, Any],
    contract_file_sha256: str,
    coverage: pd.DataFrame,
    official: pd.DataFrame,
) -> dict[str, object]:
    target_route_evidence: list[dict[str, object]] = []
    natural_missing_total: list[dict[str, object]] = []
    for target in sorted(CAPACITY_KWH):
        target_rows = coverage.loc[coverage["target"].eq(target)]
        target_missing = official.loc[
            official["target"].eq(target)
            & official["route"].isin(MISSING_ROUTES)
            & official["fold"].isin(("F1", "F2", "F3"))
        ]
        natural_missing_total.append(
            {
                "target": target,
                "official_rows": int(len(target_missing)),
                "distinct_days": int(target_missing["date"].nunique()),
                "actual_mass": float(target_missing["actual"].sum()),
            }
        )
        for route in MISSING_ROUTES:
            route_rows = target_rows.loc[target_rows["route"].eq(route)]
            summary: dict[str, object] = {
                "total_days": int(route_rows["distinct_days"].sum()),
                "total_rows": int(route_rows["official_rows"].sum()),
                "total_actual_mass": float(route_rows["actual_mass"].sum()),
                "F2": _fold_evidence(route_rows, "F2"),
                "F3": _fold_evidence(route_rows, "F3"),
            }
            target_route_evidence.append(
                {
                    "target": target,
                    "route": route,
                    **summary,
                    "status": classify_missingness_evidence(summary),
                }
            )
    return {
        "version": "gbdt_v7_phase0_decision_v1",
        "phase0a_config_sha256": str(contract["config_sha256"]),
        "phase0a_contract_file_sha256": contract_file_sha256,
        "availability_sha256": str(contract["availability_sha256"]),
        "evidence_thresholds": {
            "total_days": MIN_TOTAL_DAYS,
            "total_official_rows": MIN_TOTAL_ROWS,
            "confirmatory_days_per_fold": MIN_CONFIRMATORY_DAYS,
            "confirmatory_official_rows_per_fold": MIN_CONFIRMATORY_ROWS,
            "confirmatory_actual_mass_fraction_per_fold": MIN_CONFIRMATORY_ACTUAL_MASS_FRACTION,
        },
        "natural_missing_total": natural_missing_total,
        "target_route_evidence": target_route_evidence,
        "arbitration_readiness": contract.get("external_consensus", {}),
        "phase1_role_budget": {
            "reused_zero_run_roles": ["P_both_lgb"],
            "new_source_expert_roles": [
                "P_gfs_lgb",
                "P_ldaps_lgb",
                "P_gfs_ext_lgb",
                "P_ldaps_ext_lgb",
                "P_ext_only_lgb",
            ],
            "masked_replay_control_roles": ["P_both_masked_replay_control"],
        },
        "fit_budget": {
            "artifact_runs_total": 6,
            "reused_anchor_roles": 1,
            "reused_anchor_artifact_runs": 0,
            "new_source_expert_roles": 5,
            "masked_replay_controls": 1,
            "source_expert_outer_fold_fits": 45,
            "masked_replay_outer_fold_fits": 9,
            "outer_fold_fits": 54,
            "source_expert_final_refits": 15,
            "masked_replay_final_refits": 0,
            "final_refits": 15,
        },
    }


def _validated_availability_from_bytes(content: bytes) -> pd.DataFrame:
    availability = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    forbidden = sorted(
        str(column)
        for column in availability.columns
        if any(
            token in str(column).strip().lower()
            for token in (
                "actual",
                "label",
                "residual",
                "prediction",
                "official",
                "metric",
                "score",
                "winner",
                "ficr",
                "settlement",
            )
        )
    )
    if forbidden:
        raise ValueError(
            "Phase 0B availability must remain teacher-blind; forbidden columns: "
            + ", ".join(forbidden)
        )
    unknown = sorted(
        set(availability.columns).difference(AVAILABILITY_ARTIFACT_COLUMNS)
    )
    if unknown:
        raise ValueError(
            "Phase 0B availability differs from the frozen schema: "
            + ", ".join(unknown)
        )
    required = set(AVAILABILITY_REQUIRED_COLUMNS) | {"cutoff_ok"}
    missing = sorted(required.difference(availability.columns))
    if missing:
        raise ValueError(
            "Phase 0B availability is missing frozen routing columns: "
            + ", ".join(missing)
        )
    return availability


def build_phase0b_coverage(
    contract_path: Path,
    labels_path: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build label-aware coverage only after validating immutable Phase 0A bytes."""

    contract_path = Path(contract_path).resolve()
    labels_path = Path(labels_path).resolve()
    before = contract_path.read_bytes()
    contract_file_sha256 = hashlib.sha256(before).hexdigest()
    try:
        contract = load_frozen_phase0a_contract(contract_path)
        root = contract_path.parent.parent
        availability_path = (
            root / "reports/analysis_runs/gbdt_v7_source_availability.csv"
        )
        availability_bytes = availability_path.read_bytes()
        if hashlib.sha256(availability_bytes).hexdigest() != contract.get(
            "availability_sha256"
        ):
            raise ValueError("Phase 0A availability_sha256 does not match artifact bytes")
        availability = _validated_availability_from_bytes(availability_bytes)
        route_rows = _route_rows_from_availability(availability)
        labels = pd.read_csv(labels_path, encoding="utf-8-sig")
        official = official_coverage(route_rows, labels, CAPACITY_KWH)
        official = attach_oof_fold_roles(official, rolling_fold_definitions())
        coverage = _coverage_summary(official)
        decision = _decision_payload(
            contract, contract_file_sha256, coverage, official
        )
        _strict_json_bytes(decision)
        return coverage, decision
    finally:
        if contract_path.read_bytes() != before:
            raise RuntimeError("Phase 0B mutated the frozen Phase 0A contract")


def _canonical_coverage_bytes(coverage: pd.DataFrame) -> bytes:
    missing = set(COVERAGE_COLUMNS).difference(coverage.columns)
    if missing:
        raise ValueError("coverage artifact is missing columns: " + ", ".join(sorted(missing)))
    canonical = coverage.loc[:, COVERAGE_COLUMNS].copy().sort_values(
        ["target", "route", "fold", "year_month"], kind="stable"
    )
    numeric = [
        "official_rows",
        "distinct_days",
        "actual_mass",
        "target_fold_actual_mass",
        "actual_mass_fraction",
    ]
    if len(canonical) and not np.isfinite(canonical[numeric].to_numpy(dtype=float)).all():
        raise ValueError("coverage artifact contains non-finite values")
    return canonical.reset_index(drop=True).to_csv(
        index=False, lineterminator="\n"
    ).encode("utf-8")


def _render_korean_report(decision: Mapping[str, Any]) -> bytes:
    evidence = decision.get("target_route_evidence", [])
    status_counts: dict[str, int] = {}
    if isinstance(evidence, Sequence):
        for row in evidence:
            if isinstance(row, Mapping):
                status = str(row.get("status", "UNKNOWN"))
                status_counts[status] = status_counts.get(status, 0) + 1
    lines = [
        "# GBDT V7 Phase 0B 결측 커버리지 보고서",
        "",
        "Phase 0A의 예보 전용 계약과 해시는 변경하지 않고, 동결 이후 label을 별도 프로세스에서 결합했다.",
        "",
        "## Evidence status",
        "",
    ]
    if status_counts:
        lines.extend(
            f"- `{status}`: {count}개 target-route"
            for status, count in sorted(status_counts.items())
        )
    else:
        lines.append("- 평가 가능한 target-route가 없다.")
    lines.extend(
        [
            "",
            "Promotion-ready가 아닌 경로는 성능 승격 증거로 사용하지 않고 safety-only fallback으로만 유지한다.",
            "",
            f"Phase 0A config SHA256: `{decision.get('phase0a_config_sha256', '')}`",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def _stage_bytes(path: Path, content: bytes, suffix: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=suffix,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        return temporary
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _publish_bundle(updates: Sequence[tuple[Path, bytes]]) -> None:
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path | None] = {}
    committed: list[Path] = []
    temporary_paths: set[Path] = set()
    try:
        for destination, content in updates:
            staged_path = _stage_bytes(destination, content, ".tmp")
            staged[destination] = staged_path
            temporary_paths.add(staged_path)
            if destination.exists():
                backup = _stage_bytes(destination, destination.read_bytes(), ".bak")
                backups[destination] = backup
                temporary_paths.add(backup)
            else:
                backups[destination] = None
        for destination, _ in updates:
            os.replace(staged[destination], destination)
            temporary_paths.discard(staged[destination])
            committed.append(destination)
    except BaseException:
        for destination in reversed(committed):
            backup = backups[destination]
            if backup is None:
                destination.unlink(missing_ok=True)
            else:
                os.replace(backup, destination)
                temporary_paths.discard(backup)
        raise
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)


def write_phase0b_artifacts(
    coverage: pd.DataFrame,
    decision: Mapping[str, Any],
    report_path: Path,
) -> dict[str, Path]:
    """Validate and publish all Phase 0B artifacts as one rollback-safe bundle."""

    report_path = Path(report_path)
    reports_root = report_path.parent
    paths = {
        "coverage": reports_root
        / "analysis_runs/gbdt_v7_evaluation_coverage.csv",
        "decision": reports_root / "analysis_runs/gbdt_v7_phase0_decision.json",
        "report": report_path,
    }
    coverage_bytes = _canonical_coverage_bytes(coverage)
    payload = json.loads(json.dumps(decision, allow_nan=False))
    payload["coverage_sha256"] = hashlib.sha256(coverage_bytes).hexdigest()
    report_bytes = _render_korean_report(payload)
    payload["report_sha256"] = hashlib.sha256(report_bytes).hexdigest()
    decision_bytes = _strict_json_bytes(payload)
    _publish_bundle(
        [
            (paths["coverage"], coverage_bytes),
            (paths["report"], report_bytes),
            (paths["decision"], decision_bytes),
        ]
    )
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GBDT V7 Phase 0B coverage audit")
    parser.add_argument(
        "--contract", default="configs/gbdt_v7_source_quality_contract.json"
    )
    parser.add_argument("--labels", default="open/train/train_labels.csv")
    parser.add_argument("--report", default="reports/gbdt_v7_phase0_report_ko.md")
    args = parser.parse_args(argv)
    contract_path = Path(args.contract).resolve()
    coverage, decision = build_phase0b_coverage(contract_path, Path(args.labels))
    outputs = write_phase0b_artifacts(coverage, decision, Path(args.report))
    print(
        json.dumps(
            {"phase": "phase0b", "outputs": {key: str(path) for key, path in outputs.items()}},
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

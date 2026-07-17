from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from external_features_gbdt_v6 import load_contract, stable_schema_hash


FORBIDDEN_EXTERNAL_COLUMNS = {
    "actual",
    "prediction",
    "residual",
    "kpx_group_1",
    "kpx_group_2",
    "kpx_group_3",
}
PROVIDER_GRADE_EVIDENCE = {
    "PROVIDER_OBJECT_TIMESTAMP",
    "IMMUTABLE_HISTORICAL_LOG",
    "PROVIDER_DOCUMENTED_PUBLICATION_TIME",
    "PROVIDER_DOCUMENTED_RELEASE_SCHEDULE",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_external_columns(columns: Sequence[str]) -> None:
    normalized = {str(column).strip().lower() for column in columns}
    forbidden = sorted(normalized.intersection(FORBIDDEN_EXTERNAL_COLUMNS))
    if forbidden:
        raise ValueError(f"external table contains forbidden columns: {forbidden}")


def classify_source(
    *,
    strict_cutoff_pass: bool,
    final_artifact_pass: bool,
    scripts_present: bool,
    raw_present: bool,
    license_present: bool,
    provider_grade_evidence: bool = True,
) -> dict[str, str]:
    if not strict_cutoff_pass:
        return {
            "local_state": "BLOCKED_LEAKAGE",
            "submission_state": "BLOCKED_LEAKAGE",
        }
    if not final_artifact_pass:
        return {
            "local_state": "BLOCKED_PROVENANCE",
            "submission_state": "BLOCKED_PROVENANCE",
        }
    submission_ready = all(
        (
            scripts_present,
            raw_present,
            license_present,
            provider_grade_evidence,
        )
    )
    return {
        "local_state": "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
        "submission_state": (
            "ELIGIBLE_FOR_SUBMISSION"
            if submission_ready
            else "BLOCKED_PROVENANCE"
        ),
    }


def classify_station_mos(
    *,
    current_cutoff_pass: bool,
    historical_own_cutoff_pass: bool,
) -> dict[str, str]:
    if not current_cutoff_pass:
        return {
            "local_state": "BLOCKED_LEAKAGE",
            "submission_state": "BLOCKED_LEAKAGE",
        }
    if not historical_own_cutoff_pass:
        return {
            "local_state": "BLOCKED_MOS_CAUSALITY",
            "submission_state": "BLOCKED_MOS_CAUSALITY",
        }
    return {
        "local_state": "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
        "submission_state": "BLOCKED_PROVENANCE",
    }


def _json_status(payload: Mapping[str, Any]) -> str:
    value = payload.get("status", payload.get("verdict", "informational"))
    return str(value).strip().lower()


def _audit_payloads(
    external_root: Path,
    audit_paths: Sequence[str],
) -> tuple[list[dict[str, Any]], list[str], bool]:
    payloads: list[dict[str, Any]] = []
    statuses: list[str] = []
    all_present = True
    for relative in audit_paths:
        path = external_root / relative
        if not path.exists():
            all_present = False
            statuses.append("missing")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"audit payload must be an object: {path}")
        payloads.append(payload)
        statuses.append(_json_status(payload))
    explicit_fail = any(status not in {"pass", "informational"} for status in statuses)
    return payloads, statuses, all_present and not explicit_fail


def _strict_cutoff_from_audits(payloads: Sequence[Mapping[str, Any]]) -> bool:
    for payload in payloads:
        if _json_status(payload) not in {"pass", "informational"}:
            return False
        violations = payload.get("violation_counts", {})
        if not isinstance(violations, Mapping):
            continue
        for key, value in violations.items():
            normalized = str(key).lower()
            if "at_or_after_cutoff" in normalized and int(value) != 0:
                return False
    return True


def _cutoff_pairs(columns: Sequence[str]) -> list[tuple[str, str]]:
    available = []
    column_set = set(columns)
    for column in columns:
        candidates: list[str] = []
        if "source_available_kst_dtm" in column:
            candidates.append(
                column.replace(
                    "source_available_kst_dtm", "forecast_cutoff_kst_dtm"
                )
            )
        if "selected_issue_kst_dtm" in column and "earliest_" not in column:
            candidates.append(
                column.replace(
                    "selected_issue_kst_dtm", "forecast_cutoff_kst_dtm"
                )
            )
        for cutoff in candidates:
            if cutoff in column_set:
                available.append((column, cutoff))
    return available


def _profile_dynamic_table(
    path: Path,
    expected_target_hours: int,
) -> tuple[dict[str, Any], bool]:
    columns = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns.tolist()
    validate_external_columns(columns)
    if "forecast_kst_dtm" not in columns:
        raise ValueError(f"dynamic external table lacks forecast_kst_dtm: {path}")
    cutoff_pairs = _cutoff_pairs(columns)
    usecols = ["forecast_kst_dtm", *sorted({item for pair in cutoff_pairs for item in pair})]
    frame = pd.read_csv(path, encoding="utf-8-sig", usecols=usecols)
    forecast_time = pd.to_datetime(frame["forecast_kst_dtm"], errors="coerce")
    duplicate_count = int(forecast_time.duplicated(keep=False).sum())
    invalid_time_count = int(forecast_time.isna().sum())
    cutoff_violation_count = 0
    for available_column, cutoff_column in cutoff_pairs:
        available = pd.to_datetime(frame[available_column], errors="coerce")
        cutoff = pd.to_datetime(frame[cutoff_column], errors="coerce")
        cutoff_violation_count += int((available.notna() & cutoff.notna() & available.ge(cutoff)).sum())
    integrity_pass = (
        len(frame) == expected_target_hours
        and duplicate_count == 0
        and invalid_time_count == 0
    )
    return (
        {
            "row_count": int(len(frame)),
            "column_count": int(len(columns)),
            "feature_schema_hash": stable_schema_hash(columns),
            "duplicate_timestamp_count": duplicate_count,
            "invalid_timestamp_count": invalid_time_count,
            "cutoff_pair_count": int(len(cutoff_pairs)),
            "cutoff_violation_count": int(cutoff_violation_count),
            "min_forecast_kst_dtm": (
                forecast_time.min().isoformat() if forecast_time.notna().any() else None
            ),
            "max_forecast_kst_dtm": (
                forecast_time.max().isoformat() if forecast_time.notna().any() else None
            ),
        },
        integrity_pass,
    )


def _profile_static_table(path: Path) -> tuple[dict[str, Any], bool]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    columns = frame.columns.tolist()
    validate_external_columns(columns)
    keys = [
        column
        for column in ("kpx_group", "sector_index", "radius_m")
        if column in frame
    ]
    duplicate_count = int(frame.duplicated(keys).sum()) if keys else 0
    return (
        {
            "row_count": int(len(frame)),
            "column_count": int(len(columns)),
            "feature_schema_hash": stable_schema_hash(columns),
            "duplicate_timestamp_count": duplicate_count,
            "invalid_timestamp_count": 0,
            "cutoff_pair_count": 0,
            "cutoff_violation_count": 0,
            "min_forecast_kst_dtm": None,
            "max_forecast_kst_dtm": None,
        },
        duplicate_count == 0 and len(frame) > 0,
    )


def _paths_present(root: Path, paths: Sequence[str]) -> tuple[bool, list[str]]:
    missing = [str(path) for path in paths if not (root / path).exists()]
    return len(missing) == 0, missing


def audit_source(
    source_id: str,
    spec: Mapping[str, Any],
    *,
    project_root: Path,
    external_root: Path,
    expected_target_hours: int,
) -> dict[str, Any]:
    wide_path = external_root / str(spec["wide"])
    wide_present = wide_path.exists()
    if not wide_present:
        return {
            "source_id": source_id,
            "source_family": spec.get("source_family", source_id),
            "wide_path": str(wide_path),
            "wide_present": False,
            "row_count": 0,
            "column_count": 0,
            "feature_schema_hash": None,
            "duplicate_timestamp_count": 0,
            "invalid_timestamp_count": 0,
            "cutoff_pair_count": 0,
            "cutoff_violation_count": 0,
            "strict_cutoff_pass": False,
            "integrity_pass": False,
            "availability_evidence": spec.get("availability_evidence"),
            "scripts_present": False,
            "raw_present": False,
            "license_present": False,
            "missing_scripts": "",
            "missing_raw_evidence": "",
            "missing_license_evidence": "",
            "audit_statuses": "missing-wide",
            "local_state": "BLOCKED_PROVENANCE",
            "submission_state": "BLOCKED_PROVENANCE",
        }

    if bool(spec.get("static", False)):
        profile, integrity_pass = _profile_static_table(wide_path)
    else:
        profile, integrity_pass = _profile_dynamic_table(
            wide_path,
            int(spec.get("expected_target_hours", expected_target_hours)),
        )
    payloads, statuses, audits_pass = _audit_payloads(
        external_root, list(spec.get("audits", []))
    )
    strict_cutoff_pass = (
        audits_pass
        and _strict_cutoff_from_audits(payloads)
        and profile["cutoff_violation_count"] == 0
    )
    scripts_present, missing_scripts = _paths_present(
        project_root, list(spec.get("expected_scripts", []))
    )
    raw_paths = list(spec.get("raw_evidence", []))
    if bool(spec.get("raw_required_for_submission", False)):
        raw_present, missing_raw = _paths_present(external_root, raw_paths)
        if not raw_paths:
            raw_present = False
            missing_raw = ["raw_evidence_not_declared"]
    else:
        raw_present, missing_raw = True, []
    license_paths = list(spec.get("license_evidence", []))
    license_present, missing_license = _paths_present(project_root, license_paths)
    if not license_paths:
        license_present = False
        missing_license = ["license_evidence_not_declared"]

    state = classify_source(
        strict_cutoff_pass=strict_cutoff_pass,
        final_artifact_pass=integrity_pass and audits_pass,
        scripts_present=scripts_present,
        raw_present=raw_present,
        license_present=license_present,
        provider_grade_evidence=(
            spec.get("availability_evidence") in PROVIDER_GRADE_EVIDENCE
        ),
    )
    historical_own_cutoff_pass: bool | None = None
    if bool(spec.get("requires_historical_own_cutoff", False)):
        serialized = json.dumps(payloads, ensure_ascii=False).lower()
        historical_own_cutoff_pass = all(
            token in serialized
            for token in (
                "historical_operational_cutoff",
                "historical_forecast_issue",
                "historical_forecast_available",
            )
        )
        if not historical_own_cutoff_pass:
            state = classify_station_mos(
                current_cutoff_pass=strict_cutoff_pass,
                historical_own_cutoff_pass=False,
            )

    return {
        "source_id": source_id,
        "source_family": spec.get("source_family", source_id),
        "wide_path": str(wide_path),
        "wide_sha256": file_sha256(wide_path),
        "wide_present": True,
        **profile,
        "strict_cutoff_pass": bool(strict_cutoff_pass),
        "integrity_pass": bool(integrity_pass and audits_pass),
        "historical_own_cutoff_pass": historical_own_cutoff_pass,
        "availability_evidence": spec.get("availability_evidence"),
        "scripts_present": bool(scripts_present),
        "raw_present": bool(raw_present),
        "license_present": bool(license_present),
        "missing_scripts": "|".join(missing_scripts),
        "missing_raw_evidence": "|".join(missing_raw),
        "missing_license_evidence": "|".join(missing_license),
        "audit_statuses": "|".join(statuses),
        **state,
    }


def phase0_decision(source_audit: pd.DataFrame) -> dict[str, Any]:
    local_count = int(
        source_audit["local_state"]
        .eq("ELIGIBLE_FOR_LOCAL_EXPERIMENT")
        .sum()
    )
    submission_count = int(
        source_audit["submission_state"].eq("ELIGIBLE_FOR_SUBMISSION").sum()
    )
    return {
        "phase0_local_gate": "PASS" if local_count > 0 else "BLOCKED",
        "phase0_submission_gate": "PASS" if submission_count > 0 else "BLOCKED",
        "locally_eligible_source_count": local_count,
        "submission_eligible_source_count": submission_count,
        "phase1_authorized": bool(local_count > 0),
    }


def _build_secondary_audits(
    source_audit: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    join_audit = source_audit.loc[
        :,
        [
            "source_id",
            "row_count",
            "duplicate_timestamp_count",
            "invalid_timestamp_count",
            "integrity_pass",
        ],
    ].copy()
    join_audit["status"] = join_audit["integrity_pass"].map(
        {True: "pass", False: "fail"}
    )
    drift_audit = source_audit.loc[
        :,
        [
            "source_id",
            "column_count",
            "feature_schema_hash",
            "min_forecast_kst_dtm",
            "max_forecast_kst_dtm",
            "audit_statuses",
        ],
    ].copy()
    safety = pd.DataFrame(
        [
            {
                "source_id": "gefs",
                "strict_cutoff_status": (
                    "pass"
                    if bool(
                        source_audit.loc[
                            source_audit["source_id"].eq("gefs"),
                            "strict_cutoff_pass",
                        ].iloc[0]
                    )
                    else "fail"
                ),
                "buffer_hours": 1.0,
                "reselection_status": "NOT_RUN_MISSING_RECONSTRUCTION_CODE",
                "safety_state": "WARN_SENSITIVE",
                "fallback_unavailable_rows": None,
                "official_total_delta": None,
                "ficr_delta": None,
                "prediction_volume_relative_delta": None,
                "feature_missingness_absolute_delta": None,
            }
        ]
    )
    schema = source_audit.loc[
        :, ["source_id", "column_count", "feature_schema_hash"]
    ].copy()
    schema["standalone_selector_status"] = schema["source_id"].map(
        {
            "ecmwf_thermo": "REQUIRES_DETERMINISTIC_COLUMN_STRIP",
            "ecmwf_enfo": "REQUIRES_DETERMINISTIC_COLUMN_STRIP",
        }
    ).fillna("PHASE1_HEADER_AUDIT_PASS")
    return join_audit, drift_audit, safety, schema


def audit_phase0(root: Path, contract_path: Path) -> dict[str, Any]:
    project_root = root.resolve()
    contract = load_contract(contract_path)
    external_root = project_root / str(contract["external_root"])
    rows = [
        audit_source(
            source_id,
            spec,
            project_root=project_root,
            external_root=external_root,
            expected_target_hours=int(contract["expected_target_hours"]),
        )
        for source_id, spec in contract["blocks"].items()
    ]
    source_audit = pd.DataFrame(rows)
    decision = phase0_decision(source_audit)
    join_audit, drift_audit, safety, schema = _build_secondary_audits(
        source_audit
    )
    return {
        "source_audit": source_audit,
        "join_audit": join_audit,
        "drift_audit": drift_audit,
        "safety_sensitivity": safety,
        "block_schema_audit": schema,
        "decision": {
            **decision,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "contract_path": str(contract_path.resolve()),
            "external_root": str(external_root),
        },
    }


def write_phase0_outputs(
    result: Mapping[str, Any],
    root: Path,
) -> dict[str, str]:
    analysis_dir = root / "reports" / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "source_audit": analysis_dir / "gbdt_v6_external_source_audit.csv",
        "join_audit": analysis_dir / "gbdt_v6_external_join_audit.csv",
        "drift_audit": analysis_dir / "gbdt_v6_external_drift_audit.csv",
        "safety_sensitivity": analysis_dir
        / "gbdt_v6_external_safety_sensitivity.csv",
        "block_schema_audit": analysis_dir
        / "gbdt_v6_external_block_schema_audit.csv",
        "decision": analysis_dir / "gbdt_v6_phase0_decision.json",
        "report": root / "reports" / "gbdt_v6_phase0_report_ko.md",
    }
    for key in (
        "source_audit",
        "join_audit",
        "drift_audit",
        "safety_sensitivity",
        "block_schema_audit",
    ):
        frame = result[key]
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{key} must be a DataFrame")
        frame.to_csv(outputs[key], index=False, encoding="utf-8-sig")
    outputs["decision"].write_text(
        json.dumps(result["decision"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    source = result["source_audit"]
    local = source.loc[
        source["local_state"].eq("ELIGIBLE_FOR_LOCAL_EXPERIMENT"),
        "source_id",
    ].tolist()
    blocked = source.loc[
        ~source["local_state"].eq("ELIGIBLE_FOR_LOCAL_EXPERIMENT"),
        ["source_id", "local_state"],
    ]
    report_lines = [
        "# GBDT V6 Phase 0 외부데이터 감사 결과",
        "",
        f"- Local gate: **{result['decision']['phase0_local_gate']}**",
        f"- Submission gate: **{result['decision']['phase0_submission_gate']}**",
        f"- Phase 1 authorized: **{result['decision']['phase1_authorized']}**",
        f"- Local eligible sources: `{', '.join(local) if local else 'none'}`",
        "",
        "## 차단·보류 항목",
        "",
    ]
    report_lines.extend(
        f"- `{row.source_id}`: `{row.local_state}`"
        for row in blocked.itertuples(index=False)
    )
    report_lines.extend(
        [
            "",
            "GEFS `cutoff -1h` 재선택은 원본 재구성 코드가 없어 `WARN_SENSITIVE`로 남겼다. Public 제출 적격성은 누락된 script, raw/source extract, license evidence가 복구될 때까지 부여하지 않는다.",
        ]
    )
    outputs["report"].write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return {key: str(path) for key, path in outputs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit V6 external data")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--contract", default="configs/gbdt_v6_external_data_contract.json"
    )
    parser.add_argument("--write-outputs", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = audit_phase0(root, root / args.contract)
    outputs = write_phase0_outputs(result, root) if args.write_outputs else {}
    print(
        json.dumps(
            {**result["decision"], "outputs": outputs},
            ensure_ascii=False,
        )
    )
    if result["decision"]["phase0_local_gate"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gbdt_v9 import (
    V9Catalog,
    V9Contract,
    V9MOSContract,
    canonical_sha256,
    load_v9_catalog,
    load_v9_contract,
    load_v9_mos_contract,
)


TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
SOURCE_INVENTORY_COLUMNS = (
    "source_id",
    "source_family",
    "target",
    "wide_path",
    "row_count",
    "unique_hours",
    "first_target_time",
    "last_target_time",
    "eligible_rows",
    "missing_rows",
    "minimum_cutoff_margin_seconds",
    "availability_evidence",
    "provenance_state",
    "model_scope_state",
    "exclusion_reason",
)
FEATURE_ENTRY_COLUMNS = (
    "feature",
    "dtype",
    "block_id",
    "target_scope",
    "source_lineage",
    "is_quality_flag",
    "forbidden_reason",
)

_SOURCE_TO_BLOCK = {
    "kma_safe": "kma_compact",
    "gefs": "gefs",
    "ecmwf_det": "ecmwf_det",
}
_BLOCK_TO_SOURCE = {value: key for key, value in _SOURCE_TO_BLOCK.items()}
_OPEN_METEO = re.compile(r"open[\s_-]*meteo", re.IGNORECASE)
_TIME_TOKEN = re.compile(
    r"(^|_)(date|day|dtm|time|timestamp|issue|cutoff|last_modified)($|_)",
    re.IGNORECASE,
)
_PROVIDER_TOKEN = re.compile(
    r"(^|_)(bucket|etag|file|filename|hash|index|key|object|path|root|sha|url)($|_)",
    re.IGNORECASE,
)
_QUALITY_TOKEN = re.compile(
    r"(available_flag|fallback.*flag|missing.*(?:count|flag|rate)|"
    r"usable.*count|selected_variable_count|was_missing)$",
    re.IGNORECASE,
)
_UNAVAILABLE_STATUS = re.compile(
    r"(?:^|_)(?:not_available|notavailable|unavailable|missing|failed)(?:_|$)"
)
_LATER_ISSUE_STATES = {"later_issue_fallback", "later_issue_substitution"}
_STATE_COLUMNS = {"fallback_state", "selection_state", "substitution_state"}
_TRUE_STATES = {"1", "1_0", "on", "true", "y", "yes"}


def _as_kst(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        return timestamp
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Seoul")
    return timestamp.tz_convert("Asia/Seoul")


def _timestamp_series(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("Asia/Seoul")
    return parsed.dt.tz_localize(
        "Asia/Seoul", ambiguous="raise", nonexistent="raise"
    )


def operational_cutoff(forecast_kst_dtm: object) -> pd.Timestamp:
    """Return the strict D-1 14:00 KST cutoff for one target hour.

    The competition operating day runs from 01:00 through the following
    00:00, so a midnight target belongs to the preceding calendar day.
    """

    target = _as_kst(forecast_kst_dtm)
    if pd.isna(target):
        return target
    operational_day = target.normalize()
    if target.hour == 0:
        operational_day -= pd.Timedelta(days=1)
    return operational_day - pd.Timedelta(days=1) + pd.Timedelta(hours=14)


def _operational_days_from_targets(targets: pd.Series) -> pd.Series:
    operational_days = targets.dt.normalize()
    return operational_days.where(
        targets.dt.hour.ne(0), operational_days - pd.Timedelta(days=1)
    )


def point_in_time_row(
    *, target_time: object, operational_day: object, availability: object
) -> dict[str, object]:
    availability_time = _as_kst(availability)
    return {
        "forecast_kst_dtm": _as_kst(target_time),
        "operational_day": pd.Timestamp(operational_day).date().isoformat(),
        "issue_kst_dtm": availability_time - pd.Timedelta(hours=1),
        "valid_kst_dtm": _as_kst(target_time),
        "availability_kst_dtm": availability_time,
    }


def row_is_eligible(row: Mapping[str, object]) -> bool:
    operational_day = _as_kst(str(row["operational_day"]))
    cutoff = (
        operational_day - pd.Timedelta(days=1) + pd.Timedelta(hours=14)
    )
    availability = _as_kst(row["availability_kst_dtm"])
    return bool(pd.notna(availability) and availability < cutoff)


def values_as_lower(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str).str.strip().str.lower()


def _normalize_state_token(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _normalized_state_values(values: pd.Series) -> pd.Series:
    return values_as_lower(values).str.replace(
        r"[^a-z0-9]+", "_", regex=True
    ).str.strip("_")


def _is_later_issue_signal_column(column: object) -> bool:
    normalized = _normalize_state_token(column)
    tokens = set(normalized.split("_"))
    return normalized in _STATE_COLUMNS or (
        {"later", "issue"}.issubset(tokens)
        and bool(tokens.intersection({"fallback", "substitution"}))
    )


def _later_issue_fallback_mask(frame: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for column in frame.columns:
        normalized_name = _normalize_state_token(column)
        if not _is_later_issue_signal_column(normalized_name):
            continue
        values = _normalized_state_values(frame[column])
        mask |= values.isin(_LATER_ISSUE_STATES)
        if normalized_name not in _STATE_COLUMNS:
            mask |= values.isin(_TRUE_STATES)
    return mask


def audit_issue_availability(
    frame: pd.DataFrame, source_id: str, contract: Mapping[str, object]
) -> pd.DataFrame:
    """Validate row-level issue, valid, availability, and target semantics."""

    target_column = str(contract.get("forecast_time_column", "forecast_kst_dtm"))
    required = (
        target_column,
        "operational_day",
        "issue_kst_dtm",
        "valid_kst_dtm",
        "availability_kst_dtm",
    )
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{source_id} availability frame is missing semantic fields: "
            + ", ".join(missing)
        )
    if _later_issue_fallback_mask(frame).any():
        raise ValueError(
            f"{source_id} contains forbidden later issue fallback/substitution"
        )

    result = frame.copy()
    for column in (
        target_column,
        "issue_kst_dtm",
        "valid_kst_dtm",
        "availability_kst_dtm",
    ):
        result[column] = _timestamp_series(result[column])

    duplicate = result.duplicated(target_column, keep=False)
    if duplicate.any():
        conflicts = False
        for _, group in result.loc[duplicate].groupby(target_column, sort=False):
            if any(group[column].nunique(dropna=False) > 1 for column in result.columns):
                conflicts = True
                break
        if conflicts:
            raise ValueError(f"{source_id} duplicate target key conflict")
        result = result.drop_duplicates(target_column, keep="first").reset_index(
            drop=True
        )

    operational_days = _timestamp_series(result["operational_day"]).dt.normalize()
    expected_operational_days = _operational_days_from_targets(result[target_column])
    if operational_days.isna().any() or (
        ~operational_days.eq(expected_operational_days)
    ).any():
        raise ValueError(f"{source_id} operational day does not match target time")
    cutoffs = (
        expected_operational_days - pd.Timedelta(days=1) + pd.Timedelta(hours=14)
    )
    chronological = result["issue_kst_dtm"].isna() | result["issue_kst_dtm"].le(
        result["availability_kst_dtm"]
    )
    valid_target = result["valid_kst_dtm"].eq(result[target_column])
    if (
        result["issue_kst_dtm"].notna()
        & result["availability_kst_dtm"].notna()
        & ~chronological
    ).any():
        raise ValueError(f"{source_id} issue occurs after availability")
    if (~valid_target).any():
        raise ValueError(f"{source_id} valid time does not match target time")
    result["operational_cutoff_kst_dtm"] = cutoffs
    result["cutoff_margin_seconds"] = (
        cutoffs - result["availability_kst_dtm"]
    ).dt.total_seconds()
    result["eligible"] = (
        result["availability_kst_dtm"].lt(cutoffs)
        & chronological
        & valid_target
    )
    return result


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _reject_open_meteo(value: object, label: str) -> None:
    serialized = json.dumps(value, ensure_ascii=False, default=str)
    if _OPEN_METEO.search(serialized):
        raise ValueError(f"forbidden Open-Meteo token in {label}")


def _external_root(root: Path, contract: Mapping[str, object]) -> Path:
    configured = Path(str(contract["external_root"]))
    return configured if configured.is_absolute() else root / configured


def _capture_header_snapshot(
    root: Path, contract: Mapping[str, object]
) -> dict[str, tuple[str, ...]]:
    external_root = _external_root(root, contract)
    blocks = contract.get("blocks")
    if not isinstance(blocks, Mapping):
        raise ValueError("external source contract lacks blocks")
    snapshot: dict[str, tuple[str, ...]] = {}
    for source_id, spec in blocks.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"invalid source specification: {source_id}")
        path = external_root / str(spec["wide"])
        if not path.is_file():
            raise ValueError(f"{source_id} wide path is missing: {path}")
        snapshot[str(source_id)] = tuple(pd.read_csv(path, nrows=0).columns)
    return snapshot


def _load_v6_source_states(root: Path) -> dict[str, dict[str, object]]:
    path = root / "reports" / "analysis_runs" / "gbdt_v6_external_source_audit.csv"
    if not path.is_file():
        return {}
    allowed = {
        "source_id",
        "row_count",
        "duplicate_timestamp_count",
        "invalid_timestamp_count",
        "strict_cutoff_pass",
        "integrity_pass",
        "historical_own_cutoff_pass",
        "availability_evidence",
        "local_state",
        "submission_state",
    }
    header = pd.read_csv(path, nrows=0).columns
    usecols = [column for column in header if column in allowed]
    audit = pd.read_csv(path, usecols=usecols)
    return {
        str(row["source_id"]): row.to_dict()
        for _, row in audit.iterrows()
        if pd.notna(row.get("source_id"))
    }


def _audit_payload_passes(payload: Mapping[str, object]) -> bool:
    explicit = [payload.get("status"), payload.get("verdict")]
    for state in explicit:
        if state is not None and str(state).lower() not in {
            "pass",
            "passed",
            "complete",
            "informational",
        }:
            return False
    for group_name in ("violation_counts", "checks"):
        group = payload.get(group_name)
        if not isinstance(group, Mapping):
            continue
        for name, value in group.items():
            lowered = str(name).lower()
            if not any(
                token in lowered
                for token in (
                    "duplicate",
                    "conflict",
                    "at_or_after_cutoff",
                    "finite_unavailable",
                    "missing_available",
                    "nonfinite",
                    "source_at_or_after",
                )
            ):
                continue
            if isinstance(value, (bool, np.bool_)):
                if not bool(value) and not lowered.endswith("rows_zero"):
                    return False
            elif isinstance(value, (int, float)) and float(value) != 0.0:
                return False
    leakage = payload.get("leakage")
    if isinstance(leakage, Mapping):
        state = leakage.get("status")
        if state is not None and str(state).lower() != "pass":
            return False
    return True


def _validate_evidence_files(
    external_root: Path, source_id: str, spec: Mapping[str, object]
) -> None:
    inventory_path = external_root / str(spec["inventory"])
    if not inventory_path.is_file():
        raise ValueError(f"{source_id} inventory path is missing: {inventory_path}")
    if inventory_path.suffix.lower() == ".csv":
        header = pd.read_csv(inventory_path, nrows=0).columns.tolist()
        check_columns = [
            column
            for column in header
            if any(
                token in str(column).lower()
                for token in ("conflicting_keys", "duplicate_rows", "cutoff_pass")
            )
        ]
        if check_columns:
            checks = pd.read_csv(inventory_path, usecols=check_columns)
            for column in check_columns:
                lowered = str(column).lower()
                if "cutoff_pass" in lowered:
                    if not values_as_lower(checks[column]).isin({"true", "1"}).all():
                        raise ValueError(f"{source_id} inventory cutoff failure")
                else:
                    numeric = pd.to_numeric(checks[column], errors="coerce").fillna(0)
                    if numeric.ne(0).any():
                        raise ValueError(f"{source_id} inventory duplicate conflict")
    else:
        _read_json(inventory_path)

    for relative in spec.get("audits", []):
        path = external_root / str(relative)
        if not path.is_file():
            raise ValueError(f"{source_id} audit path is missing: {path}")
        if not _audit_payload_passes(_read_json(path)):
            raise ValueError(f"{source_id} source audit does not pass: {path}")


def _scope_for_source(source_id: str) -> tuple[str, ...]:
    if source_id in {"gefs", "kma_safe"}:
        return TARGETS
    if source_id == "ecmwf_det":
        return ("kpx_group_3",)
    return ()


def _find_columns(columns: Sequence[str], kind: str) -> list[str]:
    names = [str(column) for column in columns]
    if kind == "issue":
        preferred = [
            name
            for name in names
            if "selected_issue" in name.lower()
            and "earliest" not in name.lower()
            and not name.lower().endswith("_hour")
        ]
        return preferred or [
            name
            for name in names
            if name.lower() in {"issue_kst_dtm", "issue_utc"}
        ]
    if kind == "availability":
        return [
            name
            for name in names
            if (
                "source_available" in name.lower()
                or "data_available" in name.lower()
                or "observation_available" in name.lower()
                or "nwp_available" in name.lower()
                or name.lower() == "availability_kst_dtm"
            )
            and "hours_before" not in name.lower()
        ]
    if kind == "status":
        return [name for name in names if name.lower().endswith("source_status")]
    if kind == "valid":
        return [
            name
            for name in names
            if name.lower() in {"valid_kst_dtm", "valid_time"}
            or name.lower().endswith("_valid_kst_dtm")
            or name.lower().endswith("_valid_time")
        ]
    if kind == "operational_day":
        return [
            name
            for name in names
            if name.lower() == "operational_day"
            or name.lower().endswith("_operational_day")
        ]
    if kind == "selection":
        return [
            name
            for name in names
            if _is_later_issue_signal_column(name)
        ]
    raise ValueError(f"unsupported column kind: {kind}")


def _rowwise_latest_timestamp(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    if not columns:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, Asia/Seoul]")
    converted = pd.concat(
        [_timestamp_series(frame[column]).rename(column) for column in columns],
        axis=1,
    )
    return converted.max(axis=1)


def _source_feature_columns(
    columns: Sequence[str], source_id: str, contract: Mapping[str, object]
) -> list[str]:
    block_id = _SOURCE_TO_BLOCK.get(source_id)
    if block_id is None:
        return []
    return [
        str(column)
        for column in columns
        if not _forbidden_reason(str(column), contract, block_id)
    ]


def _unavailable_status_mask(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    unavailable = pd.Series(False, index=frame.index)
    for column in columns:
        normalized = (
            values_as_lower(frame[column])
            .str.replace(r"[^a-z0-9]+", "_", regex=True)
            .str.strip("_")
        )
        unavailable |= normalized.str.contains(_UNAVAILABLE_STATUS)
    return unavailable


def _source_profile(
    path: Path,
    source_id: str,
    spec: Mapping[str, object],
    contract: Mapping[str, object],
    header: Sequence[str],
) -> dict[str, object]:
    target_column = str(contract.get("forecast_time_column", "forecast_kst_dtm"))
    if target_column not in header:
        if bool(spec.get("static", False)):
            row_count = sum(len(chunk) for chunk in pd.read_csv(path, chunksize=100_000))
            return {
                "row_count": row_count,
                "unique_hours": 0,
                "first_target_time": "",
                "last_target_time": "",
                "eligible_rows": 0,
                "minimum_cutoff_margin_seconds": "",
            }
        raise ValueError(f"{source_id} wide file lacks {target_column}")

    issue_columns = _find_columns(header, "issue")
    availability_columns = _find_columns(header, "availability")
    status_columns = _find_columns(header, "status")
    valid_columns = _find_columns(header, "valid")
    operational_day_columns = _find_columns(header, "operational_day")
    selection_columns = _find_columns(header, "selection")
    feature_columns = _source_feature_columns(header, source_id, contract)
    if source_id in _SOURCE_TO_BLOCK and not feature_columns:
        raise ValueError(f"{source_id} has no direct model feature coverage evidence")
    usecols = list(
        dict.fromkeys(
            [
                target_column,
                *issue_columns,
                *availability_columns,
                *status_columns,
                *valid_columns,
                *operational_day_columns,
                *selection_columns,
                *feature_columns,
            ]
        )
    )
    frame = pd.read_csv(path, usecols=usecols)
    targets = _timestamp_series(frame[target_column])
    if targets.isna().any():
        raise ValueError(f"{source_id} has invalid target timestamps")
    duplicate_count = int(targets.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"{source_id} duplicate target key conflict")

    issues = _rowwise_latest_timestamp(frame, issue_columns)
    available = _rowwise_latest_timestamp(frame, availability_columns)
    issue_only_proxy = (
        str(spec.get("availability_evidence", ""))
        == "ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE"
    )
    if not availability_columns and issue_only_proxy:
        available = issues.copy()
    valid = (
        _rowwise_latest_timestamp(frame, valid_columns)
        if valid_columns
        else targets.copy()
    )
    if operational_day_columns:
        operational_days = frame[operational_day_columns[0]].copy()
    else:
        operational_days = targets.map(
            lambda value: (
                value.normalize() - pd.Timedelta(days=1)
                if value.hour == 0
                else value.normalize()
            ).date().isoformat()
        )
    point_in_time = pd.DataFrame(
        {
            target_column: targets,
            "operational_day": operational_days,
            "issue_kst_dtm": issues,
            "valid_kst_dtm": valid,
            "availability_kst_dtm": available,
        }
    )
    for column in selection_columns:
        point_in_time[column] = frame[column]
    audited = audit_issue_availability(point_in_time, source_id, contract)
    cutoff_violation = audited["availability_kst_dtm"].notna() & audited[
        "cutoff_margin_seconds"
    ].le(0)
    if cutoff_violation.any():
        raise ValueError(f"{source_id} availability is not strictly before cutoff")

    unavailable = _unavailable_status_mask(frame, status_columns) | available.isna()
    coverage = pd.Series(True, index=frame.index)
    if feature_columns:
        numeric = pd.DataFrame(index=frame.index)
        for column in feature_columns:
            try:
                numeric[column] = pd.to_numeric(frame[column], errors="raise").astype(
                    "float64"
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{source_id} feature coverage column {column} is not float64"
                ) from error
        nonmissing = numeric.notna()
        nonfinite = numeric.notna() & ~np.isfinite(numeric)
        if nonfinite.any().any():
            raise ValueError(f"{source_id} has nonfinite model feature coverage")
        if (unavailable & nonmissing.any(axis=1)).any():
            raise ValueError(
                f"{source_id} unavailable source values must remain NaN"
            )
        coverage = nonmissing.any(axis=1)

    eligible = audited["eligible"] & ~unavailable & coverage
    margin = audited["cutoff_margin_seconds"]
    finite_margin = margin[margin.notna()]
    return {
        "row_count": int(len(frame)),
        "unique_hours": int(targets.nunique()),
        "first_target_time": targets.min().isoformat(),
        "last_target_time": targets.max().isoformat(),
        "eligible_rows": int(eligible.sum()),
        "minimum_cutoff_margin_seconds": (
            float(finite_margin.min()) if not finite_margin.empty else ""
        ),
    }


def _expected_hours(spec: Mapping[str, object], contract: Mapping[str, object]) -> int:
    return int(spec.get("expected_target_hours", contract["expected_target_hours"]))


def _validate_expected_range(
    source_id: str, profile: Mapping[str, object], spec: Mapping[str, object]
) -> None:
    expected_hours = spec.get("expected_target_hours")
    if expected_hours is not None and int(profile["unique_hours"]) != int(expected_hours):
        raise ValueError(f"{source_id} expected target-hour range mismatch")
    for key, profile_key in (
        ("expected_start", "first_target_time"),
        ("expected_end", "last_target_time"),
    ):
        if key not in spec:
            continue
        if _as_kst(spec[key]) != _as_kst(profile[profile_key]):
            raise ValueError(f"{source_id} expected date range mismatch")


def build_source_inventory(
    root: Path,
    contract: Mapping[str, object],
    *,
    _headers: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Reconcile source paths and point-in-time evidence without target values."""

    root = Path(root)
    _reject_open_meteo(contract, "external source contract")
    external_root = _external_root(root, contract)
    sample_path = root / "open" / "sample_submission.csv"
    sample = pd.read_csv(sample_path, usecols=["forecast_kst_dtm"])
    if _timestamp_series(sample["forecast_kst_dtm"]).duplicated().any():
        raise ValueError("sample target timestamps are not unique")
    headers = dict(_headers or _capture_header_snapshot(root, contract))
    v6_states = _load_v6_source_states(root)
    rows: list[dict[str, object]] = []

    blocks = contract.get("blocks")
    if not isinstance(blocks, Mapping):
        raise ValueError("external source contract lacks blocks")
    evidence_classes = set(contract.get("availability_evidence_classes", []))
    for source_id, raw_spec in blocks.items():
        if not isinstance(raw_spec, Mapping):
            raise ValueError(f"invalid source specification: {source_id}")
        spec = dict(raw_spec)
        evidence = str(spec.get("availability_evidence", ""))
        if evidence_classes and evidence not in evidence_classes:
            raise ValueError(f"{source_id} has unrecognized availability evidence")
        wide_path = external_root / str(spec["wide"])
        if not wide_path.is_file():
            raise ValueError(f"{source_id} wide path is missing: {wide_path}")
        _validate_evidence_files(external_root, str(source_id), spec)
        profile = _source_profile(
            wide_path,
            str(source_id),
            spec,
            contract,
            headers[str(source_id)],
        )
        if not bool(spec.get("static", False)):
            _validate_expected_range(str(source_id), profile, spec)

        v6_state = v6_states.get(str(source_id), {})
        local_state = str(v6_state.get("local_state", "ELIGIBLE_FOR_LOCAL_EXPERIMENT"))
        provenance = str(v6_state.get("submission_state", "LOCAL_ONLY_PROVENANCE"))
        if evidence == "ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE":
            provenance = "BLOCKED_PROVENANCE"
        allowed_targets = _scope_for_source(str(source_id))
        expected = (
            0 if bool(spec.get("static", False)) else _expected_hours(spec, contract)
        )
        for target in TARGETS:
            if target in allowed_targets and not local_state.startswith("BLOCKED"):
                scope_state = "MODEL_ELIGIBLE"
                exclusion_reason = ""
            elif source_id == "ecmwf_det":
                scope_state = "EXCLUDED_TARGET_SCOPE"
                exclusion_reason = "ECMWF_DETERMINISTIC_G3_ONLY"
            else:
                scope_state = "EXCLUDED_NOT_V9_SOURCE"
                exclusion_reason = (
                    local_state
                    if local_state.startswith("BLOCKED")
                    else "SOURCE_NOT_IN_V9_CATALOG"
                )
            rows.append(
                {
                    "source_id": source_id,
                    "source_family": str(spec.get("source_family", source_id)),
                    "target": target,
                    "wide_path": wide_path.relative_to(root).as_posix()
                    if wide_path.is_relative_to(root)
                    else wide_path.as_posix(),
                    "row_count": profile["row_count"],
                    "unique_hours": profile["unique_hours"],
                    "first_target_time": profile["first_target_time"],
                    "last_target_time": profile["last_target_time"],
                    "eligible_rows": profile["eligible_rows"],
                    "missing_rows": max(expected - int(profile["eligible_rows"]), 0),
                    "minimum_cutoff_margin_seconds": profile[
                        "minimum_cutoff_margin_seconds"
                    ],
                    "availability_evidence": evidence,
                    "provenance_state": provenance,
                    "model_scope_state": scope_state,
                    "exclusion_reason": exclusion_reason,
                }
            )
    return pd.DataFrame(rows, columns=SOURCE_INVENTORY_COLUMNS)


def _catalog_block_order(catalog: object) -> tuple[str, ...]:
    ordered: list[str] = []
    for candidate in getattr(catalog, "candidates"):
        for block in getattr(candidate, "blocks"):
            name = str(block)
            if name not in ordered:
                ordered.append(name)
    return tuple(ordered)


def _target_suffix_scope(feature: str) -> tuple[str, ...]:
    lowered = feature.lower()
    matches = re.findall(r"(?:^|_)g([123])(?:_|$)", lowered)
    if not matches:
        return TARGETS
    return tuple(f"kpx_group_{value}" for value in dict.fromkeys(matches))


def _forbidden_reason(
    feature: str, contract: Mapping[str, object], block_id: str
) -> str:
    lowered = feature.lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
    tokens = set(normalized.split("_"))
    target_column = str(contract.get("forecast_time_column", "forecast_kst_dtm"))
    if _OPEN_METEO.search(feature):
        return "FORBIDDEN_OPEN_METEO_SOURCE"
    if feature == target_column:
        return "JOIN_KEY_METADATA"
    forbidden = {
        re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
        for value in contract.get("forbidden_model_columns", [])
    }
    if (
        tokens.intersection(
            {
                "actual",
                "actuals",
                "groundtruth",
                "groundtruths",
                "label",
                "labels",
                "metric",
                "metrics",
                "oof",
                "prediction",
                "predictions",
                "residual",
                "residuals",
                "score",
                "scores",
                "target",
                "targets",
                "truth",
                "truths",
            }
        )
        or any(value and value in normalized for value in forbidden)
        or re.search(r"(?:^|_)kpx_group_[123](?:_|$)", normalized)
    ):
        return "LABEL_OR_PREDICTION_FIELD"
    if _TIME_TOKEN.search(lowered):
        return "RAW_TIME_METADATA"
    if _PROVIDER_TOKEN.search(lowered):
        return "PROVIDER_IDENTITY_METADATA"
    if any(
        token in lowered
        for token in (
            "calendar_split",
            "collection_window",
            "grid_resolution",
            "interpolation_interval",
            "later_issue_fallback",
            "lead_hours",
            "operational_day",
            "selection_state",
            "source_status",
        )
    ) or _is_later_issue_signal_column(feature):
        return "PERIOD_OR_SOURCE_METADATA"
    if "filled" in lowered or "fill_source" in lowered:
        return "UNFROZEN_SOURCE_SUBSTITUTION"
    if block_id == "ecmwf_det" and "_g1" in lowered or (
        block_id == "ecmwf_det" and "_g2" in lowered
    ):
        return "ECMWF_DETERMINISTIC_G3_ONLY"
    return ""


def _feature_entry(
    *,
    feature: str,
    dtype: str,
    block_id: str,
    target_scope: Sequence[str],
    source_lineage: Sequence[str],
    is_quality_flag: bool,
    forbidden_reason: str,
) -> dict[str, object]:
    return {
        "feature": feature,
        "dtype": dtype,
        "block_id": block_id,
        "target_scope": list(target_scope),
        "source_lineage": list(source_lineage),
        "is_quality_flag": bool(is_quality_flag),
        "forbidden_reason": forbidden_reason,
    }


def _feature_inventory_entries(
    root: Path,
    inventory: pd.DataFrame,
    contract: Mapping[str, object],
    catalog: object,
    *,
    _headers: Mapping[str, Sequence[str]] | None = None,
) -> list[dict[str, object]]:
    native: list[dict[str, object]] = []
    for raw in contract.get("native_columns", []):
        if not isinstance(raw, Mapping):
            raise ValueError("native column entries must be objects")
        feature = str(raw["feature"])
        native.append(
            _feature_entry(
                feature=feature,
                dtype=str(raw["dtype"]),
                block_id="native",
                target_scope=tuple(raw.get("target_scope", TARGETS)),
                source_lineage=tuple(raw.get("source_lineage", ("native",))),
                is_quality_flag=bool(raw.get("is_quality_flag", False)),
                forbidden_reason=_forbidden_reason(feature, contract, "native"),
            )
        )

    blocks = contract["blocks"]
    headers = dict(_headers or _capture_header_snapshot(Path(root), contract))
    entries: list[dict[str, object]] = list(native)
    for block_id in _catalog_block_order(catalog):
        source_id = _BLOCK_TO_SOURCE.get(block_id)
        if source_id is None or source_id not in blocks:
            continue
        columns = list(headers[source_id])
        _reject_open_meteo(columns, f"{source_id} wide header")
        scoped = inventory.loc[inventory["source_id"].eq(source_id)]
        eligible_targets = tuple(
            target
            for target in TARGETS
            if (
                not scoped.loc[scoped["target"].eq(target)].empty
                and scoped.loc[scoped["target"].eq(target), "model_scope_state"]
                .eq("MODEL_ELIGIBLE")
                .all()
            )
        )
        for feature in sorted(map(str, columns)):
            suffix_scope = _target_suffix_scope(feature)
            target_scope = tuple(
                target for target in eligible_targets if target in suffix_scope
            )
            reason = _forbidden_reason(feature, contract, block_id)
            if not target_scope and not reason:
                reason = "SOURCE_TARGET_SCOPE_EXCLUDED"
            entries.append(
                _feature_entry(
                    feature=feature,
                    dtype="float64",
                    block_id=block_id,
                    target_scope=target_scope,
                    source_lineage=(source_id,),
                    is_quality_flag=bool(_QUALITY_TOKEN.search(feature)),
                    forbidden_reason=reason,
                )
            )
    return entries


def _enforce_frozen_manifest_contracts(
    allowed: Sequence[Mapping[str, object]],
    catalog: object,
    v9_contract: V9Contract,
    mos_contract: V9MOSContract,
) -> dict[str, object]:
    caps = {key: int(value) for key, value in v9_contract.feature_caps.items()}
    if caps.get("interaction") != 64:
        raise ValueError("interaction frozen cap must equal 64")
    if caps.get("mos") != 6 or len(mos_contract.columns) != 6:
        raise ValueError("MOS frozen contract must contain exactly 6 columns")
    catalog_blocks = set(_catalog_block_order(catalog))
    if not {"interaction", "mos"}.issubset(catalog_blocks):
        raise ValueError("catalog must predeclare interaction and MOS blocks")
    for block_id in ("kma_compact", "gefs", "ecmwf_det"):
        cap = caps[block_id]
        for target in TARGETS:
            count = sum(
                1
                for entry in allowed
                if entry["block_id"] == block_id
                and target in entry["target_scope"]
            )
            if count > cap:
                raise ValueError(
                    f"{block_id} feature cap {cap} exceeded for {target}: {count}"
                )
    return {
        "frozen_caps": caps,
        "deferred_blocks": {
            "interaction": {
                "state": "NOT_MATERIALIZED",
                "maximum_columns": caps["interaction"],
            },
            "mos": {
                "state": "NOT_MATERIALIZED",
                "exact_columns": caps["mos"],
                "contract_columns": list(mos_contract.columns),
            },
        },
    }


def build_feature_manifest(
    root: Path,
    inventory: pd.DataFrame,
    contract: Mapping[str, object],
    catalog: object,
    *,
    _headers: Mapping[str, Sequence[str]] | None = None,
    _entries: Sequence[Mapping[str, object]] | None = None,
    _v9_contract: V9Contract | None = None,
    _mos_contract: V9MOSContract | None = None,
) -> dict[str, object]:
    """Build a deterministic ordered manifest using external headers only."""

    _reject_open_meteo(contract, "external source contract")
    entries = list(
        _entries
        or _feature_inventory_entries(
            root, inventory, contract, catalog, _headers=_headers
        )
    )
    allowed = [entry for entry in entries if not entry["forbidden_reason"]]
    for entry in allowed:
        if tuple(entry) != FEATURE_ENTRY_COLUMNS:
            raise AssertionError("feature entry schema drift")
    payload: dict[str, object] = {
        "version": "gbdt_v9_feature_manifest_v1",
        "manifest_kind": "SOURCE_ALLOWLIST_MANIFEST",
        "source_contract_version": str(contract.get("version", "unknown")),
        "catalog_version": str(getattr(catalog, "version", "unknown")),
        "ordering": "native_then_catalog_block_then_lexical_feature",
        "final_candidate_schema": {
            "state": "REQUIRED_BEFORE_CANDIDATE_METRICS",
            "separate_self_hash_required": True,
            "phase0_manifest_mutation_allowed": False,
        },
        "features": allowed,
    }
    if _v9_contract is None and _mos_contract is None:
        v9_path = Path(root) / "configs" / "gbdt_v9_contract.json"
        mos_path = Path(root) / "configs" / "gbdt_v9_mos_contract.json"
        if v9_path.is_file() != mos_path.is_file():
            raise ValueError("V9 and MOS contracts must both be present")
        if v9_path.is_file():
            _v9_contract = load_v9_contract(v9_path)
            _mos_contract = load_v9_mos_contract(mos_path)
    if _v9_contract is not None and _mos_contract is not None:
        payload.update(
            _enforce_frozen_manifest_contracts(
                allowed, catalog, _v9_contract, _mos_contract
            )
        )
    payload["config_sha256"] = canonical_sha256(payload)
    return payload


def _load_v9_context(
    root: Path, contract: Mapping[str, object]
) -> tuple[V9Contract, V9Catalog, V9MOSContract]:
    catalog_path = root / "configs" / "gbdt_v9_candidate_catalog.json"
    v9_path = root / "configs" / "gbdt_v9_contract.json"
    mos_path = root / "configs" / "gbdt_v9_mos_contract.json"
    if not catalog_path.is_file() or not v9_path.is_file() or not mos_path.is_file():
        raise ValueError(
            "V9 contract, candidate catalog, and MOS contract must all be present"
        )
    v9_contract = load_v9_contract(v9_path)
    catalog = load_v9_catalog(catalog_path, v9_contract)
    mos_contract = load_v9_mos_contract(mos_path)
    return v9_contract, catalog, mos_contract


def _json_bytes(payload: Mapping[str, object]) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _availability_semantics(
    contract: Mapping[str, object], source_inventory: pd.DataFrame
) -> dict[str, dict[str, object]]:
    blocks = contract.get("blocks", {})
    semantics: dict[str, dict[str, object]] = {}
    if not isinstance(blocks, Mapping):
        return semantics
    for source_id, spec in blocks.items():
        if not isinstance(spec, Mapping):
            continue
        evidence = str(spec.get("availability_evidence", ""))
        if evidence != "ISSUE_TIME_WITHOUT_PUBLICATION_EVIDENCE":
            continue
        states = set(
            source_inventory.loc[
                source_inventory["source_id"].eq(source_id), "provenance_state"
            ].astype(str)
        )
        if states != {"BLOCKED_PROVENANCE"}:
            raise ValueError(
                f"{source_id} issue-only availability proxy must remain provenance-blocked"
            )
        semantics[str(source_id)] = {
            "contract_evidence": evidence,
            "phase0_availability": "ISSUE_TIME_ONLY_PROXY",
            "publication_evidence_verified": False,
            "eligibility_scope": "LOCAL_PHASE0_ONLY",
            "submission_provenance_state": "BLOCKED_PROVENANCE",
        }
    return semantics


def _atomic_write_group(files: Mapping[Path, bytes]) -> None:
    transaction_id = uuid.uuid4().hex
    staged: list[tuple[Path, Path]] = []
    backups: dict[Path, Path | None] = {}
    snapshots_complete = False
    try:
        for path, content in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{transaction_id}.tmp")
            temporary.write_bytes(content)
            staged.append((temporary, path))
        for _, path in staged:
            if path.exists():
                backup = path.with_name(f".{path.name}.{transaction_id}.bak")
                shutil.copy2(path, backup)
                backups[path] = backup
            else:
                backups[path] = None
        snapshots_complete = True
        for temporary, path in staged:
            temporary.replace(path)
    except Exception:
        if snapshots_complete:
            for path, backup in backups.items():
                if backup is None:
                    path.unlink(missing_ok=True)
                else:
                    backup.replace(path)
        raise
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        for backup in backups.values():
            if backup is not None:
                backup.unlink(missing_ok=True)


def _feature_inventory_frame(entries: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for entry in entries:
        row = dict(entry)
        row["target_scope"] = "|".join(map(str, row["target_scope"]))
        row["source_lineage"] = "|".join(map(str, row["source_lineage"]))
        rows.append(row)
    return pd.DataFrame(rows, columns=FEATURE_ENTRY_COLUMNS)


def run_phase0(
    root: Path,
    output_dir: Path,
    *,
    write_config: Path | None = None,
) -> dict[str, object]:
    """Run the teacher-blind Phase 0 audit and atomically freeze outputs."""

    root = Path(root).resolve()
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    contract_path = root / "configs" / "gbdt_v6_external_data_contract.json"
    contract = _read_json(contract_path)
    v9_contract, catalog, mos_contract = _load_v9_context(root, contract)
    headers = _capture_header_snapshot(root, contract)
    source_inventory = build_source_inventory(root, contract, _headers=headers)
    entries = _feature_inventory_entries(
        root, source_inventory, contract, catalog, _headers=headers
    )
    manifest = build_feature_manifest(
        root,
        source_inventory,
        contract,
        catalog,
        _headers=headers,
        _entries=entries,
        _v9_contract=v9_contract,
        _mos_contract=mos_contract,
    )
    feature_inventory = _feature_inventory_frame(entries)

    config_path = write_config or root / "configs" / "gbdt_v9_feature_manifest.json"
    if not config_path.is_absolute():
        config_path = root / config_path
    source_path = output_dir / "gbdt_v9_source_inventory.csv"
    feature_path = output_dir / "gbdt_v9_feature_inventory.csv"
    audit_path = output_dir / "gbdt_v9_integrity_audit.json"
    manifest_content = _json_bytes(manifest)
    source_content = _csv_bytes(source_inventory)
    feature_content = _csv_bytes(feature_inventory)

    audit_payload: dict[str, object] = {
        "version": "gbdt_v9_integrity_audit_v1",
        "status": "PASS",
        "teacher_blind": True,
        "source_contract": contract_path.relative_to(root).as_posix(),
        "sample_timestamp_source": "open/sample_submission.csv",
        "source_rows": int(len(source_inventory)),
        "allowed_feature_count": int(len(manifest["features"])),
        "rejected_feature_count": int(feature_inventory["forbidden_reason"].ne("").sum()),
        "manifest_config_sha256": manifest["config_sha256"],
        "availability_semantics": _availability_semantics(
            contract, source_inventory
        ),
        "artifact_sha256": {
            config_path.relative_to(root).as_posix(): _sha256_bytes(manifest_content),
            source_path.relative_to(root).as_posix(): _sha256_bytes(source_content),
            feature_path.relative_to(root).as_posix(): _sha256_bytes(feature_content),
        },
        "read_policy": {
            "external_contract_paths_only": True,
            "sample_timestamp_column_only": True,
            "target_values_read": False,
            "prediction_values_read": False,
            "score_values_read": False,
        },
    }
    audit_payload["config_sha256"] = canonical_sha256(audit_payload)
    audit_content = _json_bytes(audit_payload)
    _atomic_write_group(
        {
            config_path: manifest_content,
            source_path: source_content,
            feature_path: feature_content,
            audit_path: audit_content,
        }
    )
    return audit_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit V9 point-in-time external sources without target values"
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--write-config",
        type=Path,
        default=Path("configs/gbdt_v9_feature_manifest.json"),
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/analysis_runs")
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_phase0(
        args.root, args.report_dir, write_config=args.write_config
    )
    print(f"status={result['status']}")
    print(f"manifest_sha256={result['manifest_config_sha256']}")
    print(f"source_rows={result['source_rows']}")
    print(f"allowed_feature_count={result['allowed_feature_count']}")


if __name__ == "__main__":
    main()

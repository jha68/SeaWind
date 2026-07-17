from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, cast

import pandas as pd


FROZEN_V3_ACTUAL = {
    "total": 0.6291529638,
    "one_minus_nmae": 0.8698336600,
    "ficr": 0.3884722676,
}

CANONICAL_INPUT_ROLES = {
    "phase0": "reports/analysis_runs/gbdt_v6_phase0_decision.json",
    "phase2": "reports/gbdt_v6_candidate_decisions.json",
    "phase3a": "reports/gbdt_v6_phase3a_decisions.json",
    "phase4a": "reports/gbdt_v6_phase4a_decisions.json",
    "v6_plan": "docs/gbdt_weighted_ensemble_upgrade_plan_v6.md",
    "anchor_registry": "configs/gbdt_v6_anchor_registry.json",
}

FORBIDDEN_FINAL_ARTIFACTS = (
    "open/gbdt_weighted_ensemble_v6_submit.csv",
    "configs/gbdt_v6_final_weights.json",
    "reports/analysis_runs/gbdt_v6_phase5_forward_nested.json",
    "reports/analysis_runs/gbdt_v6_phase6_submission_decision.json",
)

V7_HANDOFF_HYPOTHESES = (
    "원시 LDAPS/GFS 결측에 대한 deterministic fallback",
    "LDAPS–GFS 고-disagreement에서 외부예보 합의에 의한 source arbitration",
    "앞 두 구조가 통과한 경우에만 제한적으로 여는 bounded residual correction",
)

_MANIFEST_PHASE_ROLES = ("phase0", "phase2", "phase3a", "phase4a")
_V3_REGISTRY_COLUMNS = {
    "actual_total_score": "total",
    "actual_one_minus_nmae": "one_minus_nmae",
    "actual_ficr": "ficr",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_strict_json(path: Path) -> dict[str, object]:
    def reject_constant(value: str) -> object:
        raise ValueError(
            f"{path} is not strict JSON: non-finite constant {value!r}"
        )

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=reject_constant
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not strict JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not strict JSON object")
    return cast(dict[str, object], payload)


def _path_from_root(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def _relative_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"input path is outside closeout root: {path}") from exc


def _require_input_file(root: Path, relative_path: str, role: str) -> Path:
    path = root / relative_path
    if not path.is_file():
        raise ValueError(f"missing required {role} input: {relative_path}")
    return path


def resolve_v6_closeout_inputs(
    root: Path, manifest_path: Path
) -> dict[str, Path]:
    root = root.resolve()
    manifest_path = _path_from_root(root, manifest_path)
    manifest = validate_strict_json(manifest_path)
    resolved: dict[str, Path] = {}

    for role in _MANIFEST_PHASE_ROLES:
        section = manifest.get(role)
        if not isinstance(section, Mapping):
            raise ValueError(f"manifest is missing {role} section")
        registered_path = section.get("decision")
        canonical_path = CANONICAL_INPUT_ROLES[role]
        if registered_path != canonical_path:
            raise ValueError(
                f"manifest {role} decision role mismatch: "
                f"expected {canonical_path!r}, got {registered_path!r}"
            )
        resolved[role] = _require_input_file(root, canonical_path, role)

    for role in ("v6_plan", "anchor_registry"):
        relative_path = CANONICAL_INPUT_ROLES[role]
        resolved[role] = _require_input_file(root, relative_path, role)

    return resolved


def _require_exact_count(
    payload: Mapping[str, object], field: str, expected: int
) -> int:
    actual = payload.get(field)
    if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
        raise ValueError(f"{field} must be {expected}, got {actual!r}")
    return actual


def _require_exact_value(
    payload: Mapping[str, object], field: str, expected: object
) -> object:
    actual = payload.get(field)
    if actual != expected:
        raise ValueError(f"{field} must be {expected!r}, got {actual!r}")
    return actual


def _validate_phase_states(
    phase0: Mapping[str, object],
    phase2: Mapping[str, object],
    phase3a: Mapping[str, object],
    phase4a: Mapping[str, object],
) -> dict[str, int]:
    _require_exact_value(phase0, "phase0_local_gate", "PASS")
    submission_gate = phase0.get("phase0_submission_gate")
    if not isinstance(submission_gate, str) or submission_gate not in {
        "BLOCKED",
        "BLOCKED_PROVENANCE",
    }:
        raise ValueError(
            "phase0_submission_gate must be provenance-blocked, "
            f"got {submission_gate!r}"
        )
    if phase0.get("phase1_authorized") is not True:
        raise ValueError(
            f"phase1_authorized must be True, got {phase0.get('phase1_authorized')!r}"
        )

    phase2_direct = _require_exact_count(phase2, "direct_promotion_count", 0)
    phase3a_conditional = _require_exact_count(
        phase3a, "conditional_only_count", 2
    )
    _require_exact_count(phase3a, "family_transfer_confirmed_count", 0)
    phase4a_strong = _require_exact_count(phase4a, "strong_pass_count", 0)
    _require_exact_value(
        phase4a, "phase5_status", "CLOSED_NO_DETECTABLE_REGIME"
    )
    if phase4a.get("submission_authorized") is not False:
        raise ValueError(
            "submission_authorized must be False, "
            f"got {phase4a.get('submission_authorized')!r}"
        )

    return {
        "phase2_direct": phase2_direct,
        "phase3a_conditional": phase3a_conditional,
        "phase4a_strong": phase4a_strong,
    }


def _validated_v3_actual(registry_path: Path) -> dict[str, float]:
    try:
        registry = pd.read_csv(registry_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"unable to read submission registry: {registry_path}") from exc

    required_columns = {"run_id", *_V3_REGISTRY_COLUMNS}
    missing_columns = required_columns.difference(registry.columns)
    if missing_columns:
        raise ValueError(
            "submission registry missing columns: " + ", ".join(sorted(missing_columns))
        )

    v3_rows = registry.loc[registry["run_id"].eq("gbdt_weighted_ensemble_v3")]
    if len(v3_rows) != 1:
        raise ValueError(
            "submission registry must contain exactly one "
            "gbdt_weighted_ensemble_v3 row"
        )

    row = v3_rows.iloc[0]
    for column, metric in _V3_REGISTRY_COLUMNS.items():
        try:
            actual = float(row[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"V3 actual {metric} is not numeric") from exc
        expected = FROZEN_V3_ACTUAL[metric]
        if not math.isfinite(actual) or not math.isclose(
            actual, expected, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                f"V3 actual {metric} drift: expected {expected:.10f}, got {actual!r}"
            )

    return dict(FROZEN_V3_ACTUAL)


def _input_artifact(root: Path, path: Path) -> dict[str, str]:
    return {"path": _relative_path(root, path), "sha256": file_sha256(path)}


def build_v6_closeout_state(
    root: Path, manifest_path: Path, registry_path: Path
) -> dict[str, object]:
    root = root.resolve()
    manifest_path = _path_from_root(root, manifest_path)
    registry_path = _path_from_root(root, registry_path)
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest input: {manifest_path}")
    if not registry_path.is_file():
        raise ValueError(f"missing submission registry input: {registry_path}")

    forbidden = [
        relative_path
        for relative_path in FORBIDDEN_FINAL_ARTIFACTS
        if (root / relative_path).exists()
    ]
    if forbidden:
        raise ValueError(
            "forbidden final artifact exists: " + ", ".join(sorted(forbidden))
        )

    resolved = resolve_v6_closeout_inputs(root, manifest_path)
    phase0 = validate_strict_json(resolved["phase0"])
    phase2 = validate_strict_json(resolved["phase2"])
    phase3a = validate_strict_json(resolved["phase3a"])
    phase4a = validate_strict_json(resolved["phase4a"])
    validate_strict_json(resolved["anchor_registry"])

    survivor_counts = _validate_phase_states(phase0, phase2, phase3a, phase4a)
    recommended_actual = _validated_v3_actual(registry_path)

    input_paths = {
        "manifest": manifest_path,
        **resolved,
        "submission_registry": registry_path,
    }
    input_artifacts = {
        role: _input_artifact(root, path) for role, path in input_paths.items()
    }

    return {
        "run_id": "gbdt_v6_core_closeout",
        "run_type": "analysis",
        "analysis_type": "gbdt_v6_core_closeout",
        "core_status": "COMPLETE",
        "promotion_decision": "RETAIN_V3",
        "recommended_run_id": "gbdt_weighted_ensemble_v3",
        "recommended_actual": recommended_actual,
        "survivor_counts": survivor_counts,
        "provenance_status": "BLOCKED_PROVENANCE",
        "submission_authorized": False,
        "phase5_status": "NOT_OPENED_BY_GATE",
        "phase6_status": "BLOCKED_NO_SURVIVOR_AND_PROVENANCE",
        "composition_status": "SKIPPED_NO_STRONG_EXTERNAL_REGIME",
        "v6_prediction_status": "NOT_CREATED_BY_GATE",
        "final_submission_path": None,
        "weight_path": None,
        "input_manifest_sha256": file_sha256(manifest_path),
        "input_artifacts": input_artifacts,
        "v7_handoff_hypotheses": list(V7_HANDOFF_HYPOTHESES),
    }

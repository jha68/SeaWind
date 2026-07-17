from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence, cast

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

CLOSEOUT_ANALYSIS_PATH = "reports/analysis_runs/gbdt_v6_core_closeout.json"
CLOSEOUT_REPORT_PATH = "reports/gbdt_v6_core_closeout_report_ko.md"
CLOSEOUT_PLAN_START = "<!-- GBDT_V6_CORE_CLOSEOUT_START -->"
CLOSEOUT_PLAN_END = "<!-- GBDT_V6_CORE_CLOSEOUT_END -->"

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


def _state_text(state: Mapping[str, object], field: str) -> str:
    value = state.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"closeout state {field} must be a non-empty string")
    return value


def _state_count(state: Mapping[str, object], field: str) -> int:
    survivor_counts = state.get("survivor_counts")
    if not isinstance(survivor_counts, Mapping):
        raise ValueError("closeout state survivor_counts must be an object")
    value = survivor_counts.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"closeout survivor count {field} must be an integer")
    return value


def _require_null_state_path(state: Mapping[str, object], field: str) -> None:
    if state.get(field) is not None:
        raise ValueError(f"closeout state {field} must be null")


def build_v6_closeout_report(state: Mapping[str, object]) -> str:
    core_status = _state_text(state, "core_status")
    promotion_decision = _state_text(state, "promotion_decision")
    recommended_run_id = _state_text(state, "recommended_run_id")
    provenance_status = _state_text(state, "provenance_status")
    phase5_status = _state_text(state, "phase5_status")
    phase6_status = _state_text(state, "phase6_status")
    phase2_direct = _state_count(state, "phase2_direct")
    phase3a_conditional = _state_count(state, "phase3a_conditional")
    phase4a_strong = _state_count(state, "phase4a_strong")
    _require_null_state_path(state, "final_submission_path")
    _require_null_state_path(state, "weight_path")

    recommended_actual = state.get("recommended_actual")
    if not isinstance(recommended_actual, Mapping):
        raise ValueError("closeout state recommended_actual must be an object")
    actual_values: dict[str, float] = {}
    for metric in ("total", "one_minus_nmae", "ficr"):
        value = recommended_actual.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"recommended_actual {metric} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"recommended_actual {metric} must be finite")
        actual_values[metric] = float(value)

    hypotheses = state.get("v7_handoff_hypotheses")
    if not isinstance(hypotheses, list) or not all(
        isinstance(item, str) and item for item in hypotheses
    ):
        raise ValueError("closeout state v7_handoff_hypotheses must be a string list")
    handoff_lines = "\n".join(
        f"{index}. {hypothesis}" for index, hypothesis in enumerate(hypotheses, 1)
    )

    return f"""# GBDT V6 Core 종료 보고서

## 최종 결정

- Core status: `{core_status} / {promotion_decision}`
- Recommended run: `{recommended_run_id}`
- V6 prediction: `NOT_CREATED_BY_GATE`
- Final submission: `null`
- Final weights: `null`

## Phase별 종료 요약

| Phase | 질문 | 종료 상태 | 생존 수 | 해석 |
|---|---|---|---:|---|
| 0 | 외부데이터 local/submission 적격성 | {core_status}/{provenance_status} | - | local 검증은 가능하지만 제출 provenance는 차단됨 |
| 1 | integration/control parity | COMPLETE | - | 기존 pipeline parity와 외부 block 계약 확인 |
| 2 | direct model promotion | CLOSED | {phase2_direct} | 전역 직접 승격 근거 없음 |
| 3A | conditional family candidates | COMPLETE | {phase3a_conditional} | 제한된 detector 질문으로만 유지 |
| 4A | detectable correction regime | CLOSED | {phase4a_strong} | 안정적인 교정 regime을 검출하지 못함 |
| 5 | forward-nested composition | {phase5_status} | - | strong external regime 부재로 열지 않음 |
| 6 | information submission | {phase6_status} | - | 생존 후보와 provenance가 모두 없어 차단 |

## 추천 anchor 실제 제출 점수

| run | total | 1-nMAE | FiCR |
|---|---:|---:|---:|
| `{recommended_run_id}` | {actual_values['total']:.10f} | {actual_values['one_minus_nmae']:.10f} | {actual_values['ficr']:.10f} |

## V7 handoff 가설

{handoff_lines}
"""


def _strict_json_text(payload: Mapping[str, object]) -> str:
    return (
        json.dumps(
            dict(payload),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _updated_manifest_text(
    manifest_path: Path, analysis_sha256: str, report_sha256: str
) -> str:
    manifest = validate_strict_json(manifest_path)
    manifest["closeout"] = {
        "analysis": CLOSEOUT_ANALYSIS_PATH,
        "analysis_sha256": analysis_sha256,
        "report": CLOSEOUT_REPORT_PATH,
        "report_sha256": report_sha256,
        "prediction": None,
        "final_submission": None,
        "final_weights": None,
    }
    return _strict_json_text(manifest)


def update_v6_manifest(
    manifest_path: Path, analysis_path: Path, report_path: Path
) -> None:
    if not analysis_path.is_file():
        raise ValueError(f"missing closeout analysis: {analysis_path}")
    if not report_path.is_file():
        raise ValueError(f"missing closeout report: {report_path}")
    manifest_text = _updated_manifest_text(
        manifest_path,
        file_sha256(analysis_path),
        file_sha256(report_path),
    )
    manifest_path.write_text(manifest_text, encoding="utf-8")


def _plan_closeout_block(state: Mapping[str, object]) -> str:
    core_status = _state_text(state, "core_status")
    promotion_decision = _state_text(state, "promotion_decision")
    recommended_run_id = _state_text(state, "recommended_run_id")
    phase4a_strong = _state_count(state, "phase4a_strong")
    phase5_status = _state_text(state, "phase5_status")
    phase6_status = _state_text(state, "phase6_status")
    _require_null_state_path(state, "final_submission_path")
    _require_null_state_path(state, "weight_path")
    return f"""{CLOSEOUT_PLAN_START}
## Core closeout

- Core status: `{core_status} / {promotion_decision}`
- Recommended run: `{recommended_run_id}`
- Phase 4A strong pass: `{phase4a_strong}`
- Phase 5: `{phase5_status}`
- Phase 6: `{phase6_status}`
- Final submission: `null`
- Final weights: `null`
{CLOSEOUT_PLAN_END}"""


def _updated_plan_text(plan_path: Path, state: Mapping[str, object]) -> str:
    plan_text = plan_path.read_text(encoding="utf-8")
    start_count = plan_text.count(CLOSEOUT_PLAN_START)
    end_count = plan_text.count(CLOSEOUT_PLAN_END)
    if start_count != end_count or start_count > 1:
        raise ValueError("V6 plan has malformed closeout markers")

    block = _plan_closeout_block(state)
    if start_count == 1:
        start_index = plan_text.index(CLOSEOUT_PLAN_START)
        end_index = plan_text.index(CLOSEOUT_PLAN_END, start_index)
        end_index += len(CLOSEOUT_PLAN_END)
        return plan_text[:start_index] + block + plan_text[end_index:]

    prefix = plan_text.rstrip()
    if not prefix:
        return block + "\n"
    return prefix + "\n\n" + block + "\n"


def update_v6_plan_closeout(
    plan_path: Path, state: Mapping[str, object]
) -> None:
    plan_path.write_text(_updated_plan_text(plan_path, state), encoding="utf-8")


def _input_artifact_sha256(
    state: Mapping[str, object], role: str
) -> str:
    input_artifacts = state.get("input_artifacts")
    if not isinstance(input_artifacts, Mapping):
        raise ValueError("closeout state input_artifacts must be an object")
    artifact = input_artifacts.get(role)
    if not isinstance(artifact, Mapping):
        raise ValueError(f"closeout state is missing {role} input artifact")
    sha256 = artifact.get("sha256")
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise ValueError(f"closeout state {role} SHA256 is invalid")
    return sha256


def _validate_writer_inputs(
    root: Path,
    state: Mapping[str, object],
    manifest_path: Path,
    plan_path: Path,
) -> None:
    forbidden = [
        relative_path
        for relative_path in FORBIDDEN_FINAL_ARTIFACTS
        if (root / relative_path).exists()
    ]
    if forbidden:
        raise ValueError(
            "forbidden final artifact exists: " + ", ".join(sorted(forbidden))
        )

    if not manifest_path.is_file():
        raise ValueError(f"missing manifest input: {manifest_path}")
    if not plan_path.is_file():
        raise ValueError(f"missing V6 plan input: {plan_path}")

    expected_manifest_sha256 = state.get("input_manifest_sha256")
    if not isinstance(expected_manifest_sha256, str):
        raise ValueError("closeout state input_manifest_sha256 is invalid")
    if expected_manifest_sha256 != _input_artifact_sha256(state, "manifest"):
        raise ValueError("closeout state manifest SHA256 values disagree")
    if file_sha256(manifest_path) != expected_manifest_sha256:
        raise ValueError("manifest changed after closeout state was built")
    if file_sha256(plan_path) != _input_artifact_sha256(state, "v6_plan"):
        raise ValueError("V6 plan changed after closeout state was built")

    expected_values = {
        "core_status": "COMPLETE",
        "promotion_decision": "RETAIN_V3",
        "recommended_run_id": "gbdt_weighted_ensemble_v3",
        "phase5_status": "NOT_OPENED_BY_GATE",
        "phase6_status": "BLOCKED_NO_SURVIVOR_AND_PROVENANCE",
    }
    for field, expected in expected_values.items():
        actual = state.get(field)
        if actual != expected:
            raise ValueError(
                f"closeout state {field} must be {expected!r}, got {actual!r}"
            )
    _require_null_state_path(state, "final_submission_path")
    _require_null_state_path(state, "weight_path")


def write_v6_closeout(
    root: Path,
    state: Mapping[str, object],
    manifest_path: Path,
    plan_path: Path,
) -> dict[str, Path]:
    root = root.resolve()
    manifest_path = _path_from_root(root, manifest_path)
    plan_path = _path_from_root(root, plan_path)
    _validate_writer_inputs(root, state, manifest_path, plan_path)

    analysis_path = root / CLOSEOUT_ANALYSIS_PATH
    report_path = root / CLOSEOUT_REPORT_PATH
    analysis_text = _strict_json_text(state)
    report_text = build_v6_closeout_report(state)
    manifest_text = _updated_manifest_text(
        manifest_path,
        _text_sha256(analysis_text),
        _text_sha256(report_text),
    )
    plan_text = _updated_plan_text(plan_path, state)

    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_path.write_text(analysis_text, encoding="utf-8")
    report_path.write_text(report_text, encoding="utf-8")
    manifest_path.write_text(manifest_text, encoding="utf-8")
    plan_path.write_text(plan_text, encoding="utf-8")
    return {"analysis": analysis_path, "report": report_path}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Persist the validated GBDT V6 core closeout."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path.cwd().resolve()
    state = build_v6_closeout_state(root, args.manifest, args.registry)
    outputs = write_v6_closeout(
        root=root,
        state=state,
        manifest_path=args.manifest,
        plan_path=args.plan,
    )
    summary = {
        "core_status": state["core_status"],
        "promotion_decision": state["promotion_decision"],
        "analysis_path": _relative_path(root, outputs["analysis"]),
        "report_path": _relative_path(root, outputs["report"]),
    }
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

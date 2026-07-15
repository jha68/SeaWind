from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


DIRECTION_SIGNAL_THRESHOLD = 0.0003
CHAMPION_THRESHOLD = 0.0005
REJECT_THRESHOLD = -0.0003

DEFAULT_REGISTRY_PATH = Path("reports/submissions/gbdt_v4_submission_registry.csv")
DEFAULT_PHASE4_PATH = Path("reports/analysis_runs/gbdt_v4_phase4_confirmatory.json")
DEFAULT_OUTPUT_PATH = Path("reports/analysis_runs/gbdt_v4_phase5_gate.json")
DEFAULT_REPORT_PATH = Path("reports/gbdt_v4_phase5_gate_report_ko.md")
DEFAULT_CLOSEOUT_OUTPUT_PATH = Path(
    "reports/analysis_runs/gbdt_v4_core_closeout.json"
)
DEFAULT_CLOSEOUT_REPORT_PATH = Path("reports/gbdt_v4_core_closeout_report_ko.md")


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def actual_gate_decision(
    *, actual_total_delta: float | None, core_gate: str
) -> dict[str, Any]:
    """Classify one Phase 4 contrast using the frozen V4 actual-score gates."""
    delta = _optional_float(actual_total_delta)
    core_pass = str(core_gate).upper() == "PASS"
    if delta is None:
        status = "WAITING_ACTUAL"
        reason = "실제 제출 점수가 아직 기록되지 않음"
    elif not core_pass and delta >= DIRECTION_SIGNAL_THRESHOLD:
        status = "AGGRESSIVE_ONLY"
        reason = "actual 방향은 양수지만 core/meta gate가 FAIL"
    elif delta >= CHAMPION_THRESHOLD:
        status = "CHAMPION_ELIGIBLE"
        reason = "actual +0.0005 이상이며 core/meta gate PASS"
    elif delta >= DIRECTION_SIGNAL_THRESHOLD:
        status = "OPEN_WEIGHT_SEARCH"
        reason = "actual +0.0003 이상 방향 신호와 core/meta gate PASS"
    elif delta <= REJECT_THRESHOLD:
        status = "REJECT_CHANGE"
        reason = "actual -0.0003 이하이므로 기본 champion 변경에서 제외"
    else:
        status = "STOP_REFINEMENT"
        reason = "actual 변화가 중립 구간이므로 동일 factor refinement 종료"
    weight_search_allowed = status in {"OPEN_WEIGHT_SEARCH", "CHAMPION_ELIGIBLE"}
    return {
        "status": status,
        "reason": reason,
        "weight_search_allowed": weight_search_allowed,
        "champion_eligible": status == "CHAMPION_ELIGIBLE",
    }


def _row_for_run(registry: pd.DataFrame, run_id: str) -> pd.Series:
    rows = registry.loc[registry["run_id"].astype(str).eq(str(run_id))]
    if len(rows) != 1:
        raise ValueError(f"Phase 5 gate requires exactly one registry row for {run_id}")
    return rows.iloc[0]


def _metric_delta(candidate: pd.Series, parent: pd.Series, metric: str) -> float | None:
    candidate_value = _optional_float(candidate.get(metric))
    parent_value = _optional_float(parent.get(metric))
    if candidate_value is None or parent_value is None:
        return None
    return candidate_value - parent_value


def build_phase5_gate_state(registry: pd.DataFrame, phase4: dict[str, Any]) -> dict[str, Any]:
    if phase4.get("analysis_type") != "gbdt_v4_phase4_confirmatory":
        raise ValueError("Phase 5 gate requires the Phase 4 confirmatory analysis")
    if "run_id" not in registry:
        raise ValueError("Phase 5 gate registry is missing run_id")

    candidates: list[dict[str, Any]] = []
    for queued in phase4.get("submit_queue", []):
        run_id = str(queued["run_id"])
        row = _row_for_run(registry, run_id)
        parent_run_value = row.get("parent_run_id")
        if parent_run_value is None or pd.isna(parent_run_value):
            raise ValueError(f"Phase 5 candidate is missing parent_run_id: {run_id}")
        parent_run_id = str(parent_run_value).strip()
        if not parent_run_id:
            raise ValueError(f"Phase 5 candidate is missing parent_run_id: {run_id}")
        parent = _row_for_run(registry, parent_run_id)
        actual_score = _optional_float(row.get("actual_total_score"))
        parent_score = _optional_float(parent.get("actual_total_score"))
        actual_delta = _optional_float(row.get("actual_total_delta"))
        if actual_delta is None and actual_score is not None and parent_score is not None:
            actual_delta = actual_score - parent_score
        decision = actual_gate_decision(
            actual_total_delta=actual_delta,
            core_gate=str(queued.get("core_gate", "FAIL")),
        )
        candidates.append(
            {
                "run_id": run_id,
                "parent_run_id": parent_run_id,
                "target": queued.get("target"),
                "changed_factor": queued.get("changed_factor"),
                "core_gate": queued.get("core_gate"),
                "submission_id": row.get("submission_id"),
                "submission_path": queued.get("submission_path"),
                "actual_total_score": actual_score,
                "actual_total_delta": actual_delta,
                "parent_actual_total_score": parent_score,
                "actual_one_minus_nmae": _optional_float(row.get("actual_one_minus_nmae")),
                "actual_one_minus_nmae_delta": _metric_delta(
                    row, parent, "actual_one_minus_nmae"
                ),
                "actual_ficr": _optional_float(row.get("actual_ficr")),
                "actual_ficr_delta": _metric_delta(row, parent, "actual_ficr"),
                "actual_status": decision["status"],
                "decision_reason": decision["reason"],
                "weight_search_allowed": decision["weight_search_allowed"],
                "champion_eligible": decision["champion_eligible"],
            }
        )

    active_search = any(row["weight_search_allowed"] for row in candidates)
    waiting = any(row["actual_status"] == "WAITING_ACTUAL" for row in candidates)
    if active_search:
        phase5_status = "READY_FOR_WEIGHT_SEARCH"
        next_action = "actual과 meta가 지지한 source를 중심으로 constrained weight contrast를 생성"
    elif waiting:
        phase5_status = "WAITING_ACTUAL"
        next_action = "Phase 4 READY 제출의 total, 1-nMAE, FiCR을 registry에 기록"
    else:
        phase5_status = "V3_RETAINED"
        next_action = "승격 가능한 source가 없으므로 V3를 유지하고 Phase 5 탐색 종료"

    return {
        "run_id": "gbdt_v4_phase5_gate",
        "run_type": "analysis",
        "analysis_type": "gbdt_v4_phase5_gate",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "description": "실제 제출 점수와 Phase 4 core/meta gate가 함께 확인된 경우에만 active ensemble weight search를 여는 Phase 5 승격 게이트입니다.",
        "phase5_status": phase5_status,
        "active_ensemble_weight_search": active_search,
        "composition_check_status": "BLOCKED_ACTUAL" if waiting else "NOT_STARTED",
        "final_submission_path": None,
        "next_action": next_action,
        "thresholds": {
            "direction_signal": DIRECTION_SIGNAL_THRESHOLD,
            "champion_eligible": CHAMPION_THRESHOLD,
            "reject_change": REJECT_THRESHOLD,
        },
        "candidate_count": len(candidates),
        "candidates": candidates,
        "artifacts": {
            "registry_path": str(DEFAULT_REGISTRY_PATH),
            "phase4_analysis_path": str(DEFAULT_PHASE4_PATH),
            "weight_path": None,
            "submission_path": None,
            "report_path": str(DEFAULT_REPORT_PATH),
        },
        "report_path": str(DEFAULT_REPORT_PATH),
        "report_ko_path": str(DEFAULT_REPORT_PATH),
    }


def build_core_closeout_state(phase5: dict[str, Any]) -> dict[str, Any]:
    """Build the terminal V4 core record after the frozen gate retains V3."""
    if phase5.get("analysis_type") != "gbdt_v4_phase5_gate":
        raise ValueError("V4 core closeout requires the Phase 5 gate analysis")
    if phase5.get("phase5_status") != "V3_RETAINED":
        raise ValueError("V4 core closeout requires a terminal V3_RETAINED gate")
    if phase5.get("active_ensemble_weight_search"):
        raise ValueError("V4 core closeout cannot retain V3 while weight search is active")

    candidates = list(phase5.get("candidates", []))
    if not candidates:
        raise ValueError("V4 core closeout requires at least one confirmatory candidate")
    if any(row.get("actual_status") == "WAITING_ACTUAL" for row in candidates):
        raise ValueError("V4 core closeout cannot contain WAITING_ACTUAL candidates")
    if any(row.get("weight_search_allowed") for row in candidates):
        raise ValueError("V4 core closeout cannot skip an allowed weight search")

    scored = [
        row for row in candidates if _optional_float(row.get("actual_total_score")) is not None
    ]
    if not scored:
        raise ValueError("V4 core closeout requires an actual confirmatory score")
    best = max(scored, key=lambda row: float(row["actual_total_score"]))
    recommended_run_id = str(best["parent_run_id"])
    recommended_score = _optional_float(best.get("parent_actual_total_score"))
    if recommended_score is None:
        candidate_score = _optional_float(best.get("actual_total_score"))
        candidate_delta = _optional_float(best.get("actual_total_delta"))
        if candidate_score is None or candidate_delta is None:
            raise ValueError("V4 core closeout cannot recover the retained V3 score")
        recommended_score = candidate_score - candidate_delta

    return {
        "run_id": "gbdt_v4_core_closeout",
        "run_type": "analysis",
        "analysis_type": "gbdt_v4_core_closeout",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "description": "고정된 실제 제출 승격 기준으로 V4 core를 종료하고 기존 V3 champion을 유지한 최종 의사결정 기록입니다.",
        "core_status": "COMPLETE",
        "promotion_decision": "RETAIN_V3",
        "recommended_run_id": recommended_run_id,
        "recommended_actual_total_score": recommended_score,
        "best_confirmatory_run_id": best["run_id"],
        "best_confirmatory_actual_total_score": _optional_float(
            best.get("actual_total_score")
        ),
        "best_confirmatory_actual_total_delta": _optional_float(
            best.get("actual_total_delta")
        ),
        "composition_check_status": "SKIPPED_NO_PROMOTED_COMPONENT",
        "composition_check_reason": "실제 방향 신호 기준을 통과한 신규 component가 없어 composition 검사를 실행하지 않음",
        "v4_prediction_status": "NOT_CREATED_BY_GATE",
        "v4_prediction_reason": "승격 가능한 후보가 없어 V4 가중치와 제출 파일을 생성하지 않음",
        "final_submission_path": None,
        "weight_path": None,
        "thresholds": dict(phase5.get("thresholds", {})),
        "candidate_count": len(candidates),
        "candidate_decisions": candidates,
        "next_research": "V3를 제출 champion으로 유지하고, V4 후속 연구는 새 독립 신호 또는 팀원 상위 제출 artifact 확보 후 재개",
        "artifacts": {
            "phase5_gate_path": str(DEFAULT_OUTPUT_PATH),
            "recommended_submission_path": "open/gbdt_weighted_ensemble_v3_submit.csv",
            "v4_weight_path": None,
            "v4_submission_path": None,
            "report_path": str(DEFAULT_CLOSEOUT_REPORT_PATH),
        },
        "report_path": str(DEFAULT_CLOSEOUT_REPORT_PATH),
        "report_ko_path": str(DEFAULT_CLOSEOUT_REPORT_PATH),
    }


def build_core_closeout_report(state: dict[str, Any]) -> str:
    delta = state["best_confirmatory_actual_total_delta"]
    rows = "\n".join(
        "| {run_id} | {score:.10f} | {delta:+.10f} | {status} |".format(
            run_id=row["run_id"],
            score=float(row["actual_total_score"]),
            delta=float(row["actual_total_delta"]),
            status=row["actual_status"],
        )
        for row in state["candidate_decisions"]
    )
    return f"""# GBDT V4 Core 종료 보고서

생성 시각: {state['created_at_utc']}

## 종료 결정

- Core 상태: **{state['core_status']}**
- 승격 결정: **{state['promotion_decision']} (V3 유지)**
- 권장 run: **{state['recommended_run_id']}**
- 권장 실제 총점: **{state['recommended_actual_total_score']:.10f}**
- 최고 확인 실험: **{state['best_confirmatory_run_id']}** (`{delta:+.10f}`)

실제 총점 변화가 방향 신호 기준 `+0.0003`에 미달해 active weight search를 열지 않았다. 따라서 신규 V4 component composition, 최종 가중치 및 제출 파일은 만들지 않고 V3를 유지한다.

## 확인 실험 판정

| Run | 실제 총점 | V3 대비 Δ | 판정 |
|---|---:|---:|---|
{rows}

## 산출물 상태

- Composition: **{state['composition_check_status']}**
- V4 prediction: **{state['v4_prediction_status']}**
- V4 weight path: `None`
- V4 submission path: `None`

## 다음 연구

{state['next_research']}
"""


def build_report(state: dict[str, Any]) -> str:
    rows = []
    for candidate in state["candidates"]:
        delta = candidate["actual_total_delta"]
        rows.append(
            "| {run_id} | {target} | {core_gate} | {delta} | {status} |".format(
                run_id=candidate["run_id"],
                target=candidate["target"],
                core_gate=candidate["core_gate"],
                delta="대기" if delta is None else f"{delta:+.10f}",
                status=candidate["actual_status"],
            )
        )
    table_rows = "\n".join(rows) or "| - | - | - | - | 후보 없음 |"
    if state["phase5_status"] == "WAITING_ACTUAL":
        guard_note = "실제 제출 점수가 없는 상태에서는 최종 가중치, composition 또는 V4 제출 파일을 만들지 않는다."
    elif state["active_ensemble_weight_search"]:
        guard_note = "실제 방향 신호로 weight search는 열렸지만, 최종 승격 검증 전에는 V4 제출 파일을 만들지 않는다."
    else:
        guard_note = "실제 결과가 승격 기준을 충족하지 않아 최종 가중치, composition 또는 V4 제출 파일을 만들지 않는다."
    return f"""# GBDT V4 Phase 5 승격 게이트

생성 시각: {state['created_at_utc']}

## 현재 상태

- Phase 5 상태: **{state['phase5_status']}**
- Active ensemble weight search: **{'OPEN' if state['active_ensemble_weight_search'] else 'CLOSED'}**
- Composition check: **{state['composition_check_status']}**
- 다음 작업: {state['next_action']}

{guard_note}

## 고정 판정 기준

- actual total `+0.0003` 이상: 유효한 방향 신호
- actual total `+0.0005` 이상 + core gate PASS: champion 후보
- actual total `-0.0003` 이하: 변경 제외
- `|delta| < 0.0003`: 동일 factor refinement 종료

## 후보 상태

| Run | Target | Core | Actual Δ | 판정 |
|---|---|---|---:|---|
{table_rows}
"""


def write_phase5_gate(
    state: dict[str, Any], output_path: Path, report_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_path.write_text(build_report(state), encoding="utf-8")


def write_core_closeout(
    state: dict[str, Any], output_path: Path, report_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_path.write_text(build_core_closeout_report(state), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the actual-score gate before GBDT V4 ensemble weight search."
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--phase4", type=Path, default=DEFAULT_PHASE4_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--closeout-output", type=Path, default=DEFAULT_CLOSEOUT_OUTPUT_PATH
    )
    parser.add_argument(
        "--closeout-report", type=Path, default=DEFAULT_CLOSEOUT_REPORT_PATH
    )
    args = parser.parse_args()

    registry = pd.read_csv(args.registry, encoding="utf-8-sig")
    phase4 = json.loads(args.phase4.read_text(encoding="utf-8"))
    state = build_phase5_gate_state(registry, phase4)
    write_phase5_gate(state, args.output, args.report)
    closeout = None
    if state["phase5_status"] == "V3_RETAINED":
        closeout = build_core_closeout_state(state)
        write_core_closeout(closeout, args.closeout_output, args.closeout_report)
    print(
        json.dumps(
            {
                "phase5_status": state["phase5_status"],
                "active_ensemble_weight_search": state[
                    "active_ensemble_weight_search"
                ],
                "output": str(args.output),
                "closeout_output": (
                    str(args.closeout_output) if closeout is not None else None
                ),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

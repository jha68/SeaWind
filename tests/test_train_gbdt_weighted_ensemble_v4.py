from __future__ import annotations

import pandas as pd

from train_gbdt_weighted_ensemble_v4 import (
    actual_gate_decision,
    build_core_closeout_state,
    build_core_closeout_report,
    build_report,
    build_phase5_gate_state,
)


def _registry(*, actual_delta: float | None = None) -> pd.DataFrame:
    actual_score = None if actual_delta is None else 0.6291529638 + actual_delta
    return pd.DataFrame(
        [
            {
                "submission_id": "1490717",
                "run_id": "gbdt_weighted_ensemble_v3",
                "submission_sha256": "parent-hash",
                "actual_total_score": 0.6291529638,
                "actual_one_minus_nmae": 0.86983366,
                "actual_ficr": 0.3884722676,
            },
            {
                "submission_id": "pending" if actual_delta is None else "new-id",
                "run_id": "gbdt_v4_confirm_g1_lgb_b010",
                "parent_run_id": "gbdt_weighted_ensemble_v3",
                "submission_sha256": "candidate-hash",
                "actual_total_score": actual_score,
                "actual_one_minus_nmae": None if actual_delta is None else 0.8700,
                "actual_ficr": None if actual_delta is None else 2 * actual_score - 0.8700,
                "actual_total_delta": actual_delta,
            },
        ]
    )


def _phase4(*, core_gate: str = "PASS") -> dict:
    return {
        "run_id": "gbdt_v4_phase4_confirmatory",
        "analysis_type": "gbdt_v4_phase4_confirmatory",
        "submit_queue": [
            {
                "run_id": "gbdt_v4_confirm_g1_lgb_b010",
                "target": "kpx_group_1",
                "changed_factor": "lightgbm_beta",
                "core_gate": core_gate,
                "submission_path": "open/gbdt_v4_confirm_g1_lgb_b010_submit.csv",
            }
        ],
    }


def test_actual_gate_waits_when_submission_result_is_missing() -> None:
    decision = actual_gate_decision(actual_total_delta=None, core_gate="PASS")

    assert decision["status"] == "WAITING_ACTUAL"
    assert decision["weight_search_allowed"] is False
    assert decision["champion_eligible"] is False


def test_actual_gate_opens_search_and_champion_thresholds() -> None:
    directional = actual_gate_decision(actual_total_delta=0.0003, core_gate="PASS")
    champion = actual_gate_decision(actual_total_delta=0.0005, core_gate="PASS")

    assert directional["status"] == "OPEN_WEIGHT_SEARCH"
    assert directional["weight_search_allowed"] is True
    assert directional["champion_eligible"] is False
    assert champion["status"] == "CHAMPION_ELIGIBLE"
    assert champion["weight_search_allowed"] is True
    assert champion["champion_eligible"] is True


def test_actual_gate_rejects_negative_and_stops_neutral_refinement() -> None:
    rejected = actual_gate_decision(actual_total_delta=-0.0003, core_gate="PASS")
    neutral = actual_gate_decision(actual_total_delta=0.000299, core_gate="PASS")
    meta_fail = actual_gate_decision(actual_total_delta=0.001, core_gate="FAIL")

    assert rejected["status"] == "REJECT_CHANGE"
    assert neutral["status"] == "STOP_REFINEMENT"
    assert meta_fail["status"] == "AGGRESSIVE_ONLY"
    assert meta_fail["weight_search_allowed"] is False


def test_phase5_state_blocks_weight_search_until_actual_is_recorded() -> None:
    state = build_phase5_gate_state(_registry(), _phase4())

    assert state["analysis_type"] == "gbdt_v4_phase5_gate"
    assert state["phase5_status"] == "WAITING_ACTUAL"
    assert state["active_ensemble_weight_search"] is False
    assert state["final_submission_path"] is None
    assert state["composition_check_status"] == "BLOCKED_ACTUAL"
    assert state["candidates"][0]["actual_status"] == "WAITING_ACTUAL"


def test_phase5_state_decomposes_actual_metric_deltas_and_opens_search() -> None:
    state = build_phase5_gate_state(_registry(actual_delta=0.0005), _phase4())
    candidate = state["candidates"][0]

    assert state["phase5_status"] == "READY_FOR_WEIGHT_SEARCH"
    assert state["active_ensemble_weight_search"] is True
    assert candidate["actual_status"] == "CHAMPION_ELIGIBLE"
    assert candidate["actual_total_delta"] == 0.0005
    assert candidate["actual_one_minus_nmae_delta"] == 0.8700 - 0.86983366
    assert candidate["actual_ficr_delta"] == (2 * (0.6291529638 + 0.0005) - 0.8700) - 0.3884722676


def test_phase5_report_explains_neutral_actual_instead_of_missing_actual() -> None:
    state = build_phase5_gate_state(_registry(actual_delta=0.0001), _phase4())

    report = build_report(state)

    assert "실제 제출 점수가 없는 상태" not in report
    assert "승격 기준을 충족하지 않아" in report


def test_core_closeout_retains_v3_without_creating_v4_submission() -> None:
    phase5 = build_phase5_gate_state(_registry(actual_delta=0.0001), _phase4())

    closeout = build_core_closeout_state(phase5)

    assert closeout["analysis_type"] == "gbdt_v4_core_closeout"
    assert closeout["core_status"] == "COMPLETE"
    assert closeout["promotion_decision"] == "RETAIN_V3"
    assert closeout["recommended_run_id"] == "gbdt_weighted_ensemble_v3"
    assert closeout["recommended_actual_total_score"] == 0.6291529638
    assert closeout["best_confirmatory_run_id"] == "gbdt_v4_confirm_g1_lgb_b010"
    assert closeout["best_confirmatory_actual_total_delta"] == 0.0001
    assert closeout["composition_check_status"] == "SKIPPED_NO_PROMOTED_COMPONENT"
    assert closeout["v4_prediction_status"] == "NOT_CREATED_BY_GATE"
    assert closeout["final_submission_path"] is None
    assert closeout["weight_path"] is None
    assert "V3 유지" in build_core_closeout_report(closeout)


def test_core_closeout_requires_a_terminal_v3_retained_gate() -> None:
    waiting = build_phase5_gate_state(_registry(), _phase4())
    active = build_phase5_gate_state(_registry(actual_delta=0.0005), _phase4())

    for state in (waiting, active):
        try:
            build_core_closeout_state(state)
        except ValueError as exc:
            assert "V3_RETAINED" in str(exc)
        else:
            raise AssertionError("non-terminal Phase 5 state must not be closed out")

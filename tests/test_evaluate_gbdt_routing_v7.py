import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from source_quality_gbdt_v7 import contract_config_sha256
from train_gbdt_source_experts_v7 import feature_lineage_content_sha256
from validation_gbdt_v3 import canonical_sha256
from evaluate_gbdt_routing_v7 import (
    INDEPENDENT_CONSENSUS_UNAVAILABLE,
    SAFETY_ONLY,
    actual_weighted_ficr_migration,
    arbitration_promotion_decision,
    assert_same_evaluation_keys,
    build_forward_nested_decision,
    coverage_shift_guard,
    freeze_v7_expert_output_manifest,
    hard_cohort_guard,
    missingness_promotion_decision,
    main,
    official_metrics_on_keys,
    passes_materiality_threshold,
    pooled_confirmatory_delta,
    prediction_volume_delta,
    select_policy,
)


KEYS = ["ID", "target", "fold", "year_month"]


def _rows(policy, fold, predictions, *, route="normal", actual=None, capacity=None):
    predictions = list(predictions)
    count = len(predictions)
    actual = list(actual if actual is not None else np.full(count, 100.0))
    capacity = list(capacity if capacity is not None else np.full(count, 120.0))
    return pd.DataFrame(
        {
            "ID": [f"{fold}-{index}" for index in range(count)],
            "target": "A",
            "fold": fold,
            "year_month": "2024-01",
            "route": route,
            "policy": policy,
            "actual": actual,
            "prediction": predictions,
            "capacity": capacity,
        }
    )


@pytest.fixture
def policy_metrics():
    rows = [
        ("anchor", fold, 0.0, 0.0)
        for fold in ("F1", "F2", "F3")
    ] + [
        ("safe", "F1", 0.0010, 0.0010),
        ("safe", "F2", 0.0008, 0.0007),
        ("safe", "F3", -0.0020, -0.0020),
        ("leaky", "F1", 0.0005, 0.0007),
        ("leaky", "F2", 0.1000, 0.1000),
        ("leaky", "F3", 0.2000, 0.2000),
    ]
    output = []
    for policy, fold, official_delta, ficr_delta in rows:
        official_rows = 100
        actual_mass = 1_000.0
        anchor_abs_sum = 10.0
        anchor_settlement = 2_000.0
        one_minus_nmae_delta = 2.0 * official_delta - ficr_delta
        output.append(
            {
                "policy": policy,
                "fold": fold,
                "official_delta": official_delta,
                "ficr_delta": ficr_delta,
                "official_rows": official_rows,
                "official_actual_mass": actual_mass,
                "candidate_absolute_error_rate_sum": (
                    anchor_abs_sum - one_minus_nmae_delta * official_rows
                ),
                "anchor_absolute_error_rate_sum": anchor_abs_sum,
                "candidate_settlement_value": (
                    anchor_settlement + ficr_delta * 4.0 * actual_mass
                ),
                "anchor_settlement_value": anchor_settlement,
                "migration_net": ficr_delta,
                "intervention_coverage": 0.10,
                "mean_absolute_prediction_delta": abs(official_delta),
                "promotion_eligible": True,
            }
        )
    return pd.DataFrame(output)


def test_forward_nested_selection_uses_history_only(policy_metrics):
    f2 = select_policy(policy_metrics, history_folds=("F1",), evaluation_fold="F2")
    f3 = select_policy(policy_metrics, history_folds=("F1", "F2"), evaluation_fold="F3")

    assert set(f2["selection_folds"]) == {"F1"}
    assert set(f3["selection_folds"]) == {"F1", "F2"}
    assert f2["selected_policy"] == "safe"
    assert f3["selected_policy"] == "leaky"
    assert "F3" not in f3["selection_metrics"]


def test_forward_selection_rejects_incomplete_duplicate_and_ineligible_policy_history(
    policy_metrics,
):
    incomplete = policy_metrics.loc[
        ~(
            policy_metrics["policy"].eq("leaky")
            & policy_metrics["fold"].eq("F2")
        )
    ].copy()
    incomplete.loc[
        incomplete["policy"].eq("leaky"), "official_delta"
    ] = 100.0
    selected = select_policy(
        incomplete, history_folds=("F1", "F2"), evaluation_fold="F3"
    )
    assert selected["selected_policy"] != "leaky"

    duplicated = pd.concat([policy_metrics, policy_metrics.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate policy/fold"):
        select_policy(
            duplicated, history_folds=("F1", "F2"), evaluation_fold="F3"
        )

    ineligible = policy_metrics.copy()
    ineligible.loc[ineligible["policy"].eq("leaky"), "promotion_eligible"] = False
    ineligible.loc[ineligible["policy"].eq("leaky"), "official_delta"] = 100.0
    selected = select_policy(
        ineligible, history_folds=("F1", "F2"), evaluation_fold="F3"
    )
    assert selected["selected_policy"] != "leaky"


def test_candidate_anchor_require_exact_keys_actual_and_capacity_on_f2_f3():
    anchor = pd.concat([_rows("anchor", "F2", [100]), _rows("anchor", "F3", [100])])
    candidate = anchor.assign(policy="candidate", prediction=101.0)
    assert_same_evaluation_keys(candidate, anchor, folds=("F2", "F3"))

    for column, value in (("ID", "other"), ("actual", 101.0), ("capacity", 121.0)):
        changed = candidate.copy()
        changed.loc[changed["fold"].eq("F3"), column] = value
        with pytest.raises(ValueError, match=column):
            assert_same_evaluation_keys(changed, anchor, folds=("F2", "F3"))


def test_f1_is_descriptive_only_for_confirmatory_metrics():
    anchor = pd.concat(
        [_rows("anchor", "F1", [100]), _rows("anchor", "F2", [100]), _rows("anchor", "F3", [100])]
    )
    candidate = anchor.assign(policy="candidate")
    candidate.loc[candidate["fold"].eq("F1"), "prediction"] = 1000

    result = pooled_confirmatory_delta(candidate, anchor)

    assert result["evaluation_folds"] == ["F2", "F3"]
    assert result["official_delta"] == pytest.approx(0.0)
    assert result["ficr_delta"] == pytest.approx(0.0)


def test_official_metric_uses_at_least_ten_percent_capacity():
    frame = _rows("candidate", "F2", [0.0, 89.0], actual=[5.0, 100.0], capacity=[100.0, 100.0])
    metrics = official_metrics_on_keys(frame, frame[KEYS])

    assert metrics["row_count"] == 1
    assert metrics["eligible_actual"] == pytest.approx(100.0)


def test_migration_delta_reconciles_actual_weighted_ficr():
    before = _rows(
        "anchor",
        "F2",
        [95.0, 93.0, 75.0],
        actual=[100.0, 100.0, 100.0],
        capacity=[100.0, 100.0, 100.0],
    )
    after = before.assign(policy="candidate", prediction=[93.0, 95.0, 95.0])

    matrix = actual_weighted_ficr_migration(before, after)
    before_metrics = official_metrics_on_keys(before, before[KEYS])
    after_metrics = official_metrics_on_keys(after, after[KEYS])

    assert set(matrix["before_class"]) == {4, 3, 0}
    assert set(matrix["after_class"]) == {4, 3}
    assert matrix["actual_weight"].sum() == pytest.approx(1.0)
    assert matrix["settlement_delta"].sum() == pytest.approx(
        after_metrics["ficr"] - before_metrics["ficr"], abs=1e-12
    )


def test_pooled_confirmatory_gate_accepts_total_or_ficr_threshold():
    assert passes_materiality_threshold(0.0003, 0.0)
    assert passes_materiality_threshold(0.0, 0.0006)
    assert not passes_materiality_threshold(0.000299, 0.000599)
    with pytest.raises(ValueError, match="finite"):
        passes_materiality_threshold(np.nan, 0.001)


def test_prediction_volume_delta_is_absolute_and_capped_at_five_percent():
    anchor = _rows("anchor", "F2", [100.0, 100.0])
    candidate = anchor.assign(policy="candidate", prediction=[105.0, 105.0])

    assert prediction_volume_delta(candidate, anchor) == pytest.approx(0.05)


def test_missingness_requires_nonnegative_f2_and_f3_and_coverage_gate():
    passing = {
        "fold_metrics": {"F2": {"official_delta": 0.0}, "F3": {"official_delta": 0.0001}},
        "pooled": {"official_delta": 0.0003, "ficr_delta": 0.0},
        "natural_evidence_status": "PROMOTION_EVIDENCE_READY",
        "normal_prediction_parity": True,
        "synthetic_baseline_guard_pass": True,
    }
    coverage = {"block": False}
    assert missingness_promotion_decision(passing, coverage)["promote"] is True

    failing = json.loads(json.dumps(passing))
    failing["fold_metrics"]["F3"]["official_delta"] = -1e-12
    decision = missingness_promotion_decision(failing, coverage)
    assert decision["promote"] is False
    assert "F3_NONNEGATIVE" in decision["failed_gates"]

    nonfinite = json.loads(json.dumps(passing))
    nonfinite["fold_metrics"]["F3"]["official_delta"] = float("nan")
    assert missingness_promotion_decision(nonfinite, coverage)["promote"] is False
    assert missingness_promotion_decision(passing, {})["promote"] is False
    safety = missingness_promotion_decision(
        {"natural_evidence_status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE"},
        {},
    )
    assert safety["status"] == SAFETY_ONLY


def test_arbitration_frozen_worst_target_hard_cohort_and_volume_gates():
    stage = {
        "fold_metrics": {
            "F2": {"official_delta": 0.0001},
            "F3": {"official_delta": 0.0001},
        },
        "pooled": {"official_delta": 0.0003, "ficr_delta": 0.0},
        "normal_low_gap_parity": True,
    }
    guards = {
        "worst_target_delta": -0.001,
        "hard_cohort_ficr_delta": -0.002,
        "absolute_volume_shift": 0.05,
        "correction_cap_pass": True,
        "weight_simplex_pass": True,
        "coverage_block": False,
    }
    assert arbitration_promotion_decision(stage, guards)["promote"] is True

    for field, value in (
        ("worst_target_delta", -0.001001),
        ("hard_cohort_ficr_delta", -0.002001),
        ("absolute_volume_shift", 0.050001),
    ):
        failed = dict(guards, **{field: value})
        assert arbitration_promotion_decision(stage, failed)["promote"] is False

    nonfinite = dict(guards, worst_target_delta=float("nan"))
    assert arbitration_promotion_decision(stage, nonfinite)["promote"] is False
    non_boolean = dict(guards, correction_cap_pass=float("nan"))
    assert arbitration_promotion_decision(stage, non_boolean)["promote"] is False

    assert arbitration_promotion_decision(
        {**stage, "normal_low_gap_parity": False}, guards
    )["promote"] is False

    negative_f3 = json.loads(json.dumps(stage))
    negative_f3["fold_metrics"]["F3"]["official_delta"] = -1e-12
    assert arbitration_promotion_decision(negative_f3, guards)["promote"] is False


def test_hard_cohort_guard_requires_anchor_owned_matching_evidence():
    anchor = _rows("anchor", "F2", [95.0, 93.0]).assign(
        is_hard_cohort=[True, False]
    )
    candidate = anchor.assign(policy="candidate", prediction=[96.0, 93.0])
    result = hard_cohort_guard(candidate, anchor)
    assert result["hard_cohort_evidence_ready"] is True
    assert np.isfinite(result["hard_cohort_ficr_delta"])

    missing = hard_cohort_guard(
        candidate.drop(columns="is_hard_cohort"),
        anchor.drop(columns="is_hard_cohort"),
    )
    assert missing["hard_cohort_evidence_ready"] is False
    assert np.isnan(missing["hard_cohort_ficr_delta"])

    changed = candidate.copy()
    changed["is_hard_cohort"] = [False, True]
    with pytest.raises(ValueError, match="frozen anchor"):
        hard_cohort_guard(changed, anchor)


def test_unavailable_consensus_is_a_normal_arbitration_closure():
    result = arbitration_promotion_decision(
        {"status": INDEPENDENT_CONSENSUS_UNAVAILABLE}, {}
    )

    assert result == {
        "status": INDEPENDENT_CONSENSUS_UNAVAILABLE,
        "promote": False,
        "normal_closure": True,
        "failed_gates": [],
    }


def test_coverage_guard_uses_target_route_fold_month_reference_and_absolute_or_relative_shift():
    dimensions = ["target", "route", "fold", "year_month"]
    oof = pd.DataFrame(
        [
            ["A", "normal", "F1", "2023-01", 0.49],
            ["A", "normal", "F2", "2024-01", 0.50],
            ["A", "normal", "F3", "2024-02", 0.51],
            ["A", "low_gap", "F1", "2023-01", 0.004],
            ["A", "low_gap", "F2", "2024-01", 0.005],
            ["A", "low_gap", "F3", "2024-02", 0.006],
        ],
        columns=dimensions + ["coverage"],
    )
    test = pd.DataFrame(
        [
            ["A", "normal", "2025-01", 0.61],
            ["A", "low_gap", "2025-01", 0.02],
        ],
        columns=["target", "route", "year_month", "coverage"],
    )

    result = coverage_shift_guard(oof, test)

    assert result.attrs["reference_dimensions"] == dimensions
    assert result.loc[result["route"].eq("normal"), "block"].item()
    low_gap = result.loc[result["route"].eq("low_gap")].iloc[0]
    assert low_gap["ratio_reference_only"]
    assert not low_gap["relative_warning"]
    assert result["block"].equals(result["absolute_block"] | result["relative_block"])


def test_build_decision_separates_natural_and_synthetic_and_hashes_inputs():
    all_results = {
        "natural": {"F1": {"status": SAFETY_ONLY}, "F2": {}, "F3": {}},
        "synthetic": {"F1": {}, "F2": {}, "F3": {}},
        "arbitration": {"status": INDEPENDENT_CONSENSUS_UNAVAILABLE},
    }

    decision = build_forward_nested_decision(
        all_results,
        "catalog-sha",
        "contract-sha",
        "contract-file-sha",
    )

    assert decision["catalog_hash"] == "catalog-sha"
    assert decision["contract_hash"] == "contract-sha"
    assert decision["routing_catalog_sha256"] == "catalog-sha"
    assert decision["contract_sha256"] == "contract-sha"
    assert decision["contract_file_sha256"] == "contract-file-sha"
    assert decision["final_submission_path"] is None
    assert set(decision["score_files"]) == {"natural", "synthetic"}
    assert decision["score_files"]["natural"] != decision["score_files"]["synthetic"]
    assert decision["natural"]["F1"]["status"] == SAFETY_ONLY
    assert decision["arbitration"]["status"] == INDEPENDENT_CONSENSUS_UNAVAILABLE


def _write_closure_cli_inputs(root):
    configs = root / "configs"
    analysis = root / "reports/analysis_runs"
    configs.mkdir(parents=True)
    analysis.mkdir(parents=True)
    contract = configs / "gbdt_v7_source_quality_contract.json"
    contract_payload = {
        "version": "gbdt_v7_source_quality_contract_v1",
        "external_consensus": {
            "kpx_group_1": {
                "state": INDEPENDENT_CONSENSUS_UNAVAILABLE,
                "independent_family_vote_count": 1,
            }
        },
    }
    expert = configs / "gbdt_v7_expert_catalog.json"
    routing = configs / "gbdt_v7_routing_catalog.json"
    routing.write_text(
        (Path("configs/gbdt_v7_routing_catalog.json")).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    decision = analysis / "gbdt_v7_phase0_decision.json"
    decision.write_text(
        json.dumps(
            {
                "version": "gbdt_v7_phase0_decision_v1",
                "target_route_evidence": [
                    {
                        "target": "kpx_group_1",
                        "route": "ldaps_missing",
                        "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
                        "total_rows": 0,
                        "total_days": 0,
                        "total_actual_mass": 0.0,
                        "F2": {"official_rows": 0, "distinct_days": 0, "actual_mass": 0.0},
                        "F3": {"official_rows": 0, "distinct_days": 0, "actual_mass": 0.0},
                    }
                ],
                "arbitration_readiness": {
                    "kpx_group_1": {
                        "state": INDEPENDENT_CONSENSUS_UNAVAILABLE,
                        "independent_family_vote_count": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    source_selection = analysis / "gbdt_v7_external_source_selection.csv"
    pd.DataFrame(
        [
            {
                "source_id": "ECMWF",
                "eligible_for_fallback": True,
                "eligible_for_consensus": False,
            }
        ]
    ).to_csv(source_selection, index=False)
    availability = analysis / "gbdt_v7_source_availability.csv"
    pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "source": "GFS",
                "source_state": "usable",
                "split": "train",
            }
        ]
    ).to_csv(availability, index=False)
    coverage = analysis / "gbdt_v7_evaluation_coverage.csv"
    pd.DataFrame(
        [
            {
                "target": "kpx_group_1",
                "route": "LDAPS_UNAVAILABLE",
                "fold": "F2",
                "year_month": "2024-01",
                "official_rows": 0,
                "distinct_days": 0,
                "actual_mass": 0.0,
                "target_fold_actual_mass": 0.0,
                "actual_mass_fraction": 0.0,
            }
        ]
    ).to_csv(coverage, index=False)
    decision_payload = json.loads(decision.read_text(encoding="utf-8"))
    decision_payload["coverage_sha256"] = hashlib.sha256(
        coverage.read_bytes()
    ).hexdigest()
    decision.write_text(json.dumps(decision_payload), encoding="utf-8")
    contract_payload["source_selection_sha256"] = hashlib.sha256(
        source_selection.read_bytes()
    ).hexdigest()
    contract_payload["availability_sha256"] = hashlib.sha256(
        availability.read_bytes()
    ).hexdigest()
    contract_payload["config_sha256"] = contract_config_sha256(contract_payload)
    contract.write_text(json.dumps(contract_payload), encoding="utf-8")
    decision_payload = json.loads(decision.read_text(encoding="utf-8"))
    decision_payload["phase0a_config_sha256"] = contract_payload["config_sha256"]
    decision_payload["phase0a_contract_file_sha256"] = hashlib.sha256(
        contract.read_bytes()
    ).hexdigest()
    decision_payload["availability_sha256"] = contract_payload[
        "availability_sha256"
    ]
    decision.write_text(json.dumps(decision_payload), encoding="utf-8")
    lineage = pd.DataFrame(
        [
            {
                "role": "P_gfs_lgb",
                "target": "kpx_group_1",
                "feature": "gfs_u10",
                "source_lineage": "GFS",
                "external_source_id": "",
                "independence_family": "",
                "dtype": "float64",
                "train_missing_rate": 0.0,
                "test_missing_rate": 0.0,
                "schema_hash": "a" * 64,
            }
        ]
    )
    lineage.to_csv(analysis / "gbdt_v7_feature_lineage_manifest.csv", index=False)
    expert_payload = {
        "version": "gbdt_v7_expert_catalog_v1",
        "state": "READY",
        "candidates": [],
        "fit_budget": {
            "new_source_expert_roles": 0,
            "source_expert_outer_fold_fits": 0,
            "source_expert_final_refits": 0,
        },
        "feature_lineage_content_sha256": feature_lineage_content_sha256(lineage),
        "submission_output_allowed": False,
    }
    expert_payload["catalog_sha256"] = canonical_sha256(expert_payload)
    expert.write_text(json.dumps(expert_payload), encoding="utf-8")
    freeze_v7_expert_output_manifest(root)
    replay = root / "reports/artifacts/gbdt_v7_lgb_masked_replay"
    replay.mkdir(parents=True)
    (replay / "closure.json").write_text(
        json.dumps(
            {
                "version": "gbdt_v7_masked_replay_closure_v1",
                "state": "SYNTHETIC_BASELINE_UNAVAILABLE",
                "reason": "NO_TEACHER_BLIND_OUTAGE_PROTOTYPE",
                "eligible_sources": [],
                "fit_count": 0,
                "final_refit_count": 0,
            }
        ),
        encoding="utf-8",
    )
    anchor = root / "anchor.csv"
    _rows("anchor", "F1", [100.0]).to_csv(anchor, index=False)
    anchor_lgb = root / "anchor_lgb.csv"
    _rows("anchor", "F1", [100.0]).to_csv(anchor_lgb, index=False)
    return contract, expert, routing, anchor, anchor_lgb, decision


def test_cli_derives_closure_and_writes_separate_evidence_artifacts(tmp_path):
    contract, expert, routing, anchor, anchor_lgb, _ = _write_closure_cli_inputs(
        tmp_path
    )
    assert (
        main(
            [
                "--contract",
                str(contract),
                "--expert-catalog",
                str(expert),
                "--routing-catalog",
                str(routing),
                "--anchor-ensemble",
                str(anchor),
                "--anchor-lgb",
                str(anchor_lgb),
                "--output-root",
                str(tmp_path),
            ]
        )
        == 0
    )

    analysis = tmp_path / "reports/analysis_runs"
    natural = pd.read_csv(analysis / "gbdt_v7_natural_fallback_evaluation.csv")
    synthetic = pd.read_csv(analysis / "gbdt_v7_synthetic_fallback_evaluation.csv")
    arbitration = pd.read_parquet(analysis / "gbdt_v7_arbitration_row_audit.parquet")
    decision = json.loads(
        (analysis / "gbdt_v7_forward_nested_decisions.json").read_text()
    )
    assert natural.loc[0, "status"].startswith("SAFETY_ONLY")
    assert synthetic.loc[0, "status"] == "SYNTHETIC_BASELINE_UNAVAILABLE"
    assert synthetic.loc[0, "reason"] == "NO_TEACHER_BLIND_OUTAGE_PROTOTYPE"
    assert set(arbitration["status"]) == {INDEPENDENT_CONSENSUS_UNAVAILABLE}
    assert decision["natural"]["status"] == SAFETY_ONLY
    assert decision["arbitration"]["status"] == INDEPENDENT_CONSENSUS_UNAVAILABLE
    assert (tmp_path / "configs/gbdt_v7_artifact_manifest.json").is_file()
    assert (analysis / "gbdt_v7_routing_review.json").is_file()


def test_cli_fails_closed_when_phase0_opens_an_unevaluated_branch(tmp_path):
    contract, expert, routing, anchor, anchor_lgb, decision_path = (
        _write_closure_cli_inputs(tmp_path)
    )
    decision = json.loads(decision_path.read_text())
    decision["target_route_evidence"][0]["status"] = "PROMOTION_EVIDENCE_READY"
    decision_path.write_text(json.dumps(decision), encoding="utf-8")

    with pytest.raises(RuntimeError, match="routed prediction evidence"):
        main(
            [
                "--contract",
                str(contract),
                "--expert-catalog",
                str(expert),
                "--routing-catalog",
                str(routing),
                "--anchor-ensemble",
                str(anchor),
                "--anchor-lgb",
                str(anchor_lgb),
                "--output-root",
                str(tmp_path),
            ]
        )

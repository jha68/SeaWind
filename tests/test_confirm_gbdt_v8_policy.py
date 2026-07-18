from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from confirm_gbdt_v8_policy import (
    BOOTSTRAP_COLUMNS,
    CONFIRMATION_METRIC_COLUMNS,
    CONFIRMATION_MIGRATION_COLUMNS,
    confirmation_decision,
    execute_phase4_confirmation,
    material_opposite,
    paired_day_block_bootstrap,
)
from v8_selective_external_rescue import V8Contract, load_v8_contract


CONTRACT_PATH = Path("configs/gbdt_v8_hard_row_contract.json")


@pytest.fixture(scope="module")
def contract() -> V8Contract:
    return load_v8_contract(CONTRACT_PATH)


def _bootstrap_rows() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day, actual, prediction_b, prediction_d in (
        ("2024-07-01", 8_000.0, 10_300.0, 8_200.0),
        ("2024-07-02", 9_000.0, 11_400.0, 9_200.0),
        ("2024-07-03", 10_000.0, 12_500.0, 10_200.0),
    ):
        for hour in (0, 1):
            rows.append(
                {
                    "target": "kpx_group_3",
                    "forecast_kst_dtm": pd.Timestamp(day) + pd.Timedelta(hours=hour),
                    "actual": actual,
                    "prediction_b": prediction_b,
                    "prediction_d": prediction_d,
                    "stage": "F3",
                    "stage_role": "heldout_confirmation",
                    "policy_id": "frozen-policy",
                    "policy_hash": "frozen-sha",
                }
            )
    return pd.DataFrame(rows)


def _confirmation_metrics(**overrides: object) -> pd.DataFrame:
    base = {
        "policy_id": "frozen-policy",
        "seed": 20260718,
        "stage": "F3",
        "stage_role": "heldout_confirmation",
        "policy_hash": "frozen-sha",
        "frozen_policy_hash": "frozen-sha",
        "duplicate_key_count": 0,
        "mismatched_arm_key_count": 0,
        "official_score_delta": 0.00031,
        "one_minus_nmae_delta": -0.0002,
        "ficr_delta": 0.00001,
        "worst_hard_cohort_delta": -0.0009,
        "actual_weighted_migration_net": 0.00001,
    }
    rows = []
    for contrast, score_delta in (("D-A", 0.00031), ("D-B", 0.00021)):
        row = dict(base)
        row["contrast"] = contrast
        row["official_score_delta"] = score_delta
        row.update(overrides)
        rows.append(row)
    return pd.DataFrame(rows)


def _positive_bootstrap() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "policy_id": ["frozen-policy"] * 1000,
            "seed": [20260718] * 1000,
            "replicate": np.arange(1000),
            "stage": ["F3"] * 1000,
            "stage_role": ["heldout_confirmation"] * 1000,
            "contrast": ["D-B"] * 1000,
            "policy_hash": ["frozen-sha"] * 1000,
            "delta": np.linspace(0.0001, 0.001, 1000),
        }
    )


def test_day_bootstrap_is_exact_reproducible_and_resamples_whole_days() -> None:
    rows = _bootstrap_rows()

    first = paired_day_block_bootstrap(rows, repetitions=1000, seed=20260718)
    second = paired_day_block_bootstrap(rows, repetitions=1000, seed=20260718)

    pd.testing.assert_frame_equal(first, second)
    assert list(first["replicate"]) == list(range(1000))
    assert first["seed"].eq(20260718).all()
    assert first["contrast"].eq("D-B").all()
    assert first["sampled_day_count"].eq(3).all()
    assert first["sampled_row_count"].eq(6).all()
    assert first["delta"].gt(0.0).all()


@pytest.mark.parametrize(("repetitions", "seed"), [(999, 20260718), (1000, 42)])
def test_day_bootstrap_rejects_non_frozen_budget_or_seed(
    repetitions: int, seed: int
) -> None:
    with pytest.raises(ValueError, match="frozen"):
        paired_day_block_bootstrap(_bootstrap_rows(), repetitions=repetitions, seed=seed)


@pytest.mark.parametrize(
    "metrics",
    [
        {"d_b_official_score_delta": -0.0002, "d_b_ficr_delta": 0.0, "worst_hard_cohort_delta": 0.0},
        {"d_b_official_score_delta": 0.0, "d_b_ficr_delta": -0.0004, "worst_hard_cohort_delta": 0.0},
        {"d_b_official_score_delta": 0.0, "d_b_ficr_delta": 0.0, "worst_hard_cohort_delta": -0.0010},
    ],
)
def test_material_opposite_includes_exact_frozen_boundaries(
    metrics: dict[str, float], contract: V8Contract
) -> None:
    assert material_opposite(metrics, contract) is True


def test_material_opposite_is_false_just_inside_all_boundaries(contract: V8Contract) -> None:
    assert material_opposite(
        {
            "d_b_official_score_delta": np.nextafter(-0.0002, np.inf),
            "d_b_ficr_delta": np.nextafter(-0.0004, np.inf),
            "worst_hard_cohort_delta": np.nextafter(-0.0010, np.inf),
        },
        contract,
    ) is False


def test_confirmation_gate_accepts_exact_inclusive_and_strict_thresholds(
    contract: V8Contract,
) -> None:
    metrics = _confirmation_metrics()
    result = confirmation_decision(metrics, _positive_bootstrap(), contract)

    assert result["status"] == "PASS_F3_CONFIRMATION"
    assert result["promotion_gate_evaluated"] is True
    assert result["promotion_eligible"] is True
    assert result["bootstrap_positive_rate"] == 1.0
    assert result["bootstrap_lower_95"] > 0.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("d_a_score", np.nextafter(0.0003, -np.inf)),
        ("d_b_score", np.nextafter(0.0002, -np.inf)),
        ("d_a_ficr", 0.0),
        ("d_b_ficr", 0.0),
        ("d_a_nmae", np.nextafter(-0.0002, -np.inf)),
        ("worst_hard", np.nextafter(-0.002, -np.inf)),
    ],
)
def test_each_frozen_promotion_gate_fails_outside_its_boundary(
    field: str, value: float, contract: V8Contract
) -> None:
    metrics = _confirmation_metrics()
    if field == "d_a_score":
        metrics.loc[metrics["contrast"].eq("D-A"), "official_score_delta"] = value
    elif field == "d_b_score":
        metrics.loc[metrics["contrast"].eq("D-B"), "official_score_delta"] = value
    elif field == "d_a_ficr":
        metrics.loc[metrics["contrast"].eq("D-A"), "ficr_delta"] = value
        metrics.loc[
            metrics["contrast"].eq("D-A"), "actual_weighted_migration_net"
        ] = value
    elif field == "d_b_ficr":
        metrics.loc[metrics["contrast"].eq("D-B"), "ficr_delta"] = value
        metrics.loc[
            metrics["contrast"].eq("D-B"), "actual_weighted_migration_net"
        ] = value
    elif field == "d_a_nmae":
        metrics.loc[metrics["contrast"].eq("D-A"), "one_minus_nmae_delta"] = value
    elif field == "worst_hard":
        metrics.loc[:, "worst_hard_cohort_delta"] = value

    result = confirmation_decision(metrics, _positive_bootstrap(), contract)

    assert result["status"] in {"HOLD_F3_GATE", "HOLD_UNSTABLE_CONFIRMATION"}
    assert result["promotion_eligible"] is False


def test_bootstrap_lower_bound_is_strict_and_positive_rate_is_not_a_gate(
    contract: V8Contract,
) -> None:
    bootstrap = _positive_bootstrap()
    bootstrap.loc[:24, "delta"] = 0.0
    bootstrap.loc[25:, "delta"] = 1.0
    assert float(np.quantile(bootstrap["delta"], 0.025)) > 0.0

    accepted = confirmation_decision(_confirmation_metrics(), bootstrap, contract)
    assert accepted["promotion_eligible"] is True

    bootstrap.loc[:25, "delta"] = 0.0
    assert float(np.quantile(bootstrap["delta"], 0.025)) == 0.0
    rejected = confirmation_decision(_confirmation_metrics(), bootstrap, contract)
    assert rejected["promotion_eligible"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        lambda frame: frame.assign(stage="F2"),
        lambda frame: frame.assign(stage="F2+F3"),
        lambda frame: frame.assign(stage_role="pooled_descriptive"),
        lambda frame: frame.assign(duplicate_key_count=1),
        lambda frame: frame.assign(mismatched_arm_key_count=1),
        lambda frame: frame.assign(policy_hash="changed-sha"),
        lambda frame: frame.assign(seed=42),
    ],
)
def test_confirmation_rejects_non_f3_population_or_hash_mismatch(
    mutation, contract: V8Contract
) -> None:
    with pytest.raises(ValueError):
        confirmation_decision(mutation(_confirmation_metrics()), _positive_bootstrap(), contract)


def test_confirmation_rejects_bootstrap_from_wrong_population_or_policy(
    contract: V8Contract,
) -> None:
    for bootstrap in (
        _positive_bootstrap().assign(stage="F2"),
        _positive_bootstrap().assign(stage_role="pooled_descriptive"),
        _positive_bootstrap().assign(policy_hash="changed-sha"),
    ):
        with pytest.raises(ValueError):
            confirmation_decision(_confirmation_metrics(), bootstrap, contract)


def test_confirmation_rejects_unreconciled_ficr_migration(
    contract: V8Contract,
) -> None:
    metrics = _confirmation_metrics()
    metrics.loc[metrics["contrast"].eq("D-B"), "actual_weighted_migration_net"] = 0.00002

    with pytest.raises(ValueError, match="migration"):
        confirmation_decision(metrics, _positive_bootstrap(), contract)


def test_closed_phase4_writes_header_only_evidence_without_loading_or_training(
    tmp_path: Path, contract: V8Contract
) -> None:
    calls = {"f3": 0, "trainer": 0}

    def forbidden_f3_loader() -> pd.DataFrame:
        calls["f3"] += 1
        raise AssertionError("F3 must not be read")

    def forbidden_trainer() -> object:
        calls["trainer"] += 1
        raise AssertionError("confirmation model must not be fit")

    phase3 = {
        "version": "gbdt_v8_phase3_decision_v1",
        "execution_state": "EXECUTED_NOT_OPENED",
        "status": "NOT_OPENED_NO_SELECTED_DETECTOR",
        "phase3_opened": False,
        "selected_policy_id": None,
        "closeout_status": "CLOSED_INSUFFICIENT_CONFIRMATORY_EVIDENCE",
    }

    result = execute_phase4_confirmation(
        phase3,
        contract,
        output_dir=tmp_path,
        f3_loader=forbidden_f3_loader,
        trainer=forbidden_trainer,
    )

    assert calls == {"f3": 0, "trainer": 0}
    assert result["execution_state"] == "EXECUTED_NOT_OPENED"
    assert result["status"] == "NOT_OPENED_NO_FROZEN_F3_POLICY"
    assert result["confirmation_fit_count"] == 0
    assert result["bootstrap_repetitions_executed"] == 0
    assert result["f3_actual_accessed"] is False
    assert result["promotion_gate_evaluated"] is False
    assert result["promotion_eligible"] is False
    assert result["submission_authorized"] is False

    for filename, columns in (
        ("gbdt_v8_confirmation_metrics.csv", CONFIRMATION_METRIC_COLUMNS),
        ("gbdt_v8_confirmation_bootstrap.csv", BOOTSTRAP_COLUMNS),
        ("gbdt_v8_confirmation_migration.csv", CONFIRMATION_MIGRATION_COLUMNS),
    ):
        frame = pd.read_csv(tmp_path / filename)
        assert frame.empty
        assert tuple(frame.columns) == columns

    decision_path = tmp_path / "gbdt_v8_confirmation_decision.json"
    assert json.loads(decision_path.read_text(encoding="utf-8")) == result


def test_closed_phase4_cannot_be_laundered_by_empty_tables(
    tmp_path: Path, contract: V8Contract
) -> None:
    result = execute_phase4_confirmation(
        {
            "status": "INSUFFICIENT_CONFIRMATORY_EVIDENCE",
            "phase3_opened": False,
            "selected_policy_id": None,
        },
        contract,
        output_dir=tmp_path,
        f3_loader=lambda: (_ for _ in ()).throw(AssertionError("no read")),
        trainer=lambda: (_ for _ in ()).throw(AssertionError("no fit")),
    )

    assert result["promotion_eligible"] is False
    assert result["test_prediction_authorized"] is False
    assert result["submission_authorized"] is False
    assert result["closeout_status"] == "CLOSED_INSUFFICIENT_CONFIRMATORY_EVIDENCE"

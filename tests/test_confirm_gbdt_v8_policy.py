from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from confirm_gbdt_v8_policy import (
    BOOTSTRAP_COLUMNS,
    CONFIRMATION_METRIC_COLUMNS,
    CONFIRMATION_MIGRATION_COLUMNS,
    confirmation_gate_from_recomputed_evidence,
    confirmation_decision,
    recompute_trusted_confirmation_evidence,
    execute_phase4_confirmation,
    material_opposite,
    paired_day_block_bootstrap,
)
from compose_gbdt_v8_policies import (
    PolicySpec,
    compose_policy_arms,
    freeze_stage_catalog,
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


def _trusted_policy(contract: V8Contract) -> PolicySpec:
    return PolicySpec(
        policy_id="frozen-policy",
        weight=0.20,
        cap=0.20,
        coverage=0.20,
        contract_sha256=contract.config_sha256,
        detector_decision_sha256="detector-sha",
        survivor_selection_sha256="survivor-sha",
    )


def _trusted_raw_arm_rows(contract: V8Contract) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day_index in range(5):
        for hour in range(3):
            is_priority = hour == 0 and day_index < 3
            rows.append(
                {
                    "target": "kpx_group_3",
                    "fold_id": "F3",
                    "forecast_kst_dtm": pd.Timestamp("2024-07-01")
                    + pd.Timedelta(days=day_index, hours=hour),
                    "capacity": 21_000.0,
                    "actual": 10_000.0,
                    "anchor_prediction": 11_890.0,
                    "base_only_prediction": 11_800.0,
                    "external_prediction": 10_000.0,
                    "native_gate_score": 1.0 if is_priority else 0.1,
                    "external_gate_score": 1.0 if is_priority else 0.1,
                }
            )
    source = pd.DataFrame(rows)
    composed = compose_policy_arms(source, _trusted_policy(contract))
    long_parts = []
    for arm in "ABCD":
        part = source.copy()
        part["stage"] = "F3"
        part["stage_role"] = "heldout_confirmation"
        part["arm"] = arm
        part["prediction"] = composed[f"prediction_{arm}"].to_numpy()
        long_parts.append(part)
    return pd.concat(long_parts, ignore_index=True)


def _unchanged_portfolio_rows(raw: pd.DataFrame) -> pd.DataFrame:
    timestamps = sorted(
        raw.loc[raw["arm"].eq("A"), "forecast_kst_dtm"].unique()
    )
    rows = []
    for target in ("kpx_group_1", "kpx_group_2"):
        for timestamp in timestamps:
            rows.append(
                {
                    "target": target,
                    "fold_id": "F3",
                    "forecast_kst_dtm": timestamp,
                    "capacity": 21_600.0,
                    "actual": 8_000.0,
                    "anchor_prediction": 8_200.0,
                    "stage": "F3",
                    "stage_role": "heldout_confirmation",
                }
            )
    return pd.DataFrame(rows)


def _f2_hard_cohort_rows() -> pd.DataFrame:
    rows = []
    for index in range(20):
        actual = 5_000.0 + 200.0 * index
        rows.append(
            {
                "target": "kpx_group_3",
                "fold_id": "F2",
                "forecast_kst_dtm": pd.Timestamp("2024-05-01")
                + pd.Timedelta(hours=index),
                "capacity": 21_000.0,
                "actual": actual,
                "anchor_prediction": min(actual + 100.0 * index, 21_000.0),
            }
        )
    return pd.DataFrame(rows)


def _write_trusted_catalog(
    tmp_path: Path,
    raw: pd.DataFrame,
    portfolio: pd.DataFrame,
    contract: V8Contract,
) -> tuple[Path, str]:
    path = tmp_path / "gbdt_v8_f3_policy_catalog.json"
    g3_keys = raw.loc[
        raw["arm"].eq("A"), ["target", "fold_id", "forecast_kst_dtm", "capacity"]
    ]
    context_keys = portfolio[
        ["target", "fold_id", "forecast_kst_dtm", "capacity"]
    ]
    freeze_stage_catalog(
        "F3",
        ("F2",),
        _trusted_policy(contract),
        path,
        contract=contract,
        f3_evaluation_keys=g3_keys,
        portfolio_context_keys=context_keys,
        f2_hard_cohort_rows=_f2_hard_cohort_rows(),
    )
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, file_sha


def _trusted_confirmation_inputs(
    tmp_path: Path, contract: V8Contract
) -> tuple[pd.DataFrame, pd.DataFrame, Path, str, pd.DataFrame, pd.DataFrame]:
    raw = _trusted_raw_arm_rows(contract)
    portfolio = _unchanged_portfolio_rows(raw)
    catalog_path, catalog_file_sha = _write_trusted_catalog(
        tmp_path, raw, portfolio, contract
    )
    metrics, bootstrap = recompute_trusted_confirmation_evidence(
        raw,
        portfolio,
        catalog_path,
        catalog_file_sha,
        contract,
    )
    return raw, portfolio, catalog_path, catalog_file_sha, metrics, bootstrap


def test_public_confirmation_requires_raw_rows_and_trusted_catalog(
    contract: V8Contract,
) -> None:
    with pytest.raises(ValueError, match="trusted raw F3"):
        confirmation_decision(_confirmation_metrics(), _positive_bootstrap(), contract)


def test_public_confirmation_rejects_same_forged_hash_in_all_aggregate_inputs(
    tmp_path: Path, contract: V8Contract
) -> None:
    raw, portfolio, catalog_path, file_sha, metrics, bootstrap = (
        _trusted_confirmation_inputs(tmp_path, contract)
    )
    metrics = metrics.assign(policy_hash="forged", frozen_policy_hash="forged")
    bootstrap = bootstrap.assign(policy_hash="forged")

    with pytest.raises(ValueError, match="catalog"):
        confirmation_decision(
            metrics,
            bootstrap,
            contract,
            raw_f3_arm_rows=raw,
            unchanged_portfolio_rows=portfolio,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
        )


@pytest.mark.parametrize("mutation", ["duplicate", "missing_arm_key"])
def test_public_confirmation_recomputes_duplicate_and_arm_key_alignment(
    mutation: str, tmp_path: Path, contract: V8Contract
) -> None:
    raw, portfolio, catalog_path, file_sha, metrics, bootstrap = (
        _trusted_confirmation_inputs(tmp_path, contract)
    )
    if mutation == "duplicate":
        raw = pd.concat([raw, raw.loc[raw["arm"].eq("A")].iloc[[0]]], ignore_index=True)
    else:
        raw = raw.drop(raw.loc[raw["arm"].eq("D")].index[-1])

    with pytest.raises(ValueError, match="duplicate|aligned"):
        confirmation_decision(
            metrics,
            bootstrap,
            contract,
            raw_f3_arm_rows=raw,
            unchanged_portfolio_rows=portfolio,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
        )


def test_public_confirmation_rejects_raw_prediction_and_metric_mismatch(
    tmp_path: Path, contract: V8Contract
) -> None:
    raw, portfolio, catalog_path, file_sha, metrics, bootstrap = (
        _trusted_confirmation_inputs(tmp_path, contract)
    )
    forged_metrics = metrics.copy()
    forged_metrics.loc[
        forged_metrics["contrast"].eq("D-A"), "official_score_delta"
    ] += 0.01
    with pytest.raises(ValueError, match="recomputed"):
        confirmation_decision(
            forged_metrics,
            bootstrap,
            contract,
            raw_f3_arm_rows=raw,
            unchanged_portfolio_rows=portfolio,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
        )

    forged_migration = metrics.copy()
    forged_migration.loc[
        forged_migration["contrast"].eq("D-B"),
        "actual_weighted_migration_net",
    ] += 0.01
    with pytest.raises(ValueError, match="recomputed"):
        confirmation_decision(
            forged_migration,
            bootstrap,
            contract,
            raw_f3_arm_rows=raw,
            unchanged_portfolio_rows=portfolio,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
        )

    forged_raw = raw.copy()
    forged_raw.loc[forged_raw["arm"].eq("D").idxmax(), "prediction"] += 1.0
    with pytest.raises(ValueError, match="clipped prediction"):
        confirmation_decision(
            metrics,
            bootstrap,
            contract,
            raw_f3_arm_rows=forged_raw,
            unchanged_portfolio_rows=portfolio,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
        )


def test_public_confirmation_rejects_catalog_payload_or_file_tampering(
    tmp_path: Path, contract: V8Contract
) -> None:
    raw, portfolio, catalog_path, file_sha, metrics, bootstrap = (
        _trusted_confirmation_inputs(tmp_path, contract)
    )
    payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    payload["policy"]["weight"] = 0.10
    catalog_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="file SHA"):
        confirmation_decision(
            metrics,
            bootstrap,
            contract,
            raw_f3_arm_rows=raw,
            unchanged_portfolio_rows=portfolio,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
        )


def test_official_task6_catalog_drives_full_portfolio_confirmation(
    tmp_path: Path, contract: V8Contract
) -> None:
    raw, portfolio, catalog_path, file_sha, metrics, bootstrap = (
        _trusted_confirmation_inputs(tmp_path, contract)
    )

    result = confirmation_decision(
        metrics,
        bootstrap,
        contract,
        raw_f3_arm_rows=raw,
        unchanged_portfolio_rows=portfolio,
        frozen_catalog_path=catalog_path,
        trusted_catalog_file_sha256=file_sha,
    )

    assert result["status"] == "PASS_F3_CONFIRMATION"
    assert result["raw_evidence_recomputed"] is True
    assert metrics["g3_official_score_delta"].abs().gt(
        metrics["official_score_delta"].abs()
    ).all()
    assert metrics["hard_cohort_source_stage"].eq("F2").all()


def test_confirmation_rejects_noncanonical_g3_capacity_and_portfolio_context(
    tmp_path: Path, contract: V8Contract
) -> None:
    raw, portfolio, catalog_path, file_sha, metrics, bootstrap = (
        _trusted_confirmation_inputs(tmp_path, contract)
    )
    forged_capacity = raw.copy()
    forged_capacity["capacity"] = 22_000.0
    with pytest.raises(ValueError, match="canonical.*capacity"):
        confirmation_decision(
            metrics,
            bootstrap,
            contract,
            raw_f3_arm_rows=forged_capacity,
            unchanged_portfolio_rows=portfolio,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
        )

    mismatched_context = portfolio.copy()
    mismatched_context.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="portfolio.*key|aligned"):
        confirmation_decision(
            metrics,
            bootstrap,
            contract,
            raw_f3_arm_rows=raw,
            unchanged_portfolio_rows=mismatched_context,
            frozen_catalog_path=catalog_path,
            trusted_catalog_file_sha256=file_sha,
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
    result = confirmation_gate_from_recomputed_evidence(
        metrics, _positive_bootstrap(), contract
    )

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

    result = confirmation_gate_from_recomputed_evidence(
        metrics, _positive_bootstrap(), contract
    )

    assert result["status"] in {"HOLD_F3_GATE", "HOLD_UNSTABLE_CONFIRMATION"}
    assert result["promotion_eligible"] is False


def test_bootstrap_lower_bound_is_strict_and_positive_rate_is_not_a_gate(
    contract: V8Contract,
) -> None:
    bootstrap = _positive_bootstrap()
    bootstrap.loc[:24, "delta"] = 0.0
    bootstrap.loc[25:, "delta"] = 1.0
    assert float(np.quantile(bootstrap["delta"], 0.025)) > 0.0

    accepted = confirmation_gate_from_recomputed_evidence(
        _confirmation_metrics(), bootstrap, contract
    )
    assert accepted["promotion_eligible"] is True

    bootstrap.loc[:25, "delta"] = 0.0
    assert float(np.quantile(bootstrap["delta"], 0.025)) == 0.0
    rejected = confirmation_gate_from_recomputed_evidence(
        _confirmation_metrics(), bootstrap, contract
    )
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
            confirmation_gate_from_recomputed_evidence(
                mutation(_confirmation_metrics()), _positive_bootstrap(), contract
            )


def test_confirmation_rejects_bootstrap_from_wrong_population_or_policy(
    contract: V8Contract,
) -> None:
    for bootstrap in (
        _positive_bootstrap().assign(stage="F2"),
        _positive_bootstrap().assign(stage_role="pooled_descriptive"),
        _positive_bootstrap().assign(policy_hash="changed-sha"),
    ):
        with pytest.raises(ValueError):
            confirmation_gate_from_recomputed_evidence(
                _confirmation_metrics(), bootstrap, contract
            )


def test_confirmation_rejects_unreconciled_ficr_migration(
    contract: V8Contract,
) -> None:
    metrics = _confirmation_metrics()
    metrics.loc[metrics["contrast"].eq("D-B"), "actual_weighted_migration_net"] = 0.00002

    with pytest.raises(ValueError, match="migration"):
        confirmation_gate_from_recomputed_evidence(
            metrics, _positive_bootstrap(), contract
        )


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

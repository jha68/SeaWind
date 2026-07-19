from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from evaluate_gbdt_v9 import (
    evaluate_standalone_gate,
    ficr_migration,
    load_forward_partition,
    pooled_official_delta,
    replay_parity,
    select_f2_candidate,
    select_f3_candidate,
    select_training_surface,
    standalone_diagnostics,
    train_selected_surface_control,
)
from gbdt_v9 import (
    StageAccess,
    canonical_sha256,
    load_v9_catalog,
    load_v9_contract,
)
from metrics_gbdt_v5 import summarize_official_metrics
from validation_gbdt_v3 import fold_schema_fingerprint


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
CATALOG = load_v9_catalog(ROOT / "configs/gbdt_v9_candidate_catalog.json", CONTRACT)
TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")


def _pooled_rows(predictions: tuple[float, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_1"] * len(predictions),
            "fold_id": ["G12-F1"] + ["G12-F2"] * (len(predictions) - 1),
            "forecast_kst_dtm": pd.date_range("2023-01-01", periods=len(predictions), freq="h"),
            "actual": [10_000.0] * len(predictions),
            "prediction": predictions,
            "capacity": [21_600.0] * len(predictions),
        }
    )


def test_pooled_official_delta_recomputes_metrics_from_concatenated_rows() -> None:
    anchor = _pooled_rows((7_000.0, 8_000.0, 8_000.0, 8_000.0))
    candidate = _pooled_rows((10_000.0, 8_500.0, 8_500.0, 8_500.0))

    result = pooled_official_delta(anchor, candidate)
    expected_anchor = summarize_official_metrics(anchor)
    expected_candidate = summarize_official_metrics(candidate)

    assert result["official_score_delta"] == pytest.approx(
        expected_candidate["official_score"] - expected_anchor["official_score"]
    )
    assert result["official_ficr_delta"] == pytest.approx(
        expected_candidate["official_ficr"] - expected_anchor["official_ficr"]
    )
    assert result["official_one_minus_nmae_delta"] == pytest.approx(
        expected_candidate["official_one_minus_nmae"]
        - expected_anchor["official_one_minus_nmae"]
    )


def test_ficr_migration_reconciles_exactly_with_pooled_ficr_delta() -> None:
    anchor = _pooled_rows((7_000.0, 8_500.0, 10_000.0, 12_500.0))
    candidate = _pooled_rows((9_000.0, 9_000.0, 10_000.0, 11_000.0))

    migration = ficr_migration(anchor, candidate)
    delta = pooled_official_delta(anchor, candidate)["official_ficr_delta"]

    assert migration["actual_mass"].sum() == pytest.approx(anchor["actual"].sum())
    assert migration["settlement_delta_numerator"].sum() / (
        4.0 * anchor["actual"].sum()
    ) == pytest.approx(delta, abs=1e-15)


def _selection_rows(
    candidate_id: str,
    stage: str,
    *,
    candidate_prediction: float,
    control_prediction: float = 8_000.0,
    rows_per_target: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_rows: list[dict[str, object]] = []
    control_rows: list[dict[str, object]] = []
    for target_index, target in enumerate(TARGETS):
        capacity = 21_000.0 if target == "kpx_group_3" else 21_600.0
        fold_prefix = "G3" if target == "kpx_group_3" else "G12"
        for offset in range(rows_per_target):
            common = {
                "target": target,
                "fold_id": f"{fold_prefix}-{stage}",
                "forecast_kst_dtm": pd.Timestamp("2024-01-01")
                + pd.Timedelta(days=target_index, hours=offset),
                "actual": 10_000.0,
                "capacity": capacity,
                "candidate_id": candidate_id,
            }
            candidate_rows.append({**common, "prediction": candidate_prediction})
            control_rows.append({**common, "prediction": control_prediction})
    return pd.DataFrame(candidate_rows), pd.DataFrame(control_rows)


def _selection_entry(
    candidate_id: str,
    stages: tuple[str, ...],
    *,
    prediction: float = 9_000.0,
    feature_count: int = 1_400,
) -> dict[str, object]:
    return {
        "candidate_id": candidate_id,
        "run_id": CATALOG.by_id(candidate_id).run_id,
        "feature_count": feature_count,
        "candidate_rows": {
            stage: _selection_rows(
                candidate_id, stage, candidate_prediction=prediction
            )[0]
            for stage in stages
        },
        "control_rows": {
            stage: _selection_rows(
                candidate_id, stage, candidate_prediction=prediction
            )[1]
            for stage in stages
        },
    }


def test_f2_selection_reads_only_f1_and_uses_frozen_tie_break() -> None:
    partitions = {
        "C2": _selection_entry("C2", ("F1",), feature_count=1_390),
        "C3": _selection_entry("C3", ("F1",), feature_count=1_440),
    }
    # Identical pooled score and FiCR: lower feature count must win.
    selection = select_f2_candidate(partitions, CATALOG, CONTRACT)

    assert selection.stage == "F2"
    assert selection.selected_candidate_id == "C2"
    assert selection.selected_run_id == "v9_lgb_kma_compact"
    assert selection.selection_history == ("F1",)


def test_f2_selection_is_invariant_to_unread_f2_and_f3_outcomes() -> None:
    baseline = {
        "C2": _selection_entry("C2", ("F1",), prediction=9_000.0),
        "C3": _selection_entry("C3", ("F1",), prediction=8_800.0),
    }
    mutated = {
        key: {
            **entry,
            "candidate_rows": {
                **entry["candidate_rows"],
                "F2": "must-not-read-F2",
                "F3": "must-not-read-F3",
            },
            "control_rows": {
                **entry["control_rows"],
                "F2": "must-not-read-F2",
                "F3": "must-not-read-F3",
            },
        }
        for key, entry in baseline.items()
    }

    assert select_f2_candidate(baseline, CATALOG, CONTRACT) == select_f2_candidate(
        mutated, CATALOG, CONTRACT
    )


def test_f3_selection_recomputes_pooled_f1_f2_and_never_reads_f3() -> None:
    partitions = {
        "C4": _selection_entry("C4", ("F1", "F2"), prediction=9_000.0),
    }
    mutated = {
        "C4": {
            **partitions["C4"],
            "candidate_rows": {
                **partitions["C4"]["candidate_rows"],
                "F3": "must-not-read-F3",
            },
            "control_rows": {
                **partitions["C4"]["control_rows"],
                "F3": "must-not-read-F3",
            },
        }
    }

    baseline = select_f3_candidate(partitions, CATALOG, CONTRACT)
    changed = select_f3_candidate(mutated, CATALOG, CONTRACT)

    assert baseline == changed
    assert baseline.stage == "F3"
    assert baseline.selection_history == ("F1", "F2")
    assert baseline.selected_candidate_id == "C4"


def test_unselected_f3_partition_is_rejected_before_file_read(tmp_path: Path) -> None:
    access = StageAccess(
        catalog_run_ids=tuple(candidate.run_id for candidate in CATALOG.candidates),
        f1_selected_run_id="v9_lgb_full_source",
        pooled_f1_f2_selected_run_id="v9_lgb_full_source",
    )
    path = tmp_path / "sealed.parquet"

    with patch("evaluate_gbdt_v9.pd.read_parquet") as reader:
        with pytest.raises(PermissionError, match="sealed"):
            load_forward_partition(
                path,
                "v9_lgb_full_interaction",
                "F3",
                access,
            )
        reader.assert_not_called()


def test_standalone_gate_uses_or_materiality_but_keeps_all_guards_mandatory() -> None:
    candidate = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[0]
        for stage in ("F2", "F3")
    }
    control = {
        stage: _selection_rows("C4", stage, candidate_prediction=8_390.0)[1]
        for stage in ("F2", "F3")
    }

    result = evaluate_standalone_gate(candidate, control, CONTRACT)

    assert result["gates"]["pooled_materiality"] is True
    assert result["gates"]["f2_total"] is True
    assert result["gates"]["f3_total"] is True
    assert result["status"] == "PASS"

    harmed = {stage: rows.copy() for stage, rows in candidate.items()}
    harmed["F3"]["prediction"] = 7_000.0
    failed = evaluate_standalone_gate(harmed, control, CONTRACT)
    assert failed["gates"]["f3_total"] is False
    assert failed["status"] == "FAIL"


def test_standalone_diagnostics_cover_migration_cf_tail_and_availability() -> None:
    anchor = _selection_rows("C4", "F2", candidate_prediction=8_390.0)[1]
    candidate = _selection_rows("C4", "F2", candidate_prediction=8_390.0)[0]
    candidate["kma_external_available_flag"] = [1, 0, 1] * 3

    diagnostics = standalone_diagnostics(anchor, candidate)

    assert set(diagnostics) == {
        "summary",
        "ficr_migration",
        "direction_cf",
        "hard_cohorts",
        "source_availability",
    }
    assert diagnostics["summary"]["upper_tail_prediction_frequency"] == 0.0
    assert diagnostics["ficr_migration"]["actual_mass"].sum() == pytest.approx(
        anchor["actual"].sum()
    )
    assert set(diagnostics["direction_cf"]["error_direction"]) == {"under"}
    assert diagnostics["source_availability"]["available_rate"].between(0, 1).all()


def _surface_rows(*, improved: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    anchor_rows: list[dict[str, object]] = []
    control_rows: list[dict[str, object]] = []
    for target in TARGETS:
        fold_id = "G3-F1" if target == "kpx_group_3" else "G12-F1"
        for offset, anchor_prediction in enumerate((9_000.0, 11_000.0)):
            timestamp = pd.Timestamp("2023-07-01") + pd.Timedelta(hours=offset)
            common = {
                "target": target,
                "fold_id": fold_id,
                "forecast_kst_dtm": timestamp,
                "actual": 10_000.0,
                "capacity": 21_000.0 if target == "kpx_group_3" else 21_600.0,
            }
            anchor_rows.append({**common, "prediction": anchor_prediction})
            control_prediction = 10_000.0 if improved else anchor_prediction
            control_rows.append({**common, "prediction": control_prediction})
    return pd.DataFrame(anchor_rows), pd.DataFrame(control_rows)


def _replay_rows() -> pd.DataFrame:
    rows = []
    for offset, prediction in enumerate((4_000.0, 6_000.0, 8_000.0, 10_000.0)):
        rows.append(
            {
                "target": "kpx_group_1",
                "fold_id": "G12-F1",
                "forecast_kst_dtm": pd.Timestamp("2023-01-01")
                + pd.Timedelta(hours=offset),
                "actual": 8_000.0,
                "prediction": prediction,
                "capacity": 21_600.0,
            }
        )
    return pd.DataFrame(rows)


def _frozen_candidate(run_id: str) -> dict[str, object]:
    return {
        "run_id": run_id,
        "family": "lightgbm",
        "objective": "regression_l1",
        "feature_family": "spatial_full_hardened",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
        "reference_run_id": None,
        "regularization_profile": "default",
        "clip_policy": "capacity",
    }


def _replay_config(*, anchor: bool) -> dict[str, object]:
    return {
        "fold_schema_version": "rolling_3fold_v3_frozen",
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hashes": {
            "kpx_group_1": "1" * 64,
            "kpx_group_2": "2" * 64,
            "kpx_group_3": "3" * 64,
        },
        "candidate": _frozen_candidate(
            "lgb_spatial_l1_mixed_a225_b025_v3"
            if anchor
            else "v9_lgb_native_replay"
        ),
        "random_state" if anchor else "seed": 42,
    }


def test_replay_parity_labels_exact_and_compatibility_passes_separately() -> None:
    anchor = _replay_rows()
    replay = anchor.copy()
    replay["prediction"] += np.array([1.0, -1.0, 1.0, -1.0])

    result = replay_parity(
        anchor,
        replay,
        _replay_config(anchor=True),
        _replay_config(anchor=False),
    )

    assert result["status"] == "PASS"
    assert result["compatibility_status"] == "PASS"
    assert result["classification"] == "COMPATIBILITY_REPLAY"
    assert result["exact_deterministic_status"] == "NOT_EXACT"
    assert result["closure_state"] is None
    assert result["metrics"]["correlation"] >= 0.999
    assert result["metrics"]["mean_absolute_delta_capacity"] <= 0.001
    assert all(result["gates"].values())


def test_replay_parity_reports_exact_deterministic_replay() -> None:
    anchor = _replay_rows()
    config = {
        **_replay_config(anchor=True),
        "exact_replay_thresholds": {"prediction_atol_kwh": 1e-9},
    }
    replay_config = {
        **_replay_config(anchor=False),
        "exact_replay_thresholds": {"prediction_atol_kwh": 1e-9},
    }

    result = replay_parity(anchor, anchor.copy(), config, replay_config)

    assert result["status"] == "PASS"
    assert result["classification"] == "EXACT_DETERMINISTIC_REPLAY"
    assert result["exact_deterministic_status"] == "PASS"
    assert result["exact_thresholds"] == {"prediction_atol_kwh": 1e-9}


@pytest.mark.parametrize("failure", ["key", "actual", "feature_hash", "prediction"])
def test_replay_failure_closes_native_replay(failure: str) -> None:
    anchor = _replay_rows()
    replay = anchor.copy()
    anchor_config = _replay_config(anchor=True)
    replay_config = _replay_config(anchor=False)
    if failure == "key":
        replay.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    elif failure == "actual":
        replay.loc[0, "actual"] += 1.0
    elif failure == "feature_hash":
        replay_config["feature_schema_hashes"] = {"kpx_group_1": "changed"}
    else:
        replay.loc[0, "prediction"] += 500.0

    result = replay_parity(
        anchor,
        replay,
        anchor_config,
        replay_config,
    )

    assert result["status"] == "FAIL"
    assert result["compatibility_status"] == "FAIL"
    assert result["closure_state"] == "CLOSED_NATIVE_REPLAY_FAILED"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda anchor, replay: anchor.pop("candidate"),
        lambda anchor, replay: replay.update(fold_schema_fingerprint="wrong"),
        lambda anchor, replay: replay.update(
            feature_schema_hashes={"kpx_group_1": "1" * 64}
        ),
        lambda anchor, replay: replay["candidate"].update(
            run_id="v9_lgb_official_only_control"
        ),
        lambda anchor, replay: replay.update(seed="7"),
    ],
)
def test_replay_parity_rejects_absent_or_malformed_config_evidence(mutator) -> None:
    anchor = _replay_config(anchor=True)
    replay = _replay_config(anchor=False)
    mutator(anchor, replay)

    result = replay_parity(_replay_rows(), _replay_rows(), anchor, replay)

    assert result["status"] == "FAIL"
    assert "config" in result["failure_reason"] or "identity" in result[
        "failure_reason"
    ]


def test_surface_selection_recomputes_pooled_rows_and_selects_c1_only_if_all_gates_pass() -> None:
    c0, c1 = _surface_rows(improved=True)

    decision = select_training_surface(c0, c1, CONTRACT)

    assert decision["status"] == "SELECT_C1_TRAINING_SURFACE"
    assert decision["selected_candidate_id"] == "C1"
    assert decision["selected_run_id"] == "v9_lgb_official_only_control"
    assert decision["metrics"]["C0"] == summarize_official_metrics(c0)
    assert decision["metrics"]["C1"] == summarize_official_metrics(c1)
    assert all(decision["gates"].values())
    assert decision["config_sha256"] == canonical_sha256(decision)


def test_surface_volume_ratio_uses_only_exact_shared_official_rows() -> None:
    c0, c1 = _surface_rows(improved=True)
    nonofficial = c0.iloc[[0]].copy()
    nonofficial["forecast_kst_dtm"] = pd.Timestamp("2023-08-01")
    nonofficial["actual"] = 0.0
    nonofficial["prediction"] = 0.0
    c0 = pd.concat([c0, nonofficial], ignore_index=True)
    c1_nonofficial = nonofficial.copy()
    c1_nonofficial["prediction"] = c1_nonofficial["capacity"]
    c1 = pd.concat([c1, c1_nonofficial], ignore_index=True)

    decision = select_training_surface(c0, c1, CONTRACT)

    assert decision["status"] == "SELECT_C1_TRAINING_SURFACE"
    assert decision["prediction_volume_ratio"] == pytest.approx(1.0)


def test_surface_selection_rejects_empty_official_cohort() -> None:
    c0, c1 = _surface_rows(improved=True)
    c0["actual"] = 0.0
    c1["actual"] = 0.0

    with pytest.raises(ValueError, match="official"):
        select_training_surface(c0, c1, CONTRACT)


def test_surface_selection_retains_c0_when_any_guard_fails() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[c1["target"].eq("kpx_group_3"), "prediction"] = 21_000.0

    decision = select_training_surface(c0, c1, CONTRACT)

    assert decision["status"] == "RETAIN_C0_TRAINING_SURFACE"
    assert decision["selected_candidate_id"] == "C0"
    assert decision["selected_run_id"] == "v9_lgb_native_replay"
    assert decision["gates"]["worst_target"] is False


def test_surface_selection_requires_exact_canonical_key_and_actual_parity() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[0, "actual"] += 1.0

    with pytest.raises(ValueError, match="actual parity"):
        select_training_surface(c0, c1, CONTRACT)


def test_surface_selection_rejects_non_f1_or_duplicate_rows() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[0, "fold_id"] = "G12-F2"
    with pytest.raises(ValueError, match="F1"):
        select_training_surface(c0, c1, CONTRACT)

    duplicate = pd.concat([c0, c0.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        select_training_surface(duplicate, c1, CONTRACT)


def test_surface_selection_rejects_predictions_outside_capacity_clip() -> None:
    c0, c1 = _surface_rows(improved=True)
    c1.loc[0, "prediction"] = 30_000.0

    with pytest.raises(ValueError, match="clip|capacity"):
        select_training_surface(c0, c1, CONTRACT)


def test_selected_surface_control_rejects_unsigned_or_closed_decisions(
    tmp_path: Path,
) -> None:
    c0, c1 = _surface_rows(improved=True)
    decision = select_training_surface(c0, c1, CONTRACT)
    decision["config_sha256"] = "tampered"
    with pytest.raises(ValueError, match="hash"):
        train_selected_surface_control(decision, ["F2"], ROOT, tmp_path)

    closed = {
        "version": "gbdt_v9_surface_decision_v1",
        "status": "CLOSED_NATIVE_REPLAY_FAILED",
        "config_sha256": "",
    }
    closed["config_sha256"] = canonical_sha256(closed)
    with pytest.raises(PermissionError, match="replay"):
        train_selected_surface_control(closed, ["F2"], ROOT, tmp_path)


def _authorized_surface_decision() -> dict[str, object]:
    c0, c1 = _surface_rows(improved=True)
    decision = select_training_surface(c0, c1, CONTRACT)
    decision["replay"] = replay_parity(
        _replay_rows(),
        _replay_rows(),
        _replay_config(anchor=True),
        _replay_config(anchor=False),
    )
    decision["config_sha256"] = canonical_sha256(decision)
    return decision


def test_surface_authorization_rejects_synthetic_decision_without_f1_artifact_refs(
    tmp_path: Path,
) -> None:
    decision = _authorized_surface_decision()

    with patch("evaluate_gbdt_v9.train_v9_candidate") as trainer:
        with pytest.raises((ValueError, PermissionError), match="artifact|evidence"):
            train_selected_surface_control(decision, ["F2"], ROOT, tmp_path)
        trainer.assert_not_called()


@pytest.mark.parametrize(
    "mutator",
    [
        lambda decision: decision.update(
            status="RETAIN_C0_TRAINING_SURFACE",
            selected_candidate_id="C1",
            selected_run_id="v9_lgb_official_only_control",
        ),
        lambda decision: decision.update(contract_sha256="0" * 64),
        lambda decision: decision.update(selection_partition="F2"),
        lambda decision: decision["surface_gate"].update(total_min=999.0),
        lambda decision: decision["deltas"].update(official_total=-1.0),
        lambda decision: decision["replay"].update(status="FAIL"),
    ],
)
def test_surface_authorization_rejects_semantically_conflicting_decisions(
    tmp_path: Path, mutator
) -> None:
    decision = _authorized_surface_decision()
    mutator(decision)
    decision["config_sha256"] = canonical_sha256(decision)

    with patch("evaluate_gbdt_v9.train_v9_candidate") as trainer:
        with pytest.raises((ValueError, PermissionError), match="surface|replay|contract"):
            train_selected_surface_control(decision, ["F2"], ROOT, tmp_path)
        trainer.assert_not_called()


def test_surface_decision_writer_refuses_overwrite(tmp_path: Path) -> None:
    import evaluate_gbdt_v9 as evaluator

    path = tmp_path / "gbdt_v9_surface_decision.json"
    path.write_text("existing\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="exists"):
        evaluator._atomic_json(_authorized_surface_decision(), path)

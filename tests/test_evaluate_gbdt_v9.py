from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from evaluate_gbdt_v9 import (
    replay_parity,
    select_training_surface,
    train_selected_surface_control,
)
from gbdt_v9 import canonical_sha256, load_v9_contract
from metrics_gbdt_v5 import summarize_official_metrics
from validation_gbdt_v3 import fold_schema_fingerprint


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_v9_contract(ROOT / "configs/gbdt_v9_contract.json")
TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")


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

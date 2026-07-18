from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from compose_gbdt_v8_policies import (
    POLICY_METRICS_COLUMNS,
    POLICY_MIGRATION_COLUMNS,
    PolicySpec,
    canonical_evaluation_key_sha256,
    compose_policy_arms,
    derive_phase3_execution,
    freeze_stage_catalog,
    load_frozen_stage_catalog,
    paired_arm_metrics,
    select_single_policy,
)
from v8_selective_external_rescue import load_v8_contract


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs" / "gbdt_v8_hard_row_contract.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_catalog_sha(payload: dict[str, object]) -> str:
    canonical = {key: value for key, value in payload.items() if key != "catalog_sha256"}
    return hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _policy(**overrides: object) -> PolicySpec:
    values: dict[str, object] = {
        "policy_id": "policy_a",
        "weight": 0.10,
        "cap": 0.15,
        "coverage": 0.20,
        "contract_sha256": "1827cd6278b937e24fac6dec6114c2b0fc3051b289eb84f96a612032302096b8",
        "detector_decision_sha256": "detector-sha",
        "survivor_selection_sha256": "survivor-sha",
        "allowed_history_role": "F2_DETECTOR_VALID",
    }
    values.update(overrides)
    return PolicySpec(**values)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_3"] * 5,
            "fold_id": ["F2"] * 5,
            "forecast_kst_dtm": pd.to_datetime(
                [
                    "2024-05-01 03:00",
                    "2024-05-01 01:00",
                    "2024-05-01 02:00",
                    "2024-05-01 04:00",
                    "2024-05-01 05:00",
                ]
            ),
            "capacity": [100.0] * 5,
            "actual": [50.0, 60.0, 30.0, 95.0, 5.0],
            "anchor_prediction": [70.0, 50.0, 45.0, 99.0, 1.0],
            "base_only_prediction": [40.0, 70.0, 25.0, 130.0, -30.0],
            "external_prediction": [55.0, 62.0, 32.0, 130.0, -30.0],
            "native_gate_score": [0.9, 0.9, 0.7, 0.6, 0.5],
            "external_gate_score": [0.8, 0.8, 0.7, 0.6, 0.5],
        }
    )


def _f3_evaluation_keys() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": ["kpx_group_3"] * 3,
            "fold_id": ["F3"] * 3,
            "forecast_kst_dtm": pd.to_datetime(
                ["2024-07-01 00:00", "2024-07-01 01:00", "2024-07-01 02:00"]
            ),
            "capacity": [21_000.0] * 3,
        }
    )


def _portfolio_context_keys() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        ["2024-07-01 00:00", "2024-07-01 01:00", "2024-07-01 02:00"]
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
                }
            )
    return pd.DataFrame(rows)


def _f2_hard_cohort_rows() -> pd.DataFrame:
    rows = []
    for index in range(10):
        actual = 6_000.0 + 100.0 * index
        rows.append(
            {
                "target": "kpx_group_3",
                "fold_id": "F2",
                "forecast_kst_dtm": pd.Timestamp("2024-05-01")
                + pd.Timedelta(hours=index),
                "capacity": 21_000.0,
                "actual": actual,
                "anchor_prediction": actual + 210.0 * index,
            }
        )
    return pd.DataFrame(rows)


def _freeze_catalog(path: Path, policy: PolicySpec | None = None) -> Path:
    return freeze_stage_catalog(
        "F3",
        ("F2",),
        policy or _policy(),
        path,
        contract=load_v8_contract(CONTRACT_PATH),
        f3_evaluation_keys=_f3_evaluation_keys(),
        portfolio_context_keys=_portfolio_context_keys(),
        f2_hard_cohort_rows=_f2_hard_cohort_rows(),
    )


def test_arm_attribution_and_external_free_b_lineage() -> None:
    result = compose_policy_arms(_frame(), _policy(coverage=0.20, weight=0.20))

    assert result["prediction_A"].equals(result["anchor_prediction"])
    assert result["arm_B_lineage"].eq("NATIVE_GATE+BASE_ONLY_RESIDUAL").all()
    assert not result["arm_B_lineage"].str.contains("EXTERNAL").any()
    assert result["arm_C_lineage"].eq("EXTERNAL_GATE+BASE_ONLY_RESIDUAL").all()
    assert result["arm_D_lineage"].eq("EXTERNAL_GATE+EXTERNAL_RESIDUAL").all()

    # Gate-score ties are broken by ascending timestamp: 01:00 is selected.
    assert result.loc[result["active_B"], "forecast_kst_dtm"].tolist() == [
        pd.Timestamp("2024-05-01 01:00"),
    ]
    assert result.loc[result["active_D"], "forecast_kst_dtm"].tolist() == [
        pd.Timestamp("2024-05-01 01:00"),
    ]


def test_shift_cap_precedes_gate_weight_and_capacity_clipping() -> None:
    frame = _frame().iloc[[0, 3, 4]].copy()
    frame["native_gate_score"] = [1.0, 0.9, 0.8]
    frame["external_gate_score"] = [1.0, 0.9, 0.8]
    result = compose_policy_arms(
        frame,
        _policy(coverage=0.20, weight=0.20, cap=0.10),
    )

    # Only the top row is active; raw base shift -30 is first capped to -10,
    # then multiplied by 0.20, producing 68 rather than 64.
    assert result.iloc[0]["bounded_shift_B"] == pytest.approx(-10.0)
    assert result.iloc[0]["prediction_B"] == pytest.approx(68.0)

    # The primitive also handles upper/lower clipping when all rows are active.
    all_active = compose_policy_arms(
        frame,
        _policy(coverage=0.20, weight=0.20, cap=0.10),
        application_masks={
            "native": np.array([False, True, True]),
            "external": np.array([False, True, True]),
        },
    )
    assert all_active.iloc[1]["bounded_shift_D"] == pytest.approx(10.0)
    assert all_active.iloc[1]["prediction_D"] == pytest.approx(100.0)
    assert all_active.iloc[2]["bounded_shift_D"] == pytest.approx(-10.0)
    assert all_active.iloc[2]["prediction_D"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("weight", 0.30),
        ("cap", 0.25),
        ("coverage", 0.15),
    ],
)
def test_frozen_policy_domains_are_exact(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        compose_policy_arms(_frame(), replace(_policy(), **{field: value}))


def test_paired_metrics_reconcile_all_causal_contrasts_and_migration() -> None:
    rows = compose_policy_arms(
        _frame(),
        _policy(coverage=0.20, weight=0.20, cap=0.20),
        application_masks={
            "native": np.array([True] * 5),
            "external": np.array([True] * 5),
        },
    )
    metrics = paired_arm_metrics(rows)
    arms = metrics.loc[metrics["record_type"].eq("ARM")].set_index("arm")
    contrasts = metrics.loc[metrics["record_type"].eq("CONTRAST")].set_index(
        "contrast"
    )

    for contrast, after, before in (
        ("C-B", "C", "B"),
        ("D-C", "D", "C"),
        ("D-B", "D", "B"),
        ("D-A", "D", "A"),
    ):
        row = contrasts.loc[contrast]
        assert row["official_score_delta"] == pytest.approx(
            arms.loc[after, "official_score"] - arms.loc[before, "official_score"]
        )
        assert row["ficr_delta"] == pytest.approx(
            arms.loc[after, "ficr"] - arms.loc[before, "ficr"]
        )
        assert row["ficr_migration_delta"] == pytest.approx(row["ficr_delta"])


def test_single_policy_selection_uses_only_f2_detector_valid_and_frozen_tie_break() -> None:
    catalog = [_policy(policy_id="zeta"), _policy(policy_id="alpha")]
    history = pd.DataFrame(
        {
            "policy_id": ["zeta", "alpha"],
            "stage": ["F2", "F2"],
            "stage_role": ["F2_DETECTOR_VALID", "F2_DETECTOR_VALID"],
            "d_minus_b_total": [0.002, 0.002],
            "d_minus_a_total": [0.001, 0.001],
            "ficr_migration_value": [0.003, 0.003],
            "correction_magnitude": [0.01, 0.01],
            "external_coverage": [0.10, 0.10],
        }
    )
    selected = select_single_policy(history, catalog, load_v8_contract(CONTRACT_PATH))
    assert selected.policy_id == "alpha"

    invalid = history.copy()
    invalid.loc[0, "stage"] = "F3"
    with pytest.raises(ValueError, match="F2"):
        select_single_policy(invalid, catalog, load_v8_contract(CONTRACT_PATH))


def test_f3_catalog_is_one_policy_and_hash_is_independent_of_f3_outcomes(
    tmp_path: Path,
) -> None:
    policy = _policy()
    path = tmp_path / "catalog.json"
    _freeze_catalog(path, policy)
    first = json.loads(path.read_text())

    # No F3 actual/metric object is an input to catalog freezing.
    synthetic_f3 = pd.DataFrame({"actual": [1.0], "score": [0.1]})
    synthetic_f3.loc[0, ["actual", "score"]] = [999.0, -999.0]
    _freeze_catalog(path, policy)
    second = json.loads(path.read_text())

    assert first == second
    assert first["policy_count"] == 1
    assert first["history_folds"] == ["F2"]
    assert first["allowed_history_role"] == "F2_DETECTOR_VALID"


def test_freeze_rejects_missing_upstream_hash_or_non_f2_history(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hash"):
        _freeze_catalog(
            tmp_path / "bad.json", replace(_policy(), detector_decision_sha256="")
        )
    with pytest.raises(ValueError, match="F2"):
        freeze_stage_catalog(
            "F3",
            ("F2", "F3"),
            _policy(),
            tmp_path / "bad2.json",
            contract=load_v8_contract(CONTRACT_PATH),
            f3_evaluation_keys=_f3_evaluation_keys(),
            portfolio_context_keys=_portfolio_context_keys(),
            f2_hard_cohort_rows=_f2_hard_cohort_rows(),
        )


def test_official_catalog_freezes_population_and_hard_cohort_evidence(
    tmp_path: Path,
) -> None:
    path = _freeze_catalog(tmp_path / "catalog.json")
    payload = load_frozen_stage_catalog(path, load_v8_contract(CONTRACT_PATH))

    assert payload["f3_evaluation_key_sha256"] == canonical_evaluation_key_sha256(
        _f3_evaluation_keys()
    )
    assert payload["portfolio_context_key_sha256"] == canonical_evaluation_key_sha256(
        _portfolio_context_keys()
    )
    hard = payload["hard_cohort_contract"]
    assert hard["source_stage"] == "F2"
    assert hard["quantile"] == 0.8
    assert hard["source_key_sha256"] == canonical_evaluation_key_sha256(
        _f2_hard_cohort_rows()
    )
    assert hard["source_row_count"] == 10
    assert hard["nmae_loss"]["selected_row_count"] == 2
    assert hard["ficr_loss"]["selected_row_count"] == 2
    assert hard["tie_break"] == ["loss_desc", "forecast_kst_dtm_asc"]
    assert payload["catalog_sha256"] == _canonical_catalog_sha(payload)


def test_shared_key_hash_is_order_invariant_and_detects_key_tampering() -> None:
    keys = _f3_evaluation_keys()
    assert canonical_evaluation_key_sha256(keys) == canonical_evaluation_key_sha256(
        keys.iloc[::-1]
    )
    tampered = keys.copy()
    tampered.loc[0, "forecast_kst_dtm"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="duplicate"):
        canonical_evaluation_key_sha256(tampered)


def test_catalog_loader_rejects_payload_tampering(tmp_path: Path) -> None:
    path = _freeze_catalog(tmp_path / "catalog.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["hard_cohort_contract"]["quantile"] = 0.9
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical SHA"):
        load_frozen_stage_catalog(path, load_v8_contract(CONTRACT_PATH))


@pytest.mark.parametrize(
    ("input_name", "mutation", "error"),
    [
        ("f3", "duplicate", "duplicate"),
        ("f3", "capacity", "capacity"),
        ("f3", "actual", "inference-safe"),
        ("portfolio", "target", "G1/G2"),
        ("portfolio", "capacity", "capacity"),
        ("f2", "stage", "F2"),
        ("f2", "nonofficial", "official"),
        ("f2", "nonfinite", "finite"),
    ],
)
def test_catalog_freeze_rejects_invalid_population_evidence(
    input_name: str, mutation: str, error: str, tmp_path: Path
) -> None:
    f3 = _f3_evaluation_keys()
    portfolio = _portfolio_context_keys()
    f2 = _f2_hard_cohort_rows()
    if input_name == "f3" and mutation == "duplicate":
        f3 = pd.concat([f3, f3.iloc[[0]]], ignore_index=True)
    elif input_name == "f3" and mutation == "capacity":
        f3.loc[0, "capacity"] = 22_000.0
    elif input_name == "f3" and mutation == "actual":
        f3["actual"] = 1.0
    elif input_name == "portfolio" and mutation == "target":
        portfolio.loc[0, "target"] = "kpx_group_3"
    elif input_name == "portfolio" and mutation == "capacity":
        portfolio.loc[0, "capacity"] = 21_000.0
    elif input_name == "f2" and mutation == "stage":
        f2.loc[0, "fold_id"] = "F3"
    elif input_name == "f2" and mutation == "nonofficial":
        f2.loc[0, "actual"] = 1.0
    elif input_name == "f2" and mutation == "nonfinite":
        f2.loc[0, "anchor_prediction"] = np.inf
    with pytest.raises(ValueError, match=error):
        freeze_stage_catalog(
            "F3",
            ("F2",),
            _policy(),
            tmp_path / "bad.json",
            contract=load_v8_contract(CONTRACT_PATH),
            f3_evaluation_keys=f3,
            portfolio_context_keys=portfolio,
            f2_hard_cohort_rows=f2,
        )


@pytest.mark.parametrize(
    ("population", "timestamp", "error"),
    [
        ("f3", "2024-06-30 23:00", "frozen F3 calendar"),
        ("f3", "2025-01-01 00:00", "frozen F3 calendar"),
        ("portfolio", "2024-05-01 00:00", "frozen F3 calendar"),
        ("portfolio", "2025-01-01 00:00", "frozen F3 calendar"),
        ("f2", "2023-12-31 23:00", "frozen F2 calendar"),
        ("f2", "2024-07-01 00:00", "frozen F2 calendar"),
    ],
)
def test_catalog_freeze_rejects_relabelled_or_boundary_timestamp_rows(
    population: str,
    timestamp: str,
    error: str,
    tmp_path: Path,
) -> None:
    f3 = _f3_evaluation_keys()
    portfolio = _portfolio_context_keys()
    f2 = _f2_hard_cohort_rows()
    if population == "f3":
        f3.loc[0, "forecast_kst_dtm"] = pd.Timestamp(timestamp)
    elif population == "portfolio":
        portfolio.loc[0, "forecast_kst_dtm"] = pd.Timestamp(timestamp)
    else:
        f2.loc[0, "forecast_kst_dtm"] = pd.Timestamp(timestamp)
    with pytest.raises(ValueError, match=error):
        freeze_stage_catalog(
            "F3",
            ("F2",),
            _policy(),
            tmp_path / "bad-chronology.json",
            contract=load_v8_contract(CONTRACT_PATH),
            f3_evaluation_keys=f3,
            portfolio_context_keys=portfolio,
            f2_hard_cohort_rows=f2,
        )


@pytest.mark.parametrize("population", ["f3", "portfolio", "f2"])
def test_catalog_freeze_rejects_nat_timestamps(
    population: str, tmp_path: Path
) -> None:
    f3 = _f3_evaluation_keys()
    portfolio = _portfolio_context_keys()
    f2 = _f2_hard_cohort_rows()
    target = {"f3": f3, "portfolio": portfolio, "f2": f2}[population]
    target.loc[0, "forecast_kst_dtm"] = pd.NaT
    with pytest.raises(ValueError, match="timestamp"):
        freeze_stage_catalog(
            "F3",
            ("F2",),
            _policy(),
            tmp_path / "bad-nat.json",
            contract=load_v8_contract(CONTRACT_PATH),
            f3_evaluation_keys=f3,
            portfolio_context_keys=portfolio,
            f2_hard_cohort_rows=f2,
        )


@pytest.mark.parametrize("population", ["f3", "portfolio", "f2"])
def test_catalog_freeze_rejects_timezone_aware_or_mismatched_timestamps(
    population: str, tmp_path: Path
) -> None:
    f3 = _f3_evaluation_keys()
    portfolio = _portfolio_context_keys()
    f2 = _f2_hard_cohort_rows()
    target = {"f3": f3, "portfolio": portfolio, "f2": f2}[population]
    target["forecast_kst_dtm"] = pd.to_datetime(
        target["forecast_kst_dtm"], utc=True
    )
    with pytest.raises(ValueError, match="timezone"):
        freeze_stage_catalog(
            "F3",
            ("F2",),
            _policy(),
            tmp_path / "bad-timezone.json",
            contract=load_v8_contract(CONTRACT_PATH),
            f3_evaluation_keys=f3,
            portfolio_context_keys=portfolio,
            f2_hard_cohort_rows=f2,
        )


def test_catalog_freeze_accepts_exact_half_open_calendar_interior_boundaries(
    tmp_path: Path,
) -> None:
    f3 = _f3_evaluation_keys().iloc[:2].copy()
    f3["forecast_kst_dtm"] = pd.to_datetime(
        ["2024-07-01 00:00", "2024-12-31 23:00"]
    )
    portfolio_rows = []
    for target in ("kpx_group_1", "kpx_group_2"):
        for timestamp in f3["forecast_kst_dtm"]:
            portfolio_rows.append(
                {
                    "target": target,
                    "fold_id": "F3",
                    "forecast_kst_dtm": timestamp,
                    "capacity": 21_600.0,
                }
            )
    f2 = _f2_hard_cohort_rows().copy()
    f2.loc[0, "forecast_kst_dtm"] = pd.Timestamp("2024-01-01 00:00")
    f2.loc[1, "forecast_kst_dtm"] = pd.Timestamp("2024-06-30 23:00")

    path = freeze_stage_catalog(
        "F3",
        ("F2",),
        _policy(),
        tmp_path / "valid-boundaries.json",
        contract=load_v8_contract(CONTRACT_PATH),
        f3_evaluation_keys=f3,
        portfolio_context_keys=pd.DataFrame(portfolio_rows),
        f2_hard_cohort_rows=f2,
    )
    assert path.exists()


def test_closed_lifecycle_never_loads_f3_and_writes_canonical_empty_artifacts(
    tmp_path: Path,
) -> None:
    detector_path = tmp_path / "detector.json"
    survivor_path = tmp_path / "survivor.json"
    detector_path.write_text(
        json.dumps(
            {
                "status": "INSUFFICIENT_CONFIRMATORY_EVIDENCE",
                "selected_detector": None,
                "phase3_opened": False,
                "catalog_sha256": "catalog-sha",
                "phase2_selection_sha256": "selection-sha",
                "evidence_floor": {
                    "selection_valid": {
                        "passed": False,
                        "positive_rows": 26,
                        "positive_days": 13,
                        "population_rows": 1464,
                    }
                },
                "source_artifact_hashes": {"labels": "labels-sha"},
                "output_artifact_hashes": {"scores": "scores-sha"},
            }
        )
    )
    survivor_path.write_text(
        json.dumps({"selection_sha256": "selection-sha", "selected_for_f3": "ecmwf_det"})
    )
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for name in ("gbdt_v8_f2_policy_catalog.json", "gbdt_v8_f3_policy_catalog.json"):
        (config_dir / name).write_text("stale")

    def forbidden_loader() -> pd.DataFrame:
        raise AssertionError("F3 loader must not be called")

    output_dir = tmp_path / "reports"
    decision = derive_phase3_execution(
        detector_path,
        survivor_path,
        load_v8_contract(CONTRACT_PATH),
        output_dir=output_dir,
        config_dir=config_dir,
        f3_loader=forbidden_loader,
    )

    assert decision["execution_state"] == "EXECUTED_NOT_OPENED"
    assert decision["status"] == "NOT_OPENED_NO_SELECTED_DETECTOR"
    assert decision["closeout_status"] == "CLOSED_INSUFFICIENT_CONFIRMATORY_EVIDENCE"
    assert decision["closeout_reason"] == "UPSTREAM_F2_POSITIVE_ROW_FLOOR_FAILED"
    assert decision["upstream_evidence_floor"]["selection_valid"]["positive_rows"] == 26
    assert decision["upstream_evidence_floor"]["selection_valid"]["passed"] is False
    assert decision["f3_actual_accessed"] is False
    assert decision["evaluated_policy_count"] == 0
    assert decision["policy_catalog_created"] is False
    assert decision["submission_authorized"] is False
    assert not list(config_dir.glob("gbdt_v8_f*_policy_catalog.json"))

    metrics_path = output_dir / "gbdt_v8_policy_metrics.csv"
    migration_path = output_dir / "gbdt_v8_policy_migration.csv"
    assert pd.read_csv(metrics_path).empty
    assert pd.read_csv(metrics_path).columns.tolist() == POLICY_METRICS_COLUMNS
    assert pd.read_csv(migration_path).empty
    assert pd.read_csv(migration_path).columns.tolist() == POLICY_MIGRATION_COLUMNS
    assert decision["output_artifact_hashes"] == {
        "policy_metrics": _sha(metrics_path),
        "policy_migration": _sha(migration_path),
    }
    assert decision["upstream_hashes"]["detector_decision_file_sha256"] == _sha(
        detector_path
    )
    assert decision["upstream_hashes"]["phase2_survivor_file_sha256"] == _sha(
        survivor_path
    )


def test_closed_lifecycle_outputs_are_byte_stable(tmp_path: Path) -> None:
    detector = tmp_path / "detector.json"
    survivor = tmp_path / "survivor.json"
    detector.write_text(
        json.dumps(
            {
                "status": "INSUFFICIENT_CONFIRMATORY_EVIDENCE",
                "selected_detector": None,
                "phase3_opened": False,
                "source_artifact_hashes": {},
                "output_artifact_hashes": {},
                "catalog_sha256": "catalog",
                "phase2_selection_sha256": "selection",
            }
        )
    )
    survivor.write_text(json.dumps({"selection_sha256": "selection"}))
    output = tmp_path / "reports"
    config = tmp_path / "configs"
    config.mkdir()

    kwargs = dict(
        detector_decision_path=detector,
        survivor_manifest_path=survivor,
        contract=load_v8_contract(CONTRACT_PATH),
        output_dir=output,
        config_dir=config,
    )
    derive_phase3_execution(**kwargs)
    hashes_first = {path.name: _sha(path) for path in output.iterdir()}
    derive_phase3_execution(**kwargs)
    hashes_second = {path.name: _sha(path) for path in output.iterdir()}
    assert hashes_first == hashes_second


def test_closed_lifecycle_rejects_upstream_selection_hash_mismatch(tmp_path: Path) -> None:
    detector = tmp_path / "detector.json"
    survivor = tmp_path / "survivor.json"
    detector.write_text(
        json.dumps(
            {
                "status": "INSUFFICIENT_CONFIRMATORY_EVIDENCE",
                "selected_detector": None,
                "phase3_opened": False,
                "source_artifact_hashes": {},
                "output_artifact_hashes": {},
                "catalog_sha256": "catalog",
                "phase2_selection_sha256": "detector-selection",
            }
        )
    )
    survivor.write_text(json.dumps({"selection_sha256": "other-selection"}))
    config = tmp_path / "configs"
    config.mkdir()

    with pytest.raises(ValueError, match="selection SHA"):
        derive_phase3_execution(
            detector,
            survivor,
            load_v8_contract(CONTRACT_PATH),
            output_dir=tmp_path / "reports",
            config_dir=config,
        )

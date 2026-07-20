from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluate_source_quality_gbdt_v7 as evaluator
from source_quality_gbdt_v7 import contract_config_sha256
from validation_gbdt_v2 import CAPACITY_KWH
from validation_gbdt_v3 import rolling_fold_definitions


def _availability_rows(times: list[str] | None = None) -> pd.DataFrame:
    times = times or ["2024-01-01 01:00:00"]
    records: list[dict[str, object]] = []
    for timestamp in times:
        for target in CAPACITY_KWH:
            for source in ("GFS", "LDAPS"):
                records.append(
                    {
                        "split": "train",
                        "target": target,
                        "source": source,
                        "forecast_kst_dtm": timestamp,
                        "cutoff_ok": True,
                        "source_state": "usable",
                    }
                )
    return pd.DataFrame(records)


def _write_phase0a_fixture(
    root: Path,
    availability: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    availability = _availability_rows() if availability is None else availability
    availability_path = root / "reports/analysis_runs/gbdt_v7_source_availability.csv"
    availability_path.parent.mkdir(parents=True, exist_ok=True)
    availability_bytes = availability.to_csv(index=False, lineterminator="\n").encode()
    availability_path.write_bytes(availability_bytes)
    contract: dict[str, object] = {
        "version": "gbdt_v7_source_quality_contract_v1",
        "availability_sha256": hashlib.sha256(availability_bytes).hexdigest(),
        "external_consensus": {
            target: {
                "independent_family_vote_count": 1,
                "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE",
            }
            for target in CAPACITY_KWH
        },
    }
    contract["config_sha256"] = contract_config_sha256(contract)
    contract_path = root / "configs/gbdt_v7_source_quality_contract.json"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(
        json.dumps(contract, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return contract_path, availability_path


def _write_labels(root: Path, times: list[str] | None = None) -> Path:
    times = times or ["2024-01-01 01:00:00"]
    rows = {"kst_dtm": times}
    for target, capacity in CAPACITY_KWH.items():
        rows[target] = [0.5 * capacity] * len(times)
    path = root / "open/train/train_labels.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_attach_oof_fold_roles_uses_target_specific_boundaries():
    rows = pd.DataFrame(
        {
            "target": [
                "kpx_group_1",
                "kpx_group_1",
                "kpx_group_3",
                "kpx_group_3",
            ],
            "forecast_kst_dtm": [
                "2023-07-01 00:00:00",
                "2024-01-01 00:00:00",
                "2024-01-01 00:00:00",
                "2024-07-01 00:00:00",
            ],
        }
    )

    attached = evaluator.attach_oof_fold_roles(rows, rolling_fold_definitions())

    assert attached["fold_id"].tolist() == [
        "G12-F2",
        "G12-F3",
        "G3-F2",
        "G3-F3",
    ]
    assert attached["fold"].tolist() == ["F2", "F3", "F2", "F3"]


def test_official_coverage_includes_exact_ten_percent_and_excludes_below():
    route_rows = pd.DataFrame(
        {
            "target": ["kpx_group_1", "kpx_group_1"],
            "forecast_kst_dtm": ["2024-01-01 01:00:00", "2024-01-01 02:00:00"],
            "route": ["BOTH_USABLE", "BOTH_USABLE"],
        }
    )
    labels = pd.DataFrame(
        {
            "kst_dtm": ["2024-01-01 01:00:00", "2024-01-01 02:00:00"],
            "kpx_group_1": [0.10 * CAPACITY_KWH["kpx_group_1"], 2159.999],
        }
    )

    official = evaluator.official_coverage(route_rows, labels, CAPACITY_KWH)

    assert len(official) == 1
    assert official.iloc[0]["actual"] == pytest.approx(2160.0)


def test_official_coverage_keeps_missing_raw_availability_as_non_evidence():
    route_rows = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "forecast_kst_dtm": ["2024-01-01 01:00:00"],
            "route": ["BOTH_USABLE"],
        }
    )
    labels = pd.DataFrame(
        {
            "kst_dtm": ["2024-01-01 01:00:00", "2024-01-01 02:00:00"],
            "kpx_group_1": [5000.0, 6000.0],
        }
    )

    official = evaluator.official_coverage(route_rows, labels, CAPACITY_KWH)

    assert official["route"].tolist() == [
        "BOTH_USABLE",
        "MISSING_AVAILABILITY_EVIDENCE",
    ]


def test_official_coverage_keeps_entire_missing_target_as_non_evidence():
    route_rows = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "forecast_kst_dtm": ["2024-01-01 01:00:00"],
            "route": ["BOTH_USABLE"],
        }
    )
    labels = pd.DataFrame(
        {
            "kst_dtm": ["2024-01-01 01:00:00"],
            "kpx_group_1": [5000.0],
            "kpx_group_2": [6000.0],
        }
    )

    official = evaluator.official_coverage(route_rows, labels, CAPACITY_KWH)

    g2 = official.loc[official["target"].eq("kpx_group_2")]
    assert len(g2) == 1
    assert g2.iloc[0]["route"] == "MISSING_AVAILABILITY_EVIDENCE"


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        (
            {
                "total_days": 29,
                "total_rows": 200,
                "F2": {"days": 10, "rows": 60, "actual_mass_fraction": 0.005},
                "F3": {"days": 10, "rows": 60, "actual_mass_fraction": 0.005},
            },
            "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
        ),
        (
            {
                "total_days": 30,
                "total_rows": 200,
                "F2": {"days": 9, "rows": 60, "actual_mass_fraction": 0.005},
                "F3": {"days": 10, "rows": 60, "actual_mass_fraction": 0.005},
            },
            "SAFETY_ONLY_INSUFFICIENT_CONFIRMATORY_EVIDENCE",
        ),
        (
            {
                "total_days": 30,
                "total_rows": 200,
                "F2": {"days": 10, "rows": 60, "actual_mass_fraction": 0.005},
                "F3": {"days": 10, "rows": 60, "actual_mass_fraction": 0.005},
            },
            "PROMOTION_EVIDENCE_READY",
        ),
        ({}, "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE"),
    ],
)
def test_classify_missingness_evidence_freezes_all_minima(summary, expected):
    assert evaluator.classify_missingness_evidence(summary) == expected


@pytest.mark.parametrize(
    ("gfs_state", "gfs_cutoff", "ldaps_state", "ldaps_cutoff", "expected"),
    [
        ("usable", True, "usable", True, "BOTH_USABLE"),
        ("usable", True, "degraded", True, "BOTH_USABLE"),
        ("unusable", True, "usable", True, "GFS_UNAVAILABLE"),
        ("usable", False, "usable", True, "GFS_UNAVAILABLE"),
        ("unusable", True, "degraded", True, "GFS_UNAVAILABLE"),
        ("BLOCKED_RAW_MASK_UNAVAILABLE", False, "usable", True, "MISSING_AVAILABILITY_EVIDENCE"),
    ],
)
def test_raw_route_classification_is_exhaustive_and_cutoff_safe(
    gfs_state, gfs_cutoff, ldaps_state, ldaps_cutoff, expected
):
    assert (
        evaluator.classify_raw_route(
            gfs_state=gfs_state,
            gfs_cutoff_ok=gfs_cutoff,
            ldaps_state=ldaps_state,
            ldaps_cutoff_ok=ldaps_cutoff,
        )
        == expected
    )


def test_raw_route_accepts_numpy_boolean_cutoff_without_truthy_coercion():
    assert (
        evaluator.classify_raw_route(
            gfs_state="usable",
            gfs_cutoff_ok=np.bool_(True),
            ldaps_state="usable",
            ldaps_cutoff_ok=np.bool_(False),
        )
        == "LDAPS_UNAVAILABLE"
    )


def test_phase0b_contract_and_availability_hash_fail_before_labels_are_read(
    monkeypatch, tmp_path
):
    contract_path, availability_path = _write_phase0a_fixture(tmp_path)
    labels_path = _write_labels(tmp_path)
    availability_path.write_text("corrupted\n", encoding="utf-8")
    before_contract = contract_path.read_bytes()
    original_read_csv = evaluator.pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        assert Path(path) != labels_path
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(evaluator.pd, "read_csv", guarded_read_csv)

    with pytest.raises(ValueError, match="availability_sha256"):
        evaluator.build_phase0b_coverage(contract_path, labels_path)
    assert contract_path.read_bytes() == before_contract


def test_phase0b_config_hash_and_nonfinite_contract_fail_before_label_read(
    monkeypatch, tmp_path
):
    contract_path, _ = _write_phase0a_fixture(tmp_path)
    labels_path = _write_labels(tmp_path)
    original = json.loads(contract_path.read_text(encoding="utf-8"))
    original["config_sha256"] = "0" * 64
    contract_path.write_text(json.dumps(original) + "\n", encoding="utf-8")

    original_read_csv = evaluator.pd.read_csv

    def forbidden_label_read(path, *args, **kwargs):
        assert Path(path) != labels_path
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(evaluator.pd, "read_csv", forbidden_label_read)
    before = contract_path.read_bytes()
    with pytest.raises(ValueError, match="config_sha256"):
        evaluator.build_phase0b_coverage(contract_path, labels_path)
    assert contract_path.read_bytes() == before

    contract_path.write_text('{"config_sha256": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        evaluator.load_frozen_phase0a_contract(contract_path)


def test_phase0b_rejects_teacher_columns_in_verified_availability(tmp_path):
    availability = _availability_rows().assign(actual=123.0)
    contract_path, _ = _write_phase0a_fixture(tmp_path, availability)
    labels_path = _write_labels(tmp_path)

    with pytest.raises(ValueError, match="teacher-blind|frozen schema"):
        evaluator.build_phase0b_coverage(contract_path, labels_path)


def test_phase0b_never_mutates_frozen_contract_and_is_order_deterministic(tmp_path):
    availability = _availability_rows(
        ["2024-01-01 01:00:00", "2024-01-02 01:00:00"]
    )
    availability.loc[
        availability["source"].eq("LDAPS"), "source_state"
    ] = "unusable"
    contract_path, _ = _write_phase0a_fixture(tmp_path, availability)
    labels_path = _write_labels(
        tmp_path, ["2024-01-01 01:00:00", "2024-01-02 01:00:00"]
    )
    before = contract_path.read_bytes()

    coverage, decision = evaluator.build_phase0b_coverage(contract_path, labels_path)
    shuffled_path, _ = _write_phase0a_fixture(
        tmp_path / "shuffled", availability.sample(frac=1.0, random_state=7)
    )
    shuffled_labels = _write_labels(
        tmp_path / "shuffled",
        ["2024-01-02 01:00:00", "2024-01-01 01:00:00"],
    )
    shuffled_coverage, shuffled_decision = evaluator.build_phase0b_coverage(
        shuffled_path, shuffled_labels
    )

    assert contract_path.read_bytes() == before
    pd.testing.assert_frame_equal(coverage, shuffled_coverage)
    assert decision["target_route_evidence"] == shuffled_decision["target_route_evidence"]
    assert decision["phase0a_config_sha256"] == contract_config_sha256(
        evaluator.load_frozen_phase0a_contract(contract_path)
    )
    assert decision["fit_budget"] == {
        "artifact_runs_total": 6,
        "reused_anchor_roles": 1,
        "reused_anchor_artifact_runs": 0,
        "new_source_expert_roles": 5,
        "masked_replay_controls": 1,
        "source_expert_outer_fold_fits": 45,
        "masked_replay_outer_fold_fits": 9,
        "outer_fold_fits": 54,
        "source_expert_final_refits": 15,
        "masked_replay_final_refits": 0,
        "final_refits": 15,
    }
    assert decision["phase1_role_budget"]["reused_zero_run_roles"] == [
        "P_both_lgb"
    ]
    json.dumps(decision, allow_nan=False)


def test_natural_missing_total_deduplicates_dates_across_routes(tmp_path):
    times = ["2024-01-01 01:00:00", "2024-01-01 02:00:00"]
    availability = _availability_rows(times)
    availability.loc[
        availability["source"].eq("LDAPS")
        & availability["forecast_kst_dtm"].eq(times[0]),
        "source_state",
    ] = "unusable"
    availability.loc[
        availability["source"].eq("GFS")
        & availability["forecast_kst_dtm"].eq(times[1]),
        "source_state",
    ] = "unusable"
    contract_path, _ = _write_phase0a_fixture(tmp_path, availability)
    labels_path = _write_labels(tmp_path, times)

    _, decision = evaluator.build_phase0b_coverage(contract_path, labels_path)

    g1 = next(
        row
        for row in decision["natural_missing_total"]
        if row["target"] == "kpx_group_1"
    )
    assert g1["official_rows"] == 2
    assert g1["distinct_days"] == 1


def test_target_fold_actual_mass_denominator_reconciles_all_official_rows(tmp_path):
    times = ["2024-01-01 01:00:00", "2024-01-01 02:00:00"]
    availability = _availability_rows(times)
    availability.loc[
        availability["target"].eq("kpx_group_1")
        & availability["source"].eq("LDAPS")
        & availability["forecast_kst_dtm"].eq(times[0]),
        "source_state",
    ] = "unusable"
    contract_path, _ = _write_phase0a_fixture(tmp_path, availability)
    labels_path = _write_labels(tmp_path, times)
    labels = pd.read_csv(labels_path, encoding="utf-8-sig")
    labels["kpx_group_1"] = [5000.0, 15000.0]
    labels.to_csv(labels_path, index=False, encoding="utf-8-sig")

    coverage, _ = evaluator.build_phase0b_coverage(contract_path, labels_path)

    g1_f3 = coverage.loc[
        coverage["target"].eq("kpx_group_1") & coverage["fold"].eq("F3")
    ]
    missing = g1_f3.loc[g1_f3["route"].eq("LDAPS_UNAVAILABLE")].iloc[0]
    assert missing["actual_mass"] == pytest.approx(5000.0)
    assert missing["target_fold_actual_mass"] == pytest.approx(20000.0)
    assert missing["actual_mass_fraction"] == pytest.approx(0.25)
    assert g1_f3["actual_mass_fraction"].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("preexisting", [False, True])
def test_phase0b_bundle_rolls_back_on_publish_failure(monkeypatch, tmp_path, preexisting):
    coverage = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "route": ["LDAPS_UNAVAILABLE"],
            "fold": ["F2"],
            "year_month": ["2024-01"],
            "official_rows": [1],
            "distinct_days": [1],
            "actual_mass": [5000.0],
            "target_fold_actual_mass": [10000.0],
            "actual_mass_fraction": [0.5],
        }
    )
    decision = {
        "version": "gbdt_v7_phase0_decision_v1",
        "phase0a_config_sha256": "a" * 64,
        "target_route_evidence": [],
    }
    report_path = tmp_path / "reports/gbdt_v7_phase0_report_ko.md"
    expected_paths = {
        "coverage": tmp_path
        / "reports/analysis_runs/gbdt_v7_evaluation_coverage.csv",
        "decision": tmp_path
        / "reports/analysis_runs/gbdt_v7_phase0_decision.json",
        "report": report_path,
    }
    if preexisting:
        for name, path in expected_paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"old-{name}".encode())
    before = {
        name: path.read_bytes() if path.exists() else None
        for name, path in expected_paths.items()
    }
    real_replace = evaluator.os.replace
    calls = 0

    def failing_replace(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected Phase0B publish failure")
        return real_replace(source, destination)

    monkeypatch.setattr(evaluator.os, "replace", failing_replace)

    with pytest.raises(OSError, match="injected Phase0B"):
        evaluator.write_phase0b_artifacts(coverage, decision, report_path)

    assert {
        name: path.read_bytes() if path.exists() else None
        for name, path in expected_paths.items()
    } == before
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.bak"))


def test_phase0b_writer_uses_local_report_names_and_never_creates_submission(tmp_path):
    coverage = pd.DataFrame(
        columns=[
            "target",
            "route",
            "fold",
            "year_month",
            "official_rows",
            "distinct_days",
            "actual_mass",
            "target_fold_actual_mass",
            "actual_mass_fraction",
        ]
    )
    decision = {
        "version": "gbdt_v7_phase0_decision_v1",
        "phase0a_config_sha256": "a" * 64,
        "target_route_evidence": [],
    }

    outputs = evaluator.write_phase0b_artifacts(
        coverage, decision, tmp_path / "reports/gbdt_v7_phase0_report_ko.md"
    )

    assert set(outputs) == {"coverage", "decision", "report"}
    assert not list(tmp_path.rglob("*_submit.csv"))
    assert not list(tmp_path.rglob("submission.csv"))
    assert not list(tmp_path.rglob("*test_predictions*"))
    json.loads(outputs["decision"].read_text(encoding="utf-8"))

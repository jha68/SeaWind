from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from audit_external_data_v6 import (
    audit_source,
    classify_source,
    classify_station_mos,
    phase0_decision,
    validate_external_columns,
)


def test_missing_script_keeps_local_but_blocks_submission() -> None:
    row = classify_source(
        strict_cutoff_pass=True,
        final_artifact_pass=True,
        scripts_present=False,
        raw_present=True,
        license_present=True,
    )

    assert row["local_state"] == "ELIGIBLE_FOR_LOCAL_EXPERIMENT"
    assert row["submission_state"] == "BLOCKED_PROVENANCE"


def test_cutoff_failure_blocks_local_and_submission() -> None:
    row = classify_source(
        strict_cutoff_pass=False,
        final_artifact_pass=True,
        scripts_present=True,
        raw_present=True,
        license_present=True,
    )

    assert row == {
        "local_state": "BLOCKED_LEAKAGE",
        "submission_state": "BLOCKED_LEAKAGE",
    }


def test_station_mos_requires_historical_own_cutoff() -> None:
    row = classify_station_mos(
        current_cutoff_pass=True,
        historical_own_cutoff_pass=False,
    )

    assert row["local_state"] == "BLOCKED_MOS_CAUSALITY"
    assert row["submission_state"] == "BLOCKED_MOS_CAUSALITY"


@pytest.mark.parametrize(
    "column",
    [
        "actual",
        "prediction",
        "residual",
        "kpx_group_1",
        "kpx_group_2",
        "kpx_group_3",
    ],
)
def test_audit_refuses_label_or_prediction_columns(column: str) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        validate_external_columns(["forecast_kst_dtm", column])


def test_audit_source_profiles_a_valid_dynamic_table(tmp_path: Path) -> None:
    external_root = tmp_path / "external"
    external_root.mkdir()
    wide = external_root / "wide.csv"
    pd.DataFrame(
        {
            "forecast_kst_dtm": [
                "2025-01-01 00:00:00",
                "2025-01-01 01:00:00",
            ],
            "wind_speed": [3.0, 4.0],
        }
    ).to_csv(wide, index=False)
    audit = external_root / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "status": "pass",
                "violation_counts": {"source_at_or_after_cutoff": 0},
            }
        ),
        encoding="utf-8",
    )
    script = tmp_path / "scripts" / "builder.py"
    script.parent.mkdir()
    script.write_text("# reproducible\n", encoding="utf-8")
    license_file = tmp_path / "docs" / "license.md"
    license_file.parent.mkdir()
    license_file.write_text("public licence\n", encoding="utf-8")
    spec = {
        "wide": "wide.csv",
        "audits": ["audit.json"],
        "expected_scripts": ["scripts/builder.py"],
        "license_evidence": ["docs/license.md"],
        "availability_evidence": "PROVIDER_OBJECT_TIMESTAMP",
        "raw_required_for_submission": False,
    }

    result = audit_source(
        "test_source",
        spec,
        project_root=tmp_path,
        external_root=external_root,
        expected_target_hours=2,
    )

    assert result["row_count"] == 2
    assert result["duplicate_timestamp_count"] == 0
    assert result["local_state"] == "ELIGIBLE_FOR_LOCAL_EXPERIMENT"
    assert result["submission_state"] == "ELIGIBLE_FOR_SUBMISSION"


def test_audit_source_uses_source_specific_expected_calendar(
    tmp_path: Path,
) -> None:
    external_root = tmp_path / "external"
    external_root.mkdir()
    pd.DataFrame(
        {
            "forecast_kst_dtm": [
                "2025-01-01 00:00:00",
                "2025-01-01 01:00:00",
            ],
            "wind_speed": [3.0, 4.0],
        }
    ).to_csv(external_root / "wide.csv", index=False)
    (external_root / "audit.json").write_text(
        json.dumps({"status": "pass", "violation_counts": {}}),
        encoding="utf-8",
    )
    spec = {
        "wide": "wide.csv",
        "audits": ["audit.json"],
        "expected_target_hours": 2,
        "expected_scripts": [],
        "license_evidence": [],
        "availability_evidence": "PROVIDER_OBJECT_TIMESTAMP",
        "raw_required_for_submission": False,
    }

    result = audit_source(
        "partial_calendar_source",
        spec,
        project_root=tmp_path,
        external_root=external_root,
        expected_target_hours=3,
    )

    assert result["row_count"] == 2
    assert result["integrity_pass"] is True


def test_audit_source_marks_duplicate_dynamic_key_as_integrity_failure(
    tmp_path: Path,
) -> None:
    external_root = tmp_path / "external"
    external_root.mkdir()
    pd.DataFrame(
        {
            "forecast_kst_dtm": ["2025-01-01", "2025-01-01"],
            "wind_speed": [3.0, 4.0],
        }
    ).to_csv(external_root / "wide.csv", index=False)
    (external_root / "audit.json").write_text(
        json.dumps({"verdict": "pass", "violation_counts": {}}),
        encoding="utf-8",
    )
    spec = {
        "wide": "wide.csv",
        "audits": ["audit.json"],
        "expected_scripts": [],
        "license_evidence": [],
        "availability_evidence": "PROVIDER_OBJECT_TIMESTAMP",
        "raw_required_for_submission": False,
    }

    result = audit_source(
        "test_source",
        spec,
        project_root=tmp_path,
        external_root=external_root,
        expected_target_hours=2,
    )

    assert result["duplicate_timestamp_count"] == 2
    assert result["local_state"] == "BLOCKED_PROVENANCE"
    assert result["integrity_pass"] is False


def test_phase0_authorizes_local_only_when_a_direct_source_is_eligible() -> None:
    decision = phase0_decision(
        pd.DataFrame(
            [
                {
                    "source_id": "station_mos",
                    "local_state": "BLOCKED_MOS_CAUSALITY",
                    "submission_state": "BLOCKED_MOS_CAUSALITY",
                },
                {
                    "source_id": "gefs",
                    "local_state": "ELIGIBLE_FOR_LOCAL_EXPERIMENT",
                    "submission_state": "BLOCKED_PROVENANCE",
                },
            ]
        )
    )

    assert decision["phase0_local_gate"] == "PASS"
    assert decision["phase0_submission_gate"] == "BLOCKED"
    assert decision["phase1_authorized"] is True

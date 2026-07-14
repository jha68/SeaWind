from __future__ import annotations

import pandas as pd
import pytest

from record_gbdt_submission_v4 import append_submission_record, validate_submission_registry


def valid_record(**updates: object) -> dict[str, object]:
    record: dict[str, object] = {
        "submission_id": "s1",
        "run_id": "run-1",
        "hypothesis_id": "h1",
        "parent_run_id": "parent",
        "changed_target": "kpx_group_2",
        "changed_factor": "source",
        "submission_sha256": "a" * 64,
        "actual_total_score": 0.625,
        "actual_one_minus_nmae": 0.87,
        "actual_ficr": 0.38,
        "parent_actual_total_score": 0.624,
    }
    record.update(updates)
    return record


def test_registry_computes_actual_delta_and_validates_score_formula() -> None:
    registry = append_submission_record(pd.DataFrame(), valid_record())

    assert registry.loc[0, "actual_total_delta"] == pytest.approx(0.001)
    assert registry.loc[0, "actual_total_score"] == pytest.approx(
        0.5 * registry.loc[0, "actual_one_minus_nmae"] + 0.5 * registry.loc[0, "actual_ficr"]
    )


def test_registry_rejects_formula_mismatch() -> None:
    with pytest.raises(ValueError, match="official score formula"):
        append_submission_record(pd.DataFrame(), valid_record(actual_total_score=0.63))


def test_registry_rejects_duplicate_submission_hash() -> None:
    existing = append_submission_record(pd.DataFrame(), valid_record())

    with pytest.raises(ValueError, match="duplicate submission hash"):
        append_submission_record(existing, valid_record(submission_id="s2", run_id="run-2"))


def test_registry_requires_one_target_for_confirmatory_run() -> None:
    record = valid_record(changed_target="__multiple__", information_role="confirmatory")

    with pytest.raises(ValueError, match="one target"):
        append_submission_record(pd.DataFrame(), record)


def test_registry_validator_rejects_duplicate_run_ids() -> None:
    frame = pd.DataFrame([valid_record(), valid_record(submission_id="s2", submission_sha256="b" * 64)])

    with pytest.raises(ValueError, match="duplicate run_id"):
        validate_submission_registry(frame)

from __future__ import annotations

import json

import pandas as pd
import pytest

from record_gbdt_submission_v4 import (
    append_submission_record,
    record_actual_result,
    refresh_pending_submission_hash,
    validate_submission_registry,
    write_registry,
)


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
        "contrast_run_id": "contrast",
        "question": "Does the factor improve the parent?",
        "possible_outcomes": "positive/neutral/negative",
        "decision_unlocked": "choose source",
        "next_if_positive": "promote",
        "next_if_neutral": "keep parent",
        "next_if_negative": "reject",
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


def test_registry_requires_information_first_fields_for_confirmatory_run() -> None:
    record = valid_record(question=None)

    with pytest.raises(ValueError, match="information-first fields"):
        append_submission_record(pd.DataFrame(), record)


def test_record_actual_result_updates_pending_row_and_parent_delta() -> None:
    pending = valid_record(
        submission_id="pending",
        actual_total_score=None,
        actual_one_minus_nmae=None,
        actual_ficr=None,
    )
    registry = append_submission_record(pd.DataFrame(), pending)

    updated = record_actual_result(
        registry,
        run_id="run-1",
        submission_id="1500000",
        actual_total_score=0.63,
        actual_one_minus_nmae=0.87,
        actual_ficr=0.39,
    )

    assert updated.loc[0, "submission_id"] == "1500000"
    assert updated.loc[0, "actual_total_delta"] == pytest.approx(0.006)
    assert updated.loc[0, "decision"] == "positive"


def test_record_actual_result_rejects_official_formula_mismatch() -> None:
    registry = append_submission_record(
        pd.DataFrame(),
        valid_record(
            submission_id="pending",
            actual_total_score=None,
            actual_one_minus_nmae=None,
            actual_ficr=None,
        ),
    )

    with pytest.raises(ValueError, match="official score formula"):
        record_actual_result(
            registry,
            run_id="run-1",
            submission_id="1500000",
            actual_total_score=0.64,
            actual_one_minus_nmae=0.87,
            actual_ficr=0.39,
        )


def test_pending_hash_can_refresh_before_actual_submission() -> None:
    registry = append_submission_record(
        pd.DataFrame(),
        valid_record(
            submission_id="pending",
            actual_total_score=None,
            actual_one_minus_nmae=None,
            actual_ficr=None,
        ),
    )

    refreshed = refresh_pending_submission_hash(registry, "run-1", "b" * 64)

    assert refreshed.loc[0, "submission_sha256"] == "b" * 64


def test_hash_refresh_rejects_already_scored_submission() -> None:
    registry = append_submission_record(pd.DataFrame(), valid_record())

    with pytest.raises(ValueError, match="already submitted"):
        refresh_pending_submission_hash(registry, "run-1", "b" * 64)


def test_write_registry_serializes_missing_values_as_standard_json_null(tmp_path) -> None:
    registry = append_submission_record(pd.DataFrame(), valid_record())
    registry = append_submission_record(
        registry,
        valid_record(
            run_id="run-2",
            submission_sha256="b" * 64,
            submission_id="pending",
            actual_total_score=None,
            actual_one_minus_nmae=None,
            actual_ficr=None,
        ),
    )
    source_csv_path = tmp_path / "source_registry.csv"
    registry.to_csv(source_csv_path, index=False)
    registry = pd.read_csv(source_csv_path)
    csv_path = tmp_path / "registry.csv"
    json_path = tmp_path / "registry.json"

    write_registry(registry, csv_path, json_path)

    text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in text
    parsed = json.loads(
        text,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-standard JSON constant: {value}")
        ),
    )
    assert parsed[1]["actual_total_score"] is None

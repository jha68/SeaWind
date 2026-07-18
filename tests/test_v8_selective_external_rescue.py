from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from v8_selective_external_rescue import (
    assert_valid_detector_target,
    build_discovery_help_labels,
    build_incremental_residual_help_labels,
    ficr_unit_price,
    load_v8_candidate_catalog,
    load_v8_contract,
    official_metrics_on_aligned_rows,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs" / "gbdt_v8_hard_row_contract.json"
CATALOG_PATH = ROOT / "configs" / "gbdt_v8_external_candidate_catalog.json"


EXPECTED_CONTRACT = {
    "version": "gbdt_v8_contract_v1",
    "target": "kpx_group_3",
    "fold_schema": "rolling_3fold_v3_frozen",
    "official_cf_min": 0.10,
    "ficr_boundaries": {"full": 0.06, "partial": 0.08},
    "nmae_material_gain": 0.005,
    "strong_error_gain": 0.010,
    "discovery_min_rows": 100,
    "discovery_min_days": 20,
    "discovery_oracle_gain_min": 0.0003,
    "deployment_gain_min": 0.0003,
    "external_incremental_gain_min": 0.0002,
    "availability_capture_drop_block": 0.10,
    "material_opposite": {
        "portfolio": -0.0002,
        "ficr": -0.0004,
        "hard_cohort": -0.0010,
    },
    "policy": {
        "weights": [0.05, 0.10, 0.15, 0.20],
        "caps": [0.10, 0.15, 0.20],
        "coverage": [0.05, 0.10, 0.20],
        "fixed_control": {"weight": 0.10, "cap": 0.15, "coverage": 0.10},
        "f3_policy_count": 1,
    },
    "bootstrap": {"repetitions": 1000, "seed": 20260718},
}


def _canonical_sha256(payload: dict[str, object], hash_field: str) -> str:
    unhashed = {key: value for key, value in payload.items() if key != hash_field}
    encoded = json.dumps(
        unhashed,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def residual_label_frame(
    *, anchor_error: float, base_error: float, external_error: float
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "actual": [500.0],
            "capacity": [1_000.0],
            "anchor_error_rate": [anchor_error],
            "base_only_residual_error_rate": [base_error],
            "external_residual_error_rate": [external_error],
        }
    )


def test_frozen_contract_has_exact_values_and_canonical_hash() -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert {
        key: value for key, value in payload.items() if key != "config_sha256"
    } == EXPECTED_CONTRACT
    assert payload["config_sha256"] == _canonical_sha256(payload, "config_sha256")

    contract = load_v8_contract(CONTRACT_PATH)
    assert contract.target == "kpx_group_3"
    assert contract.bootstrap == {"repetitions": 1000, "seed": 20260718}


def test_contract_loader_rejects_tampered_payload(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["nmae_material_gain"] = 0.006
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        load_v8_contract(path)


def test_candidate_catalog_freezes_exact_direct_blocks_and_survivor_cap() -> None:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert payload["direct_blocks"] == [
        "gefs_mean",
        "gefs_spread",
        "kma_safe",
        "ecmwf_det",
        "ecmwf_enfo",
        "ecmwf_det_enfo",
    ]
    assert payload["max_survivors"] == 2
    assert payload["catalog_sha256"] == _canonical_sha256(payload, "catalog_sha256")

    catalog = load_v8_candidate_catalog(CATALOG_PATH)
    assert catalog.max_survivors == 2
    assert catalog.direct_blocks == tuple(payload["direct_blocks"])


def test_candidate_catalog_loader_rejects_tampered_payload(tmp_path: Path) -> None:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    payload["max_survivors"] = 3
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        load_v8_candidate_catalog(path)


def test_ficr_unit_price_uses_closed_six_and_eight_percent_boundaries() -> None:
    error_rate = pd.Series([0.06, 0.060000001, 0.08, 0.080000001])

    assert ficr_unit_price(error_rate).tolist() == [4, 3, 3, 0]


def test_hard_primary_is_strictly_above_eight_percent() -> None:
    frame = pd.DataFrame(
        {
            "anchor_error_rate": [0.08, 0.080000001],
            "external_error_rate": [0.07, 0.07],
        }
    )

    labels = build_discovery_help_labels(frame)

    assert labels["hard_primary"].tolist() == [False, True]


def test_discovery_labels_use_direct_external_namespace() -> None:
    frame = pd.DataFrame(
        {
            "anchor_error_rate": [0.081],
            "external_error_rate": [0.079],
        }
    )

    labels = build_discovery_help_labels(frame)

    assert bool(labels.loc[0, "discovery_help_vs_anchor_ficr_any"])
    assert not bool(labels.loc[0, "discovery_help_vs_anchor_nmae_material"])
    assert labels.loc[0, "help_label_source"] == "direct_external_forecast"
    assert not bool(labels.loc[0, "detector_target_eligible"])


def test_ficr_help_does_not_require_half_percent_error_gain() -> None:
    frame = residual_label_frame(
        anchor_error=0.082,
        base_error=0.082,
        external_error=0.079,
    )
    labels = build_incremental_residual_help_labels(frame)
    assert bool(labels.loc[0, "incremental_external_help_vs_base_only_ficr_any"])
    assert not bool(labels.loc[0, "incremental_external_help_vs_base_only_nmae_material"])


def test_external_better_than_anchor_but_worse_than_base_is_not_incremental_help(
) -> None:
    frame = residual_label_frame(anchor_error=0.12, base_error=0.06, external_error=0.07)
    labels = build_incremental_residual_help_labels(frame)
    assert not bool(labels.loc[0, "incremental_external_help_vs_base_only_ficr_any"])
    assert not bool(labels.loc[0, "incremental_external_help_vs_base_only_nmae_material"])


def test_incremental_labels_declare_matched_residual_source() -> None:
    frame = residual_label_frame(anchor_error=0.12, base_error=0.10, external_error=0.07)

    labels = build_incremental_residual_help_labels(frame)

    assert labels.loc[0, "help_label_source"] == "matched_external_residual"
    assert bool(labels.loc[0, "detector_target_eligible"])


def test_direct_discovery_label_cannot_be_detector_target() -> None:
    with pytest.raises(ValueError, match="discovery label"):
        assert_valid_detector_target(
            "discovery_help_vs_anchor_ficr_any",
            "direct_external_forecast",
        )


def test_matched_residual_label_is_valid_detector_target() -> None:
    assert_valid_detector_target(
        "incremental_external_help_vs_base_only_ficr_any",
        "matched_external_residual",
    )


def test_official_metrics_pool_aligned_rows_and_clip_predictions() -> None:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_3"] * 4,
            "fold_id": ["G3-F1", "G3-F1", "G3-F2", "G3-F2"],
            "actual": [100.0, 900.0, 99.0, 1_000.0],
            "capacity": [1_000.0] * 4,
            "candidate_prediction": [40.0, 820.0, 99.0, 1_100.0],
        }
    )

    metrics = official_metrics_on_aligned_rows(frame, "candidate_prediction")

    assert metrics["official_eval_rows"] == 3
    assert metrics["official_nmae"] == pytest.approx((0.06 + 0.08 + 0.0) / 3.0)
    assert metrics["official_one_minus_nmae"] == pytest.approx(1.0 - (0.06 + 0.08) / 3.0)
    assert metrics["official_ficr"] == pytest.approx(
        (100 * 4 + 900 * 3 + 1_000 * 4) / (2_000 * 4)
    )
    assert metrics["official_score"] == pytest.approx(
        0.5 * metrics["official_one_minus_nmae"] + 0.5 * metrics["official_ficr"]
    )

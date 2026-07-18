from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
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
            "target": ["kpx_group_3"],
            "actual": [500.0],
            "capacity": [1_000.0],
            "anchor_error_rate": [anchor_error],
            "base_only_residual_error_rate": [base_error],
            "external_residual_error_rate": [external_error],
            "external_residual_source": ["matched_external_residual"],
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


def test_contract_loader_rejects_recomputed_noncanonical_hash(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["nmae_material_gain"] = 0.006
    payload["config_sha256"] = _canonical_sha256(payload, "config_sha256")
    path = tmp_path / "alternate-contract.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="frozen SHA-256"):
        load_v8_contract(path)


def test_contract_loader_rejects_integer_encoded_as_float(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["discovery_min_rows"] = 100.0
    payload["config_sha256"] = _canonical_sha256(payload, "config_sha256")
    path = tmp_path / "wrong-integer-type.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="discovery_min_rows.*int"):
        load_v8_contract(path)


def test_contract_loader_rejects_non_list_policy_grid(tmp_path: Path) -> None:
    payload = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    payload["policy"]["weights"] = {"0": 0.05}
    payload["config_sha256"] = _canonical_sha256(payload, "config_sha256")
    path = tmp_path / "wrong-list-type.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="policy.weights.*list"):
        load_v8_contract(path)


def test_loaded_contract_nested_structures_are_immutable() -> None:
    contract = load_v8_contract(CONTRACT_PATH)

    with pytest.raises(TypeError):
        contract.bootstrap["seed"] = 1
    with pytest.raises(AttributeError):
        contract.policy["weights"].append(0.25)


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


def test_candidate_catalog_rejects_recomputed_noncanonical_hash(tmp_path: Path) -> None:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    payload["max_survivors"] = 3
    payload["catalog_sha256"] = _canonical_sha256(payload, "catalog_sha256")
    path = tmp_path / "alternate-catalog.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="frozen SHA-256"):
        load_v8_candidate_catalog(path)


def test_candidate_catalog_rejects_survivor_cap_encoded_as_float(
    tmp_path: Path,
) -> None:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    payload["max_survivors"] = 2.0
    payload["catalog_sha256"] = _canonical_sha256(payload, "catalog_sha256")
    path = tmp_path / "wrong-cap-type.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="max_survivors.*int"):
        load_v8_candidate_catalog(path)


def test_ficr_unit_price_uses_closed_six_and_eight_percent_boundaries() -> None:
    error_rate = pd.Series([0.06, 0.060000001, 0.08, 0.080000001])

    assert ficr_unit_price(error_rate).tolist() == [4, 3, 3, 0]


def test_ficr_unit_price_rejects_non_finite_error_rate() -> None:
    with pytest.raises(ValueError, match="finite"):
        ficr_unit_price(pd.Series([np.inf]))


def test_hard_primary_is_strictly_above_eight_percent() -> None:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_3", "kpx_group_3"],
            "anchor_error_rate": [0.08, 0.080000001],
            "external_error_rate": [0.059, 0.059],
        }
    )

    labels = build_discovery_help_labels(frame)

    assert labels["hard_primary"].tolist() == [False, True]
    help_columns = [
        "discovery_help_vs_anchor_ficr_any",
        "discovery_help_vs_anchor_nmae_material",
        "discovery_help_vs_anchor_strong",
    ]
    assert not labels.loc[0, help_columns].any()
    assert labels.loc[1, help_columns].all()


def test_discovery_labels_use_direct_external_namespace() -> None:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_3"],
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


def test_incremental_builder_rejects_generic_direct_external_alias() -> None:
    frame = residual_label_frame(anchor_error=0.12, base_error=0.10, external_error=0.07)
    frame = frame.drop(columns=["external_residual_error_rate"])
    frame["external_error_rate"] = 0.07
    frame["external_residual_source"] = "direct_external_forecast"

    with pytest.raises(ValueError, match="direct discovery alias"):
        build_incremental_residual_help_labels(frame)


def test_incremental_builder_requires_matched_external_residual_provenance() -> None:
    frame = residual_label_frame(anchor_error=0.12, base_error=0.10, external_error=0.07)
    frame = frame.drop(columns=["external_residual_source"])

    with pytest.raises(ValueError, match="external_residual_source"):
        build_incremental_residual_help_labels(frame)


def test_incremental_help_labels_are_gated_by_strict_hard_primary_boundary() -> None:
    frame = pd.concat(
        [
            residual_label_frame(anchor_error=0.08, base_error=0.09, external_error=0.059),
            residual_label_frame(
                anchor_error=0.080000001,
                base_error=0.09,
                external_error=0.059,
            ),
        ],
        ignore_index=True,
    )

    labels = build_incremental_residual_help_labels(frame)

    help_columns = [
        "incremental_external_help_vs_base_only_ficr_any",
        "incremental_external_help_vs_base_only_nmae_material",
        "incremental_external_help_vs_base_only_strong",
    ]
    assert labels["hard_primary"].tolist() == [False, True]
    assert not labels.loc[0, help_columns].any()
    assert labels.loc[1, help_columns].all()


def test_label_builders_reject_non_g3_frames() -> None:
    discovery = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "capacity": [21_600.0],
            "anchor_error_rate": [0.10],
            "external_error_rate": [0.05],
        }
    )
    incremental = residual_label_frame(
        anchor_error=0.10,
        base_error=0.09,
        external_error=0.05,
    )
    incremental["target"] = "kpx_group_2"

    with pytest.raises(ValueError, match="G3-only"):
        build_discovery_help_labels(discovery)
    with pytest.raises(ValueError, match="G3-only"):
        build_incremental_residual_help_labels(incremental)


def test_discovery_builder_rejects_nullable_missing_target() -> None:
    frame = pd.DataFrame(
        {
            "target": pd.Series(["kpx_group_3", pd.NA], dtype="string"),
            "anchor_error_rate": [0.10, 0.10],
            "external_error_rate": [0.05, 0.05],
        }
    )

    with pytest.raises(ValueError, match="G3-only"):
        build_discovery_help_labels(frame)


def test_incremental_builder_rejects_nullable_missing_target() -> None:
    frame = pd.concat(
        [
            residual_label_frame(anchor_error=0.10, base_error=0.09, external_error=0.05),
            residual_label_frame(anchor_error=0.10, base_error=0.09, external_error=0.05),
        ],
        ignore_index=True,
    )
    frame["target"] = pd.Series(["kpx_group_3", pd.NA], dtype="string")

    with pytest.raises(ValueError, match="G3-only"):
        build_incremental_residual_help_labels(frame)


def test_incremental_builder_rejects_nullable_missing_residual_source() -> None:
    frame = pd.concat(
        [
            residual_label_frame(anchor_error=0.10, base_error=0.09, external_error=0.05),
            residual_label_frame(anchor_error=0.10, base_error=0.09, external_error=0.05),
        ],
        ignore_index=True,
    )
    frame["external_residual_source"] = pd.Series(
        ["matched_external_residual", pd.NA],
        dtype="string",
    )

    with pytest.raises(ValueError, match="external_residual_source"):
        build_incremental_residual_help_labels(frame)


def test_incremental_builder_rejects_nullable_missing_existing_label_source() -> None:
    frame = pd.concat(
        [
            residual_label_frame(anchor_error=0.10, base_error=0.09, external_error=0.05),
            residual_label_frame(anchor_error=0.10, base_error=0.09, external_error=0.05),
        ],
        ignore_index=True,
    )
    frame["help_label_source"] = pd.Series(
        ["matched_external_residual", pd.NA],
        dtype="string",
    )

    with pytest.raises(ValueError, match="help_label_source"):
        build_incremental_residual_help_labels(frame)


def test_label_builder_rejects_non_finite_error_rate() -> None:
    frame = residual_label_frame(
        anchor_error=np.inf,
        base_error=0.09,
        external_error=0.05,
    )

    with pytest.raises(ValueError, match="finite"):
        build_incremental_residual_help_labels(frame)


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


def test_official_metrics_rejects_non_g3_even_with_explicit_capacity() -> None:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_1"],
            "actual": [1_000.0],
            "capacity": [21_600.0],
            "prediction": [1_000.0],
        }
    )

    with pytest.raises(ValueError, match="G3-only"):
        official_metrics_on_aligned_rows(frame, "prediction")


def test_official_metrics_rejects_mixed_target_frame() -> None:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_3", "kpx_group_2"],
            "actual": [1_000.0, 1_000.0],
            "capacity": [21_000.0, 21_600.0],
            "prediction": [1_000.0, 1_000.0],
        }
    )

    with pytest.raises(ValueError, match="G3-only"):
        official_metrics_on_aligned_rows(frame, "prediction")


def test_official_metrics_rejects_nullable_missing_target() -> None:
    frame = pd.DataFrame(
        {
            "target": pd.Series(["kpx_group_3", pd.NA], dtype="string"),
            "actual": [1_000.0, 1_000.0],
            "capacity": [21_000.0, 21_000.0],
            "prediction": [1_000.0, 1_000.0],
        }
    )

    with pytest.raises(ValueError, match="G3-only"):
        official_metrics_on_aligned_rows(frame, "prediction")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("capacity", np.inf),
        ("actual", np.inf),
        ("prediction", np.inf),
    ],
)
def test_official_metrics_rejects_non_finite_values(column: str, value: float) -> None:
    frame = pd.DataFrame(
        {
            "target": ["kpx_group_3"],
            "actual": [1_000.0],
            "capacity": [21_000.0],
            "prediction": [1_000.0],
        }
    )
    frame[column] = value

    with pytest.raises(ValueError, match="finite"):
        official_metrics_on_aligned_rows(frame, "prediction")

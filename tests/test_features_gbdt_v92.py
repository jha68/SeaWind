from __future__ import annotations

from pathlib import Path

from features_gbdt_v92 import (
    build_v92_bundle,
    family_bundle_fingerprint,
    materialize_shared_v92_inputs,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/config/workspace/SeaWind")


def test_shared_external_segment_is_exactly_142_g1_columns() -> None:
    shared = materialize_shared_v92_inputs(str(DATA_ROOT))
    assert len(shared.external_columns) == 142
    assert not any("ecmwf" in column.casefold() for column in shared.external_columns)


def test_family_native_and_c5_counts_are_frozen() -> None:
    shared = materialize_shared_v92_inputs(str(DATA_ROOT))
    expected_native = {"catboost": 1310, "xgboost": 1323}
    for family, native_count in expected_native.items():
        native = build_v92_bundle(ROOT, DATA_ROOT, family, "Native", "F1", shared=shared)
        c5 = build_v92_bundle(ROOT, DATA_ROOT, family, "C5", "F1", shared=shared)
        assert len(native.feature_columns["kpx_group_1"]) == native_count
        assert len(c5.feature_columns["kpx_group_1"]) == native_count + 142
        assert family_bundle_fingerprint(native) != family_bundle_fingerprint(c5)


def test_c6_appends_exact_shared_six_mos_columns() -> None:
    shared = materialize_shared_v92_inputs(str(DATA_ROOT))
    cat = build_v92_bundle(ROOT, DATA_ROOT, "catboost", "C6", "F1", shared=shared)
    xgb = build_v92_bundle(ROOT, DATA_ROOT, "xgboost", "C6", "F1", shared=shared)
    assert cat.feature_columns["kpx_group_1"][-6:] == xgb.feature_columns["kpx_group_1"][-6:]
    assert len(cat.feature_columns["kpx_group_1"]) == 1310 + 148
    assert len(xgb.feature_columns["kpx_group_1"]) == 1323 + 148
    assert cat.x_train["kpx_group_1"].iloc[:, -6:].equals(
        xgb.x_train["kpx_group_1"].iloc[:, -6:]
    )

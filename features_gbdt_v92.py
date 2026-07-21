from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from features_gbdt_v2 import BaseFeatureFrames, FeatureBundle, build_feature_bundle
from features_gbdt_v9 import build_v9_bundle, materialize_v9_candidate_target_schema
from gbdt_v92 import (
    FamilySpec,
    canonical_sha256,
    load_family_manifest,
    load_v92_contract,
)
from mos_gbdt_v9 import MOS_COLUMNS
from train_gbdt_candidates_v2 import coerce_numeric_frame, select_feature_frame
from validation_gbdt_v3 import canonical_sha256 as v3_canonical_sha256


TARGET = "kpx_group_1"
FORECAST_TIME_COLUMN = "forecast_kst_dtm"
ALLOWED_EXTERNAL_LINEAGE = frozenset({"TIME", "STATIC", "GFS", "LDAPS", "KMA", "GEFS", "MOS"})


@dataclass(frozen=True)
class SharedV92Inputs:
    native: FeatureBundle
    v9_c5: FeatureBundle
    external_columns: tuple[str, ...]
    external_lineage: Mapping[str, tuple[str, ...]]


@lru_cache(maxsize=2)
def materialize_native_v92_inputs(data_root_value: str) -> FeatureBundle:
    data_root = Path(data_root_value).resolve()
    return build_feature_bundle(data_root / "open")


def _copy_base(base: BaseFeatureFrames) -> BaseFeatureFrames:
    return BaseFeatureFrames(
        train_df=base.train_df.copy(deep=True),
        test_df=base.test_df.copy(deep=True),
        train_spatial={key: value.copy(deep=True) for key, value in base.train_spatial.items()},
        test_spatial={key: value.copy(deep=True) for key, value in base.test_spatial.items()},
        spatial_metadata=base.spatial_metadata.copy(deep=True),
    )


@lru_cache(maxsize=2)
def materialize_shared_v92_inputs(data_root_value: str) -> SharedV92Inputs:
    data_root = Path(data_root_value).resolve()
    import train_gbdt_v9 as trainer

    gate = trainer._load_training_gate(data_root)
    native_schema = {
        target: materialize_v9_candidate_target_schema(gate.final_schema, "C0", target)
        for target in ("kpx_group_1", "kpx_group_2", "kpx_group_3")
    }
    raw_native = materialize_native_v92_inputs(str(data_root))
    v9_native = trainer._prepare_native_v9_bundle(raw_native, native_schema)
    c5_candidate = gate.catalog.by_id("C5")
    v9_c5 = build_v9_bundle(
        v9_native,
        c5_candidate,
        trainer._load_external_source_frames(data_root),
        gate.source_manifest,
    )
    native_columns = tuple(v9_native.x_train[TARGET].columns)
    c5_columns = tuple(v9_c5.x_train[TARGET].columns)
    if c5_columns[: len(native_columns)] != native_columns:
        raise ValueError("V9 C5 is not a cumulative native schema")
    external_columns = c5_columns[len(native_columns) :]
    if len(external_columns) != 142 or len(set(external_columns)) != 142:
        raise ValueError("V9.2 C5 external segment must contain exactly 142 columns")
    audit = v9_c5.audit.get("v9", {})
    membership = audit.get("block_membership", {}).get(TARGET, {})
    lineage = audit.get("lineage", {}).get(TARGET, {})
    if any(membership.get(column) not in {"kma_compact", "gefs", "interaction"} for column in external_columns):
        raise ValueError("V9.2 G1 external segment contains a forbidden block")
    if any("ecmwf" in column.casefold() for column in external_columns):
        raise ValueError("ECMWF is forbidden from the V9.2 G1 segment")
    external_lineage = {
        column: tuple(map(str, lineage.get(column, ()))) for column in external_columns
    }
    return SharedV92Inputs(
        native=raw_native,
        v9_c5=v9_c5,
        external_columns=external_columns,
        external_lineage=external_lineage,
    )


def _read_feature_schema(data_root: Path, spec: FamilySpec) -> tuple[str, ...]:
    path = data_root / spec.schema_path
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"invalid V9.2 incumbent feature schema: {path}") from error
    if list(frame.columns) != ["feature"] or frame["feature"].isna().any():
        raise ValueError("V9.2 incumbent feature schema must contain one feature column")
    columns = tuple(frame["feature"].astype(str))
    if len(columns) != spec.native_feature_count or len(columns) != len(set(columns)):
        raise ValueError("V9.2 incumbent feature count/uniqueness mismatch")
    if v3_canonical_sha256(list(columns)) != spec.native_feature_hash:
        raise ValueError("V9.2 incumbent feature schema hash mismatch")
    return columns


def _native_family_frames(native: FeatureBundle, data_root: Path, spec: FamilySpec) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    expected = _read_feature_schema(data_root, spec)
    selected_train = select_feature_frame(native.x_train[TARGET], spec.feature_family)
    missing_train = set(expected) - set(selected_train.columns)
    missing_test = set(expected) - set(native.x_test[TARGET].columns)
    if missing_train or missing_test:
        raise ValueError("V9.2 family-native bundle lacks incumbent columns")
    train = coerce_numeric_frame(selected_train.loc[:, list(expected)]).copy(deep=True)
    test = coerce_numeric_frame(native.x_test[TARGET].loc[:, list(expected)]).copy(deep=True)
    if tuple(train.columns) != expected or tuple(test.columns) != expected:
        raise ValueError("V9.2 family-native feature order mismatch")
    return train, test, expected


def load_v92_mos_frame(store_root: Path, fold_id: str) -> pd.DataFrame:
    if fold_id not in {"F1", "F2", "F3"}:
        raise ValueError("V9.2 MOS fold must be F1, F2, or F3")
    path = Path(store_root) / f"{fold_id}.parquet"
    try:
        frame = pd.read_parquet(path)
    except (OSError, ValueError) as error:
        raise ValueError(f"invalid V9.2 MOS store: {path}") from error
    expected = [FORECAST_TIME_COLUMN, "operational_day", *MOS_COLUMNS]
    if list(frame.columns) != expected:
        raise ValueError("V9.2 MOS store schema mismatch")
    frame[FORECAST_TIME_COLUMN] = pd.to_datetime(frame[FORECAST_TIME_COLUMN], errors="raise")
    frame["operational_day"] = pd.to_datetime(frame["operational_day"], errors="raise")
    if frame[FORECAST_TIME_COLUMN].duplicated().any():
        raise ValueError("V9.2 MOS store has duplicate row keys")
    expected_day = frame[FORECAST_TIME_COLUMN].dt.normalize().where(
        frame[FORECAST_TIME_COLUMN].dt.hour.ne(0),
        frame[FORECAST_TIME_COLUMN].dt.normalize() - pd.Timedelta(days=1),
    )
    if not frame["operational_day"].eq(expected_day).all():
        raise ValueError("V9.2 MOS operational-day identity mismatch")
    return frame


def build_v92_bundle(
    checkout_root: Path,
    data_root: Path,
    family: str,
    package: str,
    fold_id: str,
    *,
    shared: SharedV92Inputs | None = None,
    mos_store_root: Path | None = None,
) -> FeatureBundle:
    checkout = Path(checkout_root).resolve()
    data = Path(data_root).resolve()
    contract = load_v92_contract(checkout / "configs/gbdt_v92_contract.json")
    families = load_family_manifest(checkout / "configs/gbdt_v92_family_manifest.json", contract)
    if family not in families:
        raise ValueError("V9.2 family must be catboost or xgboost")
    if package not in {"Native", "C5", "C6"}:
        raise ValueError("V9.2 package must be Native, C5, or C6")
    if fold_id not in {"F1", "F2", "F3"}:
        raise ValueError("V9.2 fold must be F1, F2, or F3")
    if shared is None and package == "Native":
        native = materialize_native_v92_inputs(str(data))
    else:
        shared = shared or materialize_shared_v92_inputs(str(data))
        native = shared.native
    train, test, native_columns = _native_family_frames(native, data, families[family])
    lineage: dict[str, tuple[str, ...]] = {column: ("NATIVE",) for column in native_columns}
    membership: dict[str, str] = {column: "native" for column in native_columns}

    if package in {"C5", "C6"}:
        if shared is None:
            raise AssertionError("V9.2 external package requires shared external inputs")
        external_train = shared.v9_c5.x_train[TARGET].loc[:, list(shared.external_columns)].copy(deep=True)
        external_test = shared.v9_c5.x_test[TARGET].loc[:, list(shared.external_columns)].copy(deep=True)
        collisions = set(train.columns).intersection(external_train.columns)
        if collisions:
            raise ValueError(f"V9.2 external/native column collision: {sorted(collisions)[:5]}")
        if len(external_train) != len(train) or not external_train.index.equals(train.index):
            raise ValueError("V9.2 external train row/index parity mismatch")
        if len(external_test) != len(test) or not external_test.index.equals(test.index):
            raise ValueError("V9.2 external test row/index parity mismatch")
        train = pd.concat([train, external_train], axis=1)
        test = pd.concat([test, external_test], axis=1)
        lineage.update(shared.external_lineage)
        membership.update({column: "external" for column in shared.external_columns})

    if package == "C6":
        store_root = mos_store_root or checkout / "reports/artifacts/gbdt_v92_mos_feature_store"
        mos = load_v92_mos_frame(store_root, fold_id)
        if shared is None:
            raise AssertionError("V9.2 MOS package requires shared inputs")
        keys = shared.native.base.train_df.loc[:, [FORECAST_TIME_COLUMN]].copy()
        keys[FORECAST_TIME_COLUMN] = pd.to_datetime(keys[FORECAST_TIME_COLUMN], errors="raise")
        if not keys[FORECAST_TIME_COLUMN].reset_index(drop=True).equals(
            mos[FORECAST_TIME_COLUMN].reset_index(drop=True)
        ):
            raise ValueError("V9.2 MOS store/base key parity mismatch")
        mos_values = mos.loc[:, list(MOS_COLUMNS)].copy(deep=True)
        mos_values.index = train.index
        train = pd.concat([train, mos_values], axis=1)
        test_mos = pd.DataFrame(index=test.index)
        for column in MOS_COLUMNS:
            test_mos[column] = 1.0 if column.endswith("_missing") else np.nan
        test = pd.concat([test, test_mos], axis=1)
        lineage.update({column: ("MOS",) for column in MOS_COLUMNS})
        membership.update({column: "mos" for column in MOS_COLUMNS})

    added = len(train.columns) - len(native_columns)
    expected_added = {"Native": 0, "C5": 142, "C6": 148}[package]
    if added != expected_added or list(train.columns) != list(test.columns):
        raise ValueError("V9.2 package column-count/order mismatch")
    return FeatureBundle(
        base=_copy_base(native.base),
        x_train={TARGET: train},
        x_test={TARGET: test},
        feature_columns={TARGET: list(train.columns)},
        audit={
            "v92": {
                "family": family,
                "package": package,
                "fold_id": fold_id,
                "native_feature_count": len(native_columns),
                "added_feature_count": added,
                "lineage": {TARGET: {key: list(value) for key, value in lineage.items()}},
                "block_membership": {TARGET: membership},
                "test_inference_authorized": False,
            }
        },
    )


def family_bundle_fingerprint(bundle: FeatureBundle) -> str:
    if not isinstance(bundle, FeatureBundle) or set(bundle.x_train) != {TARGET}:
        raise ValueError("V9.2 bundle fingerprint requires one G1 matrix")
    frame = bundle.x_train[TARGET]
    payload = {
        "columns": list(map(str, frame.columns)),
        "dtypes": frame.dtypes.astype(str).tolist(),
        "row_count": len(frame),
        "audit": bundle.audit.get("v92", {}),
    }
    return canonical_sha256(payload)


__all__ = [
    "SharedV92Inputs", "build_v92_bundle", "family_bundle_fingerprint",
    "load_v92_mos_frame", "materialize_native_v92_inputs", "materialize_shared_v92_inputs",
]

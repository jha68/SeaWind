from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import FeatureBundle


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
FORBIDDEN_LINEAGE_TOKENS = (
    "open_meteo",
    "open-meteo",
    "openmeteo",
)
PHASE2_BLOCKS = (
    "gefs_mean",
    "gefs_spread",
    "gefs_cross_source",
    "kma_safe",
    "station_d2_compact",
    "terrain_direction",
    "ecmwf_det_g3",
    "ecmwf_thermo_g3",
    "ecmwf_enfo_g3",
)
TERRAIN_METRICS = (
    "upwind_elevation_delta_m_mean",
    "upwind_elevation_delta_m_std",
    "upwind_elevation_delta_m_p90",
    "upwind_elevation_delta_m_max",
    "upwind_slope_deg_mean",
    "upwind_slope_deg_std",
    "upwind_slope_deg_p90",
    "upwind_slope_deg_max",
    "upwind_cover_tree_cover_fraction",
    "upwind_cover_grassland_fraction",
    "upwind_cover_cropland_fraction",
    "upwind_cover_built_up_fraction",
    "upwind_cover_bare_sparse_fraction",
    "upwind_cover_water_fraction",
)
TERRAIN_RADII_M = (1000, 3000, 5000, 10000)


@dataclass(frozen=True)
class ExternalBlockFrames:
    train: pd.DataFrame
    test: pd.DataFrame
    feature_columns: tuple[str, ...]
    availability_train: pd.Series
    availability_test: pd.Series
    audit: dict[str, Any]


def stable_schema_hash(columns: Sequence[str]) -> str:
    payload = json.dumps(
        [str(column) for column in columns],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_block_catalog(payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True).lower()
    if any(token in serialized for token in FORBIDDEN_LINEAGE_TOKENS):
        raise ValueError("Open-Meteo is excluded from V6")
    blocks = payload.get("blocks")
    if blocks is None or not isinstance(blocks, Mapping):
        raise ValueError("V6 contract must contain a blocks mapping")


def _target_token(target: str) -> str:
    mapping = {
        "kpx_group_1": "g1",
        "kpx_group_2": "g2",
        "kpx_group_3": "g3",
    }
    if target not in mapping:
        raise ValueError(f"Unknown target: {target}")
    return mapping[target]


def validate_phase2_block_request(block_id: str, target: str) -> None:
    _target_token(target)
    if block_id == "station_mos_compact":
        raise ValueError("station_mos_compact is BLOCKED_MOS_CAUSALITY")
    if block_id not in PHASE2_BLOCKS:
        raise ValueError(f"Unknown or unauthorized Phase 2 block: {block_id}")
    if block_id.startswith("ecmwf_") and target != "kpx_group_3":
        raise ValueError(f"{block_id} is restricted to kpx_group_3")


def _kma_safe_columns(columns: Sequence[str]) -> tuple[str, ...]:
    exact = {
        "kma_east_wind_component",
        "kma_north_wind_component",
        "kma_temp_1h",
        "kma_humidity",
        "kma_precip_1h",
        "kma_precip_prob",
        "kma_wind_speed_filled",
        "kma_wind_speed_fill_source_code",
        "kma_wind_speed_was_missing",
        "kma_wind_speed_filled_cubed",
        "kma_east_wind_component_filled",
        "kma_east_wind_component_fill_source_code",
        "kma_east_wind_component_was_missing",
        "kma_north_wind_component_filled",
        "kma_north_wind_component_fill_source_code",
        "kma_north_wind_component_was_missing",
        "kma_component_wind_speed",
        "kma_component_wind_speed_cubed",
        "kma_component_wind_dir_sin",
        "kma_component_wind_dir_cos",
        "kma_component_wind_speed_filled",
        "kma_component_wind_speed_filled_cubed",
        "kma_component_wind_dir_filled_sin",
        "kma_component_wind_dir_filled_cos",
    }
    return tuple(column for column in columns if column in exact)


def _station_compact_columns(columns: Sequence[str]) -> tuple[str, ...]:
    variables = (
        "temperature_c",
        "wind_speed_m_s",
        "wind_u_m_s",
        "wind_v_m_s",
        "humidity_pct",
    )
    suffixes = (
        "d2_same_hour",
        "d3_same_hour",
        "roll24_mean",
        "roll24_std",
        "roll24_count",
        "roll24_missing_rate",
        "roll72_mean",
        "roll72_std",
        "roll72_count",
        "roll72_missing_rate",
        "trend24_last12_minus_prior12",
    )
    selected: list[str] = []
    for column in columns:
        station_signal = column.startswith(("stn_asos_", "stn_aws_"))
        core = any(variable in column for variable in variables) and column.endswith(
            suffixes
        )
        pressure = column.startswith(
            ("stn_asos_local_pressure_hpa_", "stn_asos_sea_level_pressure_hpa_")
        ) and column.endswith(suffixes)
        disagreement = column.startswith("stn_agree_") and (
            "wind_" in column or "temperature_" in column or "humidity_" in column
        )
        if (station_signal and core) or pressure or disagreement:
            selected.append(column)
    return tuple(selected)


def phase2_source_columns(
    block_id: str,
    target: str,
    columns: Sequence[str],
) -> tuple[str, ...]:
    validate_phase2_block_request(block_id, target)
    token = _target_token(target)
    if block_id == "gefs_mean":
        return tuple(
            column
            for column in columns
            if column.startswith("gefs_geavg_") and column.endswith(f"_{token}")
        )
    if block_id == "gefs_spread":
        return tuple(
            column
            for column in columns
            if (
                column.startswith("gefs_gespr_")
                and column.endswith(f"_{token}")
            )
        )
    if block_id == "gefs_cross_source":
        return tuple(
            column
            for column in columns
            if column in {f"gefs_geavg_u10_{token}", f"gefs_geavg_v10_{token}"}
        )
    if block_id == "kma_safe":
        return _kma_safe_columns(columns)
    if block_id == "station_d2_compact":
        return _station_compact_columns(columns)
    if block_id == "terrain_direction":
        return tuple(metric for metric in TERRAIN_METRICS if metric in columns)
    if block_id == "ecmwf_det_g3":
        allowed = {
            f"ecmwf_ifs_{component}{level}_g3"
            for component in ("u", "v")
            for level in ("10", "925", "850")
        } | {
            f"ecmwf_ifs_wind_{kind}_{level}_g3"
            for kind in ("speed", "direction")
            for level in ("10", "925", "850")
        }
        return tuple(column for column in columns if column in allowed)
    if block_id == "ecmwf_thermo_g3":
        allowed = {
            "ecmwf_ifs_t2m_g3",
            "ecmwf_ifs_sp_g3",
            "ecmwf_ifs_t850_g3",
            "ecmwf_ifs_r850_g3",
        }
        return tuple(column for column in columns if column in allowed)
    if block_id == "ecmwf_enfo_g3":
        return tuple(
            column for column in columns if column.startswith("ecmwf_enfo_")
        )
    raise AssertionError(block_id)


def build_terrain_direction_features(
    terrain: pd.DataFrame,
    target: str,
    direction_sin: pd.Series,
    direction_cos: pd.Series,
) -> pd.DataFrame:
    validate_phase2_block_request("terrain_direction", target)
    if len(direction_sin) != len(direction_cos):
        raise ValueError("terrain direction sine/cosine row count mismatch")
    group = int(_target_token(target)[1:])
    scoped = terrain.loc[terrain["kpx_group"].astype(int).eq(group)].copy()
    required = {
        "sector_index",
        "sector_center_deg",
        "radius_m",
        *TERRAIN_METRICS,
    }
    missing = sorted(required.difference(scoped.columns))
    if missing:
        raise ValueError(f"terrain table missing columns: {missing}")
    angles = (
        np.degrees(
            np.arctan2(
                direction_sin.to_numpy(dtype=float),
                direction_cos.to_numpy(dtype=float),
            )
        )
        % 360.0
    )
    lower = np.floor(angles / 22.5).astype(int) % 16
    upper = (lower + 1) % 16
    weight = (angles - lower * 22.5) / 22.5
    output: dict[str, np.ndarray] = {}
    for radius in TERRAIN_RADII_M:
        radius_rows = scoped.loc[scoped["radius_m"].astype(int).eq(radius)].sort_values(
            "sector_index"
        )
        if radius_rows["sector_index"].astype(int).tolist() != list(range(16)):
            raise ValueError(f"terrain radius {radius} does not contain sectors 0..15")
        for metric in TERRAIN_METRICS:
            values = radius_rows[metric].to_numpy(dtype=float)
            interpolated = values[lower] * (1.0 - weight) + values[upper] * weight
            output[f"v6_terrain_r{radius}_{metric}"] = interpolated
    result = pd.DataFrame(output, index=direction_sin.index)
    if result.shape[1] != 56:
        raise AssertionError(f"terrain block must contain 56 columns, got {result.shape[1]}")
    return result


def _external_root(contract: Mapping[str, Any]) -> Path:
    path = Path(str(contract["external_root"]))
    if path.is_absolute():
        return path
    contract_path = contract.get("contract_path")
    if contract_path is None:
        return path.resolve()
    return (Path(str(contract_path)).resolve().parent.parent / path).resolve()


def _source_id(block_id: str) -> str:
    if block_id.startswith("gefs_"):
        return "gefs"
    if block_id == "kma_safe":
        return "kma_safe"
    if block_id == "station_d2_compact":
        return "station_d2"
    if block_id == "terrain_direction":
        return "terrain"
    if block_id == "ecmwf_det_g3":
        return "ecmwf_det"
    if block_id == "ecmwf_thermo_g3":
        return "ecmwf_thermo"
    if block_id == "ecmwf_enfo_g3":
        return "ecmwf_enfo"
    raise ValueError(f"No source mapping for {block_id}")


def _source_frame(
    contract: Mapping[str, Any], block_id: str
) -> pd.DataFrame:
    source_id = _source_id(block_id)
    source_spec = contract.get("blocks", {}).get(source_id)
    if not isinstance(source_spec, Mapping) or "wide" not in source_spec:
        raise ValueError(f"Contract has no wide source for {source_id}")
    path = _external_root(contract) / str(source_spec["wide"])
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def _joined_raw(
    keys: pd.DataFrame,
    source: pd.DataFrame,
    selected: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = source.loc[:, [FORECAST_TIME_COLUMN, *selected]].copy()
    joined, audit = join_external_blocks(
        keys.loc[:, [FORECAST_TIME_COLUMN]].copy(), [raw]
    )
    return joined.drop(columns=FORECAST_TIME_COLUMN), audit


def _direction_components(degrees: pd.Series) -> tuple[pd.Series, pd.Series]:
    radians = np.radians(pd.to_numeric(degrees, errors="coerce"))
    return np.sin(radians), np.cos(radians)


def _gefs_mean_features(raw: pd.DataFrame, target: str) -> pd.DataFrame:
    token = _target_token(target)
    result: dict[str, pd.Series] = {}
    for column in raw.columns:
        if "wind_direction" in column:
            level = column.split("wind_direction_", 1)[1].rsplit(f"_{token}", 1)[0]
            sine, cosine = _direction_components(raw[column])
            result[f"v6_gefs_mean_direction_{level}_sin"] = sine
            result[f"v6_gefs_mean_direction_{level}_cos"] = cosine
            continue
        name = column.removeprefix("gefs_geavg_").removesuffix(f"_{token}")
        result[f"v6_gefs_mean_{name}"] = pd.to_numeric(raw[column], errors="coerce")
    u10 = pd.to_numeric(raw[f"gefs_geavg_u10_{token}"], errors="coerce")
    v10 = pd.to_numeric(raw[f"gefs_geavg_v10_{token}"], errors="coerce")
    for level in ("925", "850"):
        u = pd.to_numeric(raw[f"gefs_geavg_u{level}_{token}"], errors="coerce")
        v = pd.to_numeric(raw[f"gefs_geavg_v{level}_{token}"], errors="coerce")
        result[f"v6_gefs_mean_shear_{level}_minus_10"] = np.hypot(u - u10, v - v10)
    gust = pd.to_numeric(raw[f"gefs_geavg_gust_surface_{token}"], errors="coerce")
    speed10 = pd.to_numeric(
        raw[f"gefs_geavg_wind_speed_10_{token}"], errors="coerce"
    )
    result["v6_gefs_mean_gust_factor_10"] = gust / speed10.clip(lower=0.1)
    return pd.DataFrame(result, index=raw.index)


def _gefs_spread_features(raw: pd.DataFrame, target: str) -> pd.DataFrame:
    token = _target_token(target)
    result = {
        f"v6_gefs_spread_{column.removeprefix('gefs_gespr_').removesuffix(f'_{token}')}": pd.to_numeric(
            raw[column], errors="coerce"
        )
        for column in raw.columns
    }
    return pd.DataFrame(result, index=raw.index)


def _gefs_cross_features(
    raw: pd.DataFrame,
    base: pd.DataFrame,
    target: str,
) -> pd.DataFrame:
    token = _target_token(target)
    ge_u = pd.to_numeric(raw[f"gefs_geavg_u10_{token}"], errors="coerce")
    ge_v = pd.to_numeric(raw[f"gefs_geavg_v10_{token}"], errors="coerce")
    gf_u = pd.to_numeric(
        base["gfs_heightAboveGround_10_10u_mean"], errors="coerce"
    )
    gf_v = pd.to_numeric(
        base["gfs_heightAboveGround_10_10v_mean"], errors="coerce"
    )
    ld_u = pd.to_numeric(
        base["ldaps_heightAboveGround_10_10u_mean"], errors="coerce"
    )
    ld_v = pd.to_numeric(
        base["ldaps_heightAboveGround_10_10v_mean"], errors="coerce"
    )
    ge_s, gf_s, ld_s = np.hypot(ge_u, ge_v), np.hypot(gf_u, gf_v), np.hypot(ld_u, ld_v)
    u_stack = np.column_stack([ge_u, gf_u, ld_u])
    v_stack = np.column_stack([ge_v, gf_v, ld_v])
    speed_stack = np.column_stack([ge_s, gf_s, ld_s])
    directions = np.arctan2(v_stack, u_stack)
    resultant = np.hypot(
        np.nanmean(np.cos(directions), axis=1),
        np.nanmean(np.sin(directions), axis=1),
    )
    return pd.DataFrame(
        {
            "v6_gefs_cross_gefs_minus_gfs_u10": ge_u - gf_u,
            "v6_gefs_cross_gefs_minus_gfs_v10": ge_v - gf_v,
            "v6_gefs_cross_gefs_minus_gfs_speed10": ge_s - gf_s,
            "v6_gefs_cross_gefs_minus_ldaps_u10": ge_u - ld_u,
            "v6_gefs_cross_gefs_minus_ldaps_v10": ge_v - ld_v,
            "v6_gefs_cross_gefs_minus_ldaps_speed10": ge_s - ld_s,
            "v6_gefs_cross_u10_std": np.nanstd(u_stack, axis=1),
            "v6_gefs_cross_u10_range": np.nanmax(u_stack, axis=1) - np.nanmin(u_stack, axis=1),
            "v6_gefs_cross_v10_std": np.nanstd(v_stack, axis=1),
            "v6_gefs_cross_v10_range": np.nanmax(v_stack, axis=1) - np.nanmin(v_stack, axis=1),
            "v6_gefs_cross_speed10_std": np.nanstd(speed_stack, axis=1),
            "v6_gefs_cross_speed10_range": np.nanmax(speed_stack, axis=1) - np.nanmin(speed_stack, axis=1),
            "v6_gefs_cross_direction_disagreement": 1.0 - resultant,
        },
        index=raw.index,
    )


def _simple_prefixed_features(
    raw: pd.DataFrame, prefix: str, remove_prefix: str
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            f"{prefix}{column.removeprefix(remove_prefix)}": pd.to_numeric(
                raw[column], errors="coerce"
            )
            for column in raw.columns
        },
        index=raw.index,
    )


def _ecmwf_det_features(raw: pd.DataFrame) -> pd.DataFrame:
    result: dict[str, pd.Series] = {}
    for column in raw.columns:
        if "wind_direction" in column:
            level = column.split("wind_direction_", 1)[1].removesuffix("_g3")
            sine, cosine = _direction_components(raw[column])
            result[f"v6_ecmwf_det_direction_{level}_sin"] = sine
            result[f"v6_ecmwf_det_direction_{level}_cos"] = cosine
        else:
            name = column.removeprefix("ecmwf_ifs_").removesuffix("_g3")
            result[f"v6_ecmwf_det_{name}"] = pd.to_numeric(
                raw[column], errors="coerce"
            )
    return pd.DataFrame(result, index=raw.index)


def _ecmwf_enfo_features(raw: pd.DataFrame) -> pd.DataFrame:
    result: dict[str, pd.Series | np.ndarray] = {}
    speeds: list[np.ndarray] = []
    for member in ("cf", "pf1", "pf2"):
        u = pd.to_numeric(raw[f"ecmwf_enfo_u10_{member}_g3"], errors="coerce")
        v = pd.to_numeric(raw[f"ecmwf_enfo_v10_{member}_g3"], errors="coerce")
        speed = np.hypot(u, v)
        speeds.append(np.asarray(speed, dtype=float))
        result[f"v6_ecmwf_enfo_u10_{member}"] = u
        result[f"v6_ecmwf_enfo_v10_{member}"] = v
        result[f"v6_ecmwf_enfo_speed10_{member}"] = speed
    stack = np.column_stack(speeds)
    speed_frame = pd.DataFrame(stack, index=raw.index)
    result["v6_ecmwf_enfo_speed10_mean"] = speed_frame.mean(axis=1)
    result["v6_ecmwf_enfo_speed10_std"] = speed_frame.std(axis=1, ddof=0)
    result["v6_ecmwf_enfo_speed10_range"] = speed_frame.max(axis=1) - speed_frame.min(axis=1)
    return pd.DataFrame(result, index=raw.index)


def _dynamic_features(
    block_id: str,
    target: str,
    raw: pd.DataFrame,
    base_features: pd.DataFrame,
) -> pd.DataFrame:
    if block_id == "gefs_mean":
        return _gefs_mean_features(raw, target)
    if block_id == "gefs_spread":
        return _gefs_spread_features(raw, target)
    if block_id == "gefs_cross_source":
        return _gefs_cross_features(raw, base_features, target)
    if block_id == "kma_safe":
        return _simple_prefixed_features(raw, "v6_kma_safe_", "kma_")
    if block_id == "station_d2_compact":
        return _simple_prefixed_features(raw, "v6_station_d2_", "stn_")
    if block_id == "ecmwf_det_g3":
        return _ecmwf_det_features(raw)
    if block_id == "ecmwf_thermo_g3":
        return _simple_prefixed_features(raw, "v6_ecmwf_", "ecmwf_ifs_").rename(
            columns=lambda column: column.removesuffix("_g3")
        )
    if block_id == "ecmwf_enfo_g3":
        return _ecmwf_enfo_features(raw)
    raise ValueError(f"Unsupported dynamic block: {block_id}")


def build_phase2_feature_block(
    bundle: FeatureBundle,
    block_id: str,
    target: str,
    contract: Mapping[str, Any],
) -> ExternalBlockFrames:
    validate_phase2_block_request(block_id, target)
    if block_id == "terrain_direction":
        terrain = _source_frame(contract, block_id)
        train = build_terrain_direction_features(
            terrain,
            target,
            bundle.x_train[target]["gfs_local_wd100_sin_dw"],
            bundle.x_train[target]["gfs_local_wd100_cos_dw"],
        )
        test = build_terrain_direction_features(
            terrain,
            target,
            bundle.x_test[target]["gfs_local_wd100_sin_dw"],
            bundle.x_test[target]["gfs_local_wd100_cos_dw"],
        )
        availability_train = train.notna().any(axis=1)
        availability_test = test.notna().any(axis=1)
        return ExternalBlockFrames(
            train=train,
            test=test,
            feature_columns=tuple(train.columns),
            availability_train=availability_train,
            availability_test=availability_test,
            audit={
                "block_id": block_id,
                "target": target,
                "feature_count": int(train.shape[1]),
                "train_missing_cells": int(train.isna().sum().sum()),
                "test_missing_cells": int(test.isna().sum().sum()),
                "join_status": "static_pass",
            },
        )

    source = _source_frame(contract, block_id)
    selected = phase2_source_columns(block_id, target, source.columns)
    if not selected:
        raise ValueError(f"{block_id}/{target} selected no source columns")
    train_raw, train_join_audit = _joined_raw(
        bundle.base.train_df, source, selected
    )
    test_raw, test_join_audit = _joined_raw(
        bundle.base.test_df, source, selected
    )
    train = _dynamic_features(
        block_id, target, train_raw, bundle.x_train[target]
    )
    test = _dynamic_features(block_id, target, test_raw, bundle.x_test[target])
    availability_train = train_raw.notna().all(axis=1)
    availability_test = test_raw.notna().all(axis=1)
    if block_id.startswith("ecmwf_"):
        train["v6_ecmwf_available"] = availability_train.astype(float)
        test["v6_ecmwf_available"] = availability_test.astype(float)
    if list(train.columns) != list(test.columns):
        raise ValueError(f"{block_id}/{target} train/test feature schema mismatch")
    return ExternalBlockFrames(
        train=train,
        test=test,
        feature_columns=tuple(train.columns),
        availability_train=availability_train,
        availability_test=availability_test,
        audit={
            "block_id": block_id,
            "target": target,
            "feature_count": int(train.shape[1]),
            "train_missing_cells": int(train.isna().sum().sum()),
            "test_missing_cells": int(test.isna().sum().sum()),
            "train_available_rows": int(availability_train.sum()),
            "test_available_rows": int(availability_test.sum()),
            "train_join_status": str(train_join_audit.iloc[0]["status"]),
            "test_join_status": str(test_join_audit.iloc[0]["status"]),
        },
    )


def augment_bundle_with_block(
    bundle: FeatureBundle,
    block_id: str,
    target_scope: Sequence[str],
    contract: Mapping[str, Any],
) -> FeatureBundle:
    targets = tuple(str(target) for target in target_scope)
    x_train = {target: frame.copy() for target, frame in bundle.x_train.items()}
    x_test = {target: frame.copy() for target, frame in bundle.x_test.items()}
    audit_rows: list[dict[str, Any]] = []
    for target in targets:
        block = build_phase2_feature_block(bundle, block_id, target, contract)
        collisions = sorted(set(block.feature_columns).intersection(x_train[target].columns))
        if collisions:
            raise ValueError(f"{block_id}/{target} feature collision: {collisions}")
        x_train[target] = pd.concat([x_train[target], block.train], axis=1)
        x_test[target] = pd.concat([x_test[target], block.test], axis=1)
        audit_rows.append(block.audit)
    feature_columns = {
        target: list(frame.columns) for target, frame in x_train.items()
    }
    audit = dict(bundle.audit)
    audit["v6_external_blocks"] = audit_rows
    return FeatureBundle(
        base=bundle.base,
        x_train=x_train,
        x_test=x_test,
        feature_columns=feature_columns,
        audit=audit,
    )


def load_contract(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("V6 contract must be a JSON object")
    for field in ("version", "external_root", "blocks"):
        if field not in payload:
            raise ValueError(f"V6 contract is missing {field}")
    validate_block_catalog(payload)
    return {**payload, "contract_path": str(resolved)}


def normalize_kst_timestamp(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="raise", format="mixed")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return parsed.astype("datetime64[us]")


def _validate_dynamic_frame(frame: pd.DataFrame, *, label: str) -> pd.DataFrame:
    if FORECAST_TIME_COLUMN not in frame:
        raise ValueError(f"{label} is missing {FORECAST_TIME_COLUMN}")
    normalized = frame.copy()
    normalized[FORECAST_TIME_COLUMN] = normalize_kst_timestamp(
        normalized[FORECAST_TIME_COLUMN]
    )
    if normalized[FORECAST_TIME_COLUMN].isna().any():
        raise ValueError(f"{label} has null forecast timestamps")
    if normalized[FORECAST_TIME_COLUMN].duplicated().any():
        raise ValueError(f"{label} has duplicate forecast_kst_dtm")
    return normalized


def join_external_blocks(
    base: pd.DataFrame,
    blocks: Sequence[pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if FORECAST_TIME_COLUMN not in base:
        raise ValueError(f"base is missing {FORECAST_TIME_COLUMN}")
    if base[FORECAST_TIME_COLUMN].duplicated().any():
        raise ValueError("base has duplicate forecast_kst_dtm")
    if not blocks:
        audit = pd.DataFrame(
            [
                {
                    "block_index": -1,
                    "base_rows": int(len(base)),
                    "joined_rows": int(len(base)),
                    "added_feature_count": 0,
                    "missing_cell_count": 0,
                    "status": "pass",
                }
            ]
        )
        return base.copy(), audit

    original_time = base[FORECAST_TIME_COLUMN].copy()
    result = base.copy()
    result[FORECAST_TIME_COLUMN] = normalize_kst_timestamp(
        result[FORECAST_TIME_COLUMN]
    )
    result["_v6_row_order"] = range(len(result))
    audit_rows: list[dict[str, Any]] = []

    for index, block in enumerate(blocks):
        normalized = _validate_dynamic_frame(block, label=f"block[{index}]")
        feature_columns = [
            column for column in normalized if column != FORECAST_TIME_COLUMN
        ]
        collisions = sorted(set(feature_columns).intersection(result.columns))
        if collisions:
            raise ValueError(f"external feature collision: {collisions}")
        before_rows = len(result)
        result = result.merge(
            normalized,
            on=FORECAST_TIME_COLUMN,
            how="left",
            sort=False,
            validate="one_to_one",
        )
        result = result.sort_values("_v6_row_order", kind="stable")
        if len(result) != before_rows:
            raise ValueError("external join changed row count")
        audit_rows.append(
            {
                "block_index": int(index),
                "base_rows": int(before_rows),
                "joined_rows": int(len(result)),
                "added_feature_count": int(len(feature_columns)),
                "missing_cell_count": int(
                    result.loc[:, feature_columns].isna().sum().sum()
                ),
                "status": "pass",
            }
        )

    result = result.sort_values("_v6_row_order", kind="stable").drop(
        columns="_v6_row_order"
    )
    result.index = base.index
    result[FORECAST_TIME_COLUMN] = original_time
    if not result[FORECAST_TIME_COLUMN].equals(base[FORECAST_TIME_COLUMN]):
        raise ValueError("external join changed timestamp order")
    return result, pd.DataFrame(audit_rows)

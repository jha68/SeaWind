"""Semantic weather registry, cutoff audit, and group-relative IDW geometry."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
import pandas as pd

from .jsonio import canonical_json_bytes
from .g3_contract import G3AdapterConfig


TARGETS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")
FORBIDDEN_RAW_TOKENS = (
    "actual",
    "label",
    "residual",
    "prediction",
    "grid_id",
    "future",
)


class AvailabilityError(RuntimeError):
    pass


@dataclass(frozen=True)
class SemanticFeature:
    semantic_id: str
    unit: str
    source_model: str
    spatial_role: str
    lead_definition: str
    raw_columns: tuple[str, ...]
    group_scope: tuple[str, ...]
    allowed_for_shared_source: bool


class SemanticRegistry(Mapping[str, SemanticFeature]):
    def __init__(self, features: tuple[SemanticFeature, ...]) -> None:
        self._features = {feature.semantic_id: feature for feature in features}
        if len(self._features) != len(features):
            raise ValueError("duplicate semantic feature ID")

    def __getitem__(self, key: str) -> SemanticFeature:
        return self._features[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._features)

    def __len__(self) -> int:
        return len(self._features)


@dataclass(frozen=True)
class IDWGeometry:
    weights: pd.DataFrame
    geometry_hash: str


def build_semantic_registry(path: Path) -> SemanticRegistry:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    spatial_role = str(payload["spatial_role"])
    lead_definition = str(payload["lead_definition"])
    group_scope = tuple(str(value) for value in payload["group_scope"])
    if set(group_scope) != set(TARGETS):
        raise ValueError("semantic registry group scope is incomplete")
    features: list[SemanticFeature] = []
    for item in payload["features"]:
        raw_columns = tuple(str(value) for value in item["raw_columns"])
        for column in raw_columns:
            lowered = column.lower()
            if any(token in lowered for token in FORBIDDEN_RAW_TOKENS):
                raise ValueError(
                    f"forbidden raw semantic source column: {column}"
                )
        features.append(
            SemanticFeature(
                semantic_id=str(item["semantic_id"]),
                unit=str(item["unit"]),
                source_model=str(item["source_model"]),
                spatial_role=spatial_role,
                lead_definition=lead_definition,
                raw_columns=raw_columns,
                group_scope=group_scope,
                allowed_for_shared_source=bool(
                    payload["allowed_for_shared_source"]
                ),
            )
        )
    return SemanticRegistry(tuple(features))


def build_group_static_features(
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    required = {"target", "latitude", "longitude", "capacity"}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(f"authorized group static metadata missing: {missing}")
    frame = metadata.loc[:, ["target", "latitude", "longitude", "capacity"]].copy()
    if set(frame["target"].astype(str)) != set(TARGETS) or frame["target"].duplicated().any():
        raise ValueError("authorized group static target scope is invalid")
    values = frame[["latitude", "longitude", "capacity"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(frame["capacity"] <= 0.0):
        raise ValueError("authorized group static values must be finite and positive")
    output = pd.DataFrame(index=frame["target"].astype(str))
    output.index.name = "target"
    output["group_id_is_g1"] = (output.index == "kpx_group_1").astype(float)
    output["group_id_is_g2"] = (output.index == "kpx_group_2").astype(float)
    statistics: dict[str, dict[str, float]] = {}
    for source, destination in (
        ("latitude", "normalized_group_latitude"),
        ("longitude", "normalized_group_longitude"),
        ("capacity", "normalized_capacity"),
    ):
        series = frame.set_index("target")[source].astype(float).reindex(output.index)
        mean = float(series.mean())
        std = float(series.std(ddof=0))
        if std < 1e-12:
            output[destination] = 0.0
        else:
            output[destination] = (series - mean) / std
        statistics[source] = {"mean": mean, "std_ddof0": std}
    manifest = {
        "source": "AUTHORIZED_INFERENCE_CONTEXT",
        "statistics": statistics,
        "target_order": list(output.index),
    }
    return output, manifest


def _haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    radius = 6371.0
    lat1_rad = np.deg2rad(lat1)
    lon1_rad = np.deg2rad(lon1)
    lat2_rad = np.deg2rad(lat2)
    lon2_rad = np.deg2rad(lon2)
    dlat = lat1_rad - lat2_rad
    dlon = lon1_rad - lon2_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad)
        * np.cos(lat2_rad)
        * np.sin(dlon / 2.0) ** 2
    )
    return radius * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def compute_idw_geometry(
    weather_grid: pd.DataFrame,
    group_metadata: pd.DataFrame,
    *,
    source_model: str,
) -> IDWGeometry:
    grid_required = {"grid_id", "latitude", "longitude"}
    if not grid_required.issubset(weather_grid.columns):
        raise ValueError("weather grid geometry is incomplete")
    grid = (
        weather_grid.loc[:, ["grid_id", "latitude", "longitude"]]
        .drop_duplicates()
        .sort_values("grid_id")
    )
    if grid["grid_id"].duplicated().any():
        raise ValueError("grid ID maps to multiple coordinates")
    group_required = {"target", "latitude", "longitude"}
    if not group_required.issubset(group_metadata.columns):
        raise ValueError("group geometry is incomplete")
    rows: list[pd.DataFrame] = []
    for group in group_metadata.sort_values("target").itertuples(index=False):
        distances = _haversine_km(
            grid["latitude"].to_numpy(dtype=float),
            grid["longitude"].to_numpy(dtype=float),
            float(group.latitude),
            float(group.longitude),
        )
        raw_weight = 1.0 / (distances + 0.05)
        weights = raw_weight / raw_weight.sum()
        part = grid.copy()
        part.insert(0, "source_model", source_model)
        part.insert(1, "target", str(group.target))
        part["distance_km"] = distances
        part["weight"] = weights
        rows.append(part)
    table = (
        pd.concat(rows, ignore_index=True)
        .sort_values(["source_model", "target", "grid_id"])
        .reset_index(drop=True)
    )
    records = table.to_dict("records")
    geometry_hash = hashlib.sha256(canonical_json_bytes(records)).hexdigest()
    return IDWGeometry(table, geometry_hash)


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def audit_source_availability(weather: pd.DataFrame) -> dict[str, object]:
    required = {"forecast_kst_dtm", "data_available_kst_dtm"}
    missing = sorted(required - set(weather.columns))
    if missing:
        raise AvailabilityError(f"weather availability columns missing: {missing}")
    forecast = _kst(weather["forecast_kst_dtm"])
    available = _kst(weather["data_available_kst_dtm"])
    future_count = int((available > forecast).sum())
    if future_count:
        raise AvailabilityError(
            f"source availability is after forecast time: {future_count}"
        )
    operational_day = (forecast - pd.Timedelta(hours=1)).dt.normalize()
    cutoff = operational_day - pd.Timedelta(days=1) + pd.Timedelta(hours=14)
    post_cutoff = int((available > cutoff).sum())
    if post_cutoff:
        raise AvailabilityError(
            f"source availability is after operational cutoff: {post_cutoff}"
        )
    return {
        "row_count": int(len(weather)),
        "source_after_forecast_count": future_count,
        "source_after_cutoff_count": post_cutoff,
        "availability_policy": "PREVIOUS_OPERATIONAL_DAY_1400_KST",
        "status": "PASS",
    }


def load_group_metadata(
    info_path: Path,
    capacities: Mapping[str, float],
) -> pd.DataFrame:
    raw = pd.read_excel(info_path, header=None)
    header_rows = raw.index[raw.eq("단계").any(axis=1)]
    if len(header_rows) != 1:
        raise ValueError("could not locate unique turbine metadata header")
    header = int(header_rows[0])
    frame = raw.iloc[header + 1 :].copy()
    frame.columns = raw.iloc[header].tolist()
    frame = frame.dropna(how="all")
    frame = frame.loc[frame["호기"].notna()].copy()
    frame["KPX그룹"] = frame["KPX그룹"].ffill()
    frame["target"] = frame["KPX그룹"].astype(int).map(
        lambda value: f"kpx_group_{value}"
    )
    coordinate = re.compile(
        r"(?P<lat_d>\d+)°(?P<lat_m>\d+)'(?P<lat_s>[\d.]+)\"(?P<lat_h>[NS])\s+"
        r"(?P<lon_d>\d+)°(?P<lon_m>\d+)'(?P<lon_s>[\d.]+)\"(?P<lon_h>[EW])"
    )

    def decimal(value: object) -> tuple[float, float]:
        match = coordinate.search(str(value))
        if match is None:
            raise ValueError(f"invalid turbine coordinate: {value}")

        def axis(
            degrees: str,
            minutes: str,
            seconds: str,
            hemisphere: str,
        ) -> float:
            number = (
                float(degrees)
                + float(minutes) / 60.0
                + float(seconds) / 3600.0
            )
            return -number if hemisphere in {"S", "W"} else number

        return (
            axis(
                match["lat_d"],
                match["lat_m"],
                match["lat_s"],
                match["lat_h"],
            ),
            axis(
                match["lon_d"],
                match["lon_m"],
                match["lon_s"],
                match["lon_h"],
            ),
        )

    parsed = frame["좌표(Google)"].map(decimal)
    frame["latitude"] = [value[0] for value in parsed]
    frame["longitude"] = [value[1] for value in parsed]
    groups = (
        frame.groupby("target", sort=True)[["latitude", "longitude"]]
        .mean()
        .reset_index()
    )
    groups["capacity"] = groups["target"].map(capacities)
    if groups["capacity"].isna().any():
        raise ValueError("capacity contract does not cover turbine groups")
    return groups


GFS_RAW_COLUMNS = (
    "heightAboveGround_10_10u",
    "heightAboveGround_10_10v",
    "surface_0_gust",
    "heightAboveGround_2_2t",
    "heightAboveGround_2_2d",
    "heightAboveGround_2_2r",
    "surface_0_sp",
    "atmosphere_0_tcc",
    "surface_0_dswrf",
    "surface_0_prate",
)
LDAPS_RAW_COLUMNS = (
    "heightAboveGround_10_10u",
    "heightAboveGround_10_10v",
    "heightAboveGround_50_50MUmax",
    "heightAboveGround_50_50MVmax",
    "heightAboveGround_50_50MUmin",
    "heightAboveGround_50_50MVmin",
    "heightAboveGround_2_t",
    "heightAboveGround_2_dpt",
    "heightAboveGround_2_r",
    "surface_0_sp",
    "etc_0_blh",
    "surface_0_NDNSW",
    "etc_0_VLCDC",
)


def required_raw_columns(source_model: str) -> tuple[str, ...]:
    weather = GFS_RAW_COLUMNS if source_model == "GFS" else LDAPS_RAW_COLUMNS
    return (
        "forecast_kst_dtm",
        "data_available_kst_dtm",
        "grid_id",
        "latitude",
        "longitude",
        *weather,
    )


def _weighted_source(
    weather: pd.DataFrame,
    geometry: IDWGeometry,
    *,
    source_model: str,
) -> pd.DataFrame:
    value_columns = (
        GFS_RAW_COLUMNS if source_model == "GFS" else LDAPS_RAW_COLUMNS
    )
    missing = sorted(
        set(required_raw_columns(source_model)) - set(weather.columns)
    )
    if missing:
        raise ValueError(f"{source_model} raw source missing columns: {missing}")
    working = weather.copy()
    working["forecast_kst_dtm"] = _kst(working["forecast_kst_dtm"])
    if working.duplicated(["forecast_kst_dtm", "grid_id"]).any():
        raise ValueError(f"{source_model} duplicate forecast/grid key")
    outputs: list[pd.DataFrame] = []
    for target in TARGETS:
        weights = geometry.weights.loc[
            geometry.weights["target"].eq(target),
            ["grid_id", "weight"],
        ]
        part = working.loc[
            :,
            ["forecast_kst_dtm", "grid_id", *value_columns],
        ].merge(weights, on="grid_id", how="inner", validate="many_to_one")
        index = pd.Index(
            sorted(part["forecast_kst_dtm"].unique()),
            name="forecast_kst_dtm",
        )
        result = pd.DataFrame(index=index)
        weight = part["weight"].astype(float)
        for column in value_columns:
            value = pd.to_numeric(part[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            valid = value.notna()
            numerator = (value * weight).where(valid).groupby(
                part["forecast_kst_dtm"],
                sort=True,
            ).sum(min_count=1)
            denominator = weight.where(valid).groupby(
                part["forecast_kst_dtm"],
                sort=True,
            ).sum(min_count=1)
            result[column] = numerator.reindex(index) / denominator.reindex(
                index
            ).replace(0.0, np.nan)
        result = result.reset_index()
        result.insert(1, "target", target)
        outputs.append(result)
    return pd.concat(outputs, ignore_index=True)


def _direction_components(
    u: pd.Series,
    v: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    speed = np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)
    safe = speed.where(speed > 1e-12)
    return speed, -u.astype(float) / safe, -v.astype(float) / safe


def assemble_semantic_source(
    gfs: pd.DataFrame,
    ldaps: pd.DataFrame,
    group_metadata: pd.DataFrame,
    config: G3AdapterConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    gfs_audit = audit_source_availability(gfs)
    ldaps_audit = audit_source_availability(ldaps)
    gfs_geometry = compute_idw_geometry(
        gfs,
        group_metadata,
        source_model="GFS",
    )
    ldaps_geometry = compute_idw_geometry(
        ldaps,
        group_metadata,
        source_model="LDAPS",
    )
    gfs_group = _weighted_source(gfs, gfs_geometry, source_model="GFS")
    ldaps_group = _weighted_source(
        ldaps,
        ldaps_geometry,
        source_model="LDAPS",
    )
    merged = gfs_group.merge(
        ldaps_group,
        on=["forecast_kst_dtm", "target"],
        how="outer",
        suffixes=("_gfs", "_ldaps"),
        validate="one_to_one",
    )
    if merged.loc[:, ["forecast_kst_dtm", "target"]].duplicated().any():
        raise ValueError("semantic source has duplicate forecast/group key")
    gfs_u = merged["heightAboveGround_10_10u_gfs"]
    gfs_v = merged["heightAboveGround_10_10v_gfs"]
    ldaps_u = merged["heightAboveGround_10_10u_ldaps"]
    ldaps_v = merged["heightAboveGround_10_10v_ldaps"]
    gfs_speed, gfs_sin, gfs_cos = _direction_components(gfs_u, gfs_v)
    ldaps_speed, ldaps_sin, ldaps_cos = _direction_components(
        ldaps_u, ldaps_v
    )
    values = pd.DataFrame(
        {
            "forecast_kst_dtm": merged["forecast_kst_dtm"],
            "target": merged["target"],
            "gfs_wind_speed_10m": gfs_speed,
            "gfs_wind_direction_10m_sin": gfs_sin,
            "gfs_wind_direction_10m_cos": gfs_cos,
            "gfs_gust_surface": merged["surface_0_gust"],
            "gfs_temperature_2m": merged["heightAboveGround_2_2t"],
            "gfs_dewpoint_2m": merged["heightAboveGround_2_2d"],
            "gfs_relative_humidity_2m": merged["heightAboveGround_2_2r"],
            "gfs_surface_pressure": merged["surface_0_sp_gfs"],
            "gfs_total_cloud_cover": merged["atmosphere_0_tcc"],
            "gfs_downward_shortwave": merged["surface_0_dswrf"],
            "gfs_precipitation_rate": merged["surface_0_prate"],
            "ldaps_wind_speed_10m": ldaps_speed,
            "ldaps_wind_direction_10m_sin": ldaps_sin,
            "ldaps_wind_direction_10m_cos": ldaps_cos,
            "ldaps_wind_speed_50m_max": np.sqrt(
                merged["heightAboveGround_50_50MUmax"] ** 2
                + merged["heightAboveGround_50_50MVmax"] ** 2
            ),
            "ldaps_wind_speed_50m_min": np.sqrt(
                merged["heightAboveGround_50_50MUmin"] ** 2
                + merged["heightAboveGround_50_50MVmin"] ** 2
            ),
            "ldaps_temperature_2m": merged["heightAboveGround_2_t"],
            "ldaps_dewpoint_2m": merged["heightAboveGround_2_dpt"],
            "ldaps_relative_humidity_2m": merged["heightAboveGround_2_r"],
            "ldaps_surface_pressure": merged["surface_0_sp_ldaps"],
            "ldaps_boundary_layer_height": merged["etc_0_blh"],
            "ldaps_downward_shortwave": merged["surface_0_NDNSW"],
            "ldaps_total_cloud_cover": merged["etc_0_VLCDC"],
            "wind_speed_10m_difference": gfs_speed - ldaps_speed,
            "wind_vector_10m_distance": np.sqrt(
                (gfs_u - ldaps_u) ** 2 + (gfs_v - ldaps_v) ** 2
            ),
            "temperature_2m_difference": (
                merged["heightAboveGround_2_2t"]
                - merged["heightAboveGround_2_t"]
            ),
            "surface_pressure_difference": (
                merged["surface_0_sp_gfs"] - merged["surface_0_sp_ldaps"]
            ),
        }
    )
    timestamp = _kst(values["forecast_kst_dtm"])
    hour_angle = 2.0 * np.pi * timestamp.dt.hour / 24.0
    day_angle = 2.0 * np.pi * timestamp.dt.dayofyear / 365.25
    month_angle = 2.0 * np.pi * (timestamp.dt.month - 1) / 12.0
    values["hour_sin"] = np.sin(hour_angle)
    values["hour_cos"] = np.cos(hour_angle)
    values["dayofyear_sin"] = np.sin(day_angle)
    values["dayofyear_cos"] = np.cos(day_angle)
    values["month_sin"] = np.sin(month_angle)
    values["month_cos"] = np.cos(month_angle)
    static, static_manifest = build_group_static_features(group_metadata)
    values = values.merge(
        static.reset_index(),
        on="target",
        how="left",
        validate="many_to_one",
    )
    for column in config.weather_features:
        values[column] = pd.to_numeric(
            values[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)
        values[f"{column}_missing"] = values[column].isna().astype(float)
    feature_order = (
        *config.calendar_features,
        *config.weather_features,
        *config.static_features,
        *config.missing_indicator_features,
    )
    if len(feature_order) != config.source_input_dimension:
        raise ValueError("semantic source feature order is not 65 columns")
    finite_required = values.loc[
        :, [*config.calendar_features, *config.static_features]
    ].to_numpy(dtype=float)
    if not np.isfinite(finite_required).all():
        raise ValueError("calendar/static semantic source contains non-finite values")
    output = values.loc[
        :,
        ["forecast_kst_dtm", "target", *feature_order],
    ].sort_values(["target", "forecast_kst_dtm"], kind="mergesort")
    manifest = {
        "schema_version": config.input_schema_version,
        "feature_count": len(feature_order),
        "feature_order": list(feature_order),
        "gfs_availability": gfs_audit,
        "ldaps_availability": ldaps_audit,
        "gfs_geometry_hash": gfs_geometry.geometry_hash,
        "ldaps_geometry_hash": ldaps_geometry.geometry_hash,
        "static_manifest": static_manifest,
        "contains_labels": False,
    }
    return output.reset_index(drop=True), manifest

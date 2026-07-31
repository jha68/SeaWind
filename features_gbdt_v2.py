from __future__ import annotations

import re
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DATA_DIR = Path("open")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}
GROUP_ID = {"kpx_group_1": 1, "kpx_group_2": 2, "kpx_group_3": 3}

HIGH_DISAGREEMENT_MONTHS = {2, 3, 5, 12}
EXTREME_DISAGREEMENT_MONTHS = {1, 7}
HIGH_WIND_THRESHOLDS = [18, 20, 21, 22]
EPS = 1e-6

RAW_DROP_COLS = {
    "forecast_kst_dtm",
    "data_available_kst_dtm",
    "grid_id",
    "latitude",
    "longitude",
}
FORBIDDEN_FEATURE_PATTERNS = [
    "surface_0_lsm",
    "latitude",
    "longitude",
    "grid_id",
    "data_available_kst_dtm",
    "direction_degrees",
    "speed_check",
    "forecast_horizon_h_mean",
    "forecast_horizon_h_std",
    "forecast_horizon_h_min",
    "forecast_horizon_h_max",
    "forecast_horizon_h_p10",
    "forecast_horizon_h_p90",
]

GLOBAL_AGG_STATS = ["mean", "std", "min", "max", "p10", "p90"]
SPATIAL_VALUE_COLS = [
    "ws10",
    "ws50",
    "ws80",
    "ws100",
    "ws50_pow3",
    "ws80_pow3",
    "ws100_pow3",
    "wd50_sin",
    "wd50_cos",
    "wd80_sin",
    "wd80_cos",
    "wd100_sin",
    "wd100_cos",
    "shear_50_10",
    "shear_100_10",
    "shear_100_80",
    "shear_ratio_100_80",
    "wind_component_spread_50",
    "surface_0_gust",
    "gust_minus_ws100",
    "gust_ratio_ws100",
    "surface_0_sp",
    "meanSea_0_prmsl",
    "etc_0_blh",
    "air_density_proxy",
    "wind_power_density_proxy",
]


@dataclass(frozen=True)
class RawData:
    train_labels: pd.DataFrame
    sample_submission: pd.DataFrame
    gfs_train: pd.DataFrame
    ldaps_train: pd.DataFrame
    gfs_test: pd.DataFrame
    ldaps_test: pd.DataFrame
    turbine_info: pd.DataFrame


@dataclass(frozen=True)
class BaseFeatureFrames:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    train_spatial: dict[str, pd.DataFrame]
    test_spatial: dict[str, pd.DataFrame]
    spatial_metadata: pd.DataFrame


@dataclass(frozen=True)
class FeatureBundle:
    base: BaseFeatureFrames
    x_train: dict[str, pd.DataFrame]
    x_test: dict[str, pd.DataFrame]
    feature_columns: dict[str, list[str]]
    audit: dict[str, Any]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def read_train_keys(path: Path) -> pd.DataFrame:
    """Read only inference-time train row keys, never target values."""

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=lambda column: str(column).lstrip("\ufeff") == "kst_dtm",
    ).rename(columns={"kst_dtm": "forecast_kst_dtm"})
    if list(frame.columns) != ["forecast_kst_dtm"]:
        raise ValueError("train label file lacks an unambiguous kst_dtm key")
    frame["forecast_kst_dtm"] = pd.to_datetime(
        frame["forecast_kst_dtm"], errors="raise"
    )
    for target in TARGET_COLS:
        frame[target] = np.nan
    return frame


def load_turbine_info(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)
    header_idx = raw.index[raw.eq("단계").any(axis=1)]
    if len(header_idx) == 0:
        raise ValueError(f"Could not locate turbine info header in {path}")

    header_row = int(header_idx[0])
    columns = raw.iloc[header_row].tolist()
    frame = raw.iloc[header_row + 1 :].copy()
    frame.columns = columns
    frame = frame.dropna(how="all")
    frame = frame.loc[frame["호기"].notna()].copy()
    frame["KPX그룹"] = frame["KPX그룹"].ffill()
    frame["그룹설비용량(MW)"] = frame["그룹설비용량(MW)"].ffill()
    frame["target"] = frame["KPX그룹"].astype(int).map(lambda value: f"kpx_group_{value}")
    coords = frame["좌표(Google)"].map(parse_google_coordinate)
    frame["turbine_latitude"] = [lat for lat, _ in coords]
    frame["turbine_longitude"] = [lon for _, lon in coords]
    return frame.reset_index(drop=True)


def parse_google_coordinate(value: str) -> tuple[float, float]:
    pattern = re.compile(
        r"(?P<lat_d>\d+)°(?P<lat_m>\d+)'(?P<lat_s>[\d.]+)\"(?P<lat_h>[NS])\s+"
        r"(?P<lon_d>\d+)°(?P<lon_m>\d+)'(?P<lon_s>[\d.]+)\"(?P<lon_h>[EW])"
    )
    match = pattern.search(str(value))
    if not match:
        raise ValueError(f"Invalid coordinate: {value}")

    def dms_to_decimal(degrees: str, minutes: str, seconds: str, hemisphere: str) -> float:
        number = float(degrees) + float(minutes) / 60.0 + float(seconds) / 3600.0
        if hemisphere in {"S", "W"}:
            number *= -1
        return number

    lat = dms_to_decimal(match["lat_d"], match["lat_m"], match["lat_s"], match["lat_h"])
    lon = dms_to_decimal(match["lon_d"], match["lon_m"], match["lon_s"], match["lon_h"])
    return lat, lon


def load_raw_data(
    data_dir: Path = DATA_DIR,
    *,
    train_key_only: bool = False,
) -> RawData:
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    if train_key_only:
        train_labels = read_train_keys(train_dir / "train_labels.csv")
    else:
        train_labels = read_csv(train_dir / "train_labels.csv").rename(columns={"kst_dtm": "forecast_kst_dtm"})
        train_labels["forecast_kst_dtm"] = pd.to_datetime(train_labels["forecast_kst_dtm"])
    sample_submission = read_csv(data_dir / "sample_submission.csv")
    sample_submission["forecast_kst_dtm"] = pd.to_datetime(sample_submission["forecast_kst_dtm"])
    return RawData(
        train_labels=train_labels,
        sample_submission=sample_submission,
        gfs_train=read_csv(train_dir / "gfs_train.csv"),
        ldaps_train=read_csv(train_dir / "ldaps_train.csv"),
        gfs_test=read_csv(test_dir / "gfs_test.csv"),
        ldaps_test=read_csv(test_dir / "ldaps_test.csv"),
        turbine_info=load_turbine_info(data_dir / "info.xlsx"),
    )


def vector_speed(u: pd.Series, v: pd.Series) -> pd.Series:
    return np.sqrt(u.astype(float) ** 2 + v.astype(float) ** 2)


def wind_from_direction_degrees(u: pd.Series, v: pd.Series) -> pd.Series:
    return (np.degrees(np.arctan2(-u.astype(float), -v.astype(float))) + 360) % 360


def angle_diff_degrees(a: pd.Series, b: pd.Series) -> pd.Series:
    return np.abs(((a.astype(float) - b.astype(float) + 180) % 360) - 180)


def add_direction_features(out: pd.DataFrame, u_col: str, v_col: str, prefix: str) -> None:
    direction = wind_from_direction_degrees(out[u_col], out[v_col])
    radians = np.deg2rad(direction)
    sector_w = direction.between(247.5, 292.5, inclusive="left")
    sector_sw = direction.between(202.5, 247.5, inclusive="left")
    sector_nw = direction.between(292.5, 337.5, inclusive="left")
    out[f"{prefix}_sin"] = np.sin(radians)
    out[f"{prefix}_cos"] = np.cos(radians)
    out[f"{prefix}_sector_W"] = sector_w.astype(float)
    out[f"{prefix}_sector_SW"] = sector_sw.astype(float)
    out[f"{prefix}_sector_NW"] = sector_nw.astype(float)
    out[f"{prefix}_is_favorable_wind_dir"] = (sector_w | sector_sw | sector_nw).astype(float)


def add_high_wind_columns(out: pd.DataFrame, col: str) -> None:
    values = out[col].astype(float)
    for threshold in HIGH_WIND_THRESHOLDS:
        flag_col = f"{col}_high_wind_flag_{threshold}"
        excess_col = f"{col}_high_wind_excess_{threshold}"
        out[flag_col] = np.where(values.isna(), np.nan, (values >= threshold).astype(float))
        out[excess_col] = np.where(values.isna(), np.nan, np.maximum(values - threshold, 0.0))


def interpolate_weather_by_grid(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["forecast_kst_dtm"] = pd.to_datetime(out["forecast_kst_dtm"])
    out = out.sort_values(["grid_id", "forecast_kst_dtm"]).reset_index(drop=True)
    numeric_cols = [
        col
        for col in out.columns
        if pd.api.types.is_numeric_dtype(out[col]) and col not in {"grid_id", "latitude", "longitude"}
    ]
    if not numeric_cols:
        return out

    parts = []
    for _, part in out.groupby("grid_id", sort=False):
        part = part.copy()
        part = part.set_index("forecast_kst_dtm")
        part[numeric_cols] = part[numeric_cols].ffill()
        parts.append(part.reset_index())
    return pd.concat(parts, ignore_index=True).sort_values(["forecast_kst_dtm", "grid_id"]).reset_index(drop=True)


def add_weather_derived_features(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()
    out["forecast_kst_dtm"] = pd.to_datetime(out["forecast_kst_dtm"])
    out["data_available_kst_dtm"] = pd.to_datetime(out["data_available_kst_dtm"])
    out["forecast_horizon_h"] = (
        out["forecast_kst_dtm"] - out["data_available_kst_dtm"]
    ).dt.total_seconds() / 3600.0

    if {"heightAboveGround_10_10u", "heightAboveGround_10_10v"}.issubset(out.columns):
        out["ws10"] = vector_speed(out["heightAboveGround_10_10u"], out["heightAboveGround_10_10v"])
        out["ws10_pow2"] = out["ws10"] ** 2
        out["ws10_pow3"] = np.clip(out["ws10"], 0, 25) ** 3
        add_direction_features(out, "heightAboveGround_10_10u", "heightAboveGround_10_10v", "wd10")
        add_high_wind_columns(out, "ws10")

    if source == "ldaps":
        u_cols = {"heightAboveGround_50_50MUmax", "heightAboveGround_50_50MUmin"}
        v_cols = {"heightAboveGround_50_50MVmax", "heightAboveGround_50_50MVmin"}
        if u_cols.issubset(out.columns) and v_cols.issubset(out.columns):
            out["u50_mid"] = (
                out["heightAboveGround_50_50MUmax"].astype(float)
                + out["heightAboveGround_50_50MUmin"].astype(float)
            ) / 2.0
            out["v50_mid"] = (
                out["heightAboveGround_50_50MVmax"].astype(float)
                + out["heightAboveGround_50_50MVmin"].astype(float)
            ) / 2.0
            out["u50_range"] = (
                out["heightAboveGround_50_50MUmax"].astype(float)
                - out["heightAboveGround_50_50MUmin"].astype(float)
            )
            out["v50_range"] = (
                out["heightAboveGround_50_50MVmax"].astype(float)
                - out["heightAboveGround_50_50MVmin"].astype(float)
            )
            out["ws50"] = vector_speed(out["u50_mid"], out["v50_mid"])
            out["ws50_pow2"] = out["ws50"] ** 2
            out["ws50_pow3"] = np.clip(out["ws50"], 0, 25) ** 3
            out["wind_component_spread_50"] = vector_speed(out["u50_range"], out["v50_range"])
            add_direction_features(out, "u50_mid", "v50_mid", "wd50")
            add_high_wind_columns(out, "ws50")
            if "ws10" in out.columns:
                out["shear_50_10"] = out["ws50"] - out["ws10"]

        if {"surface_0_sp", "heightAboveGround_2_t"}.issubset(out.columns):
            out["air_density_proxy"] = out["surface_0_sp"].astype(float) / (
                out["heightAboveGround_2_t"].astype(float) + EPS
            )
            if "ws50" in out.columns:
                out["wind_power_density_proxy"] = out["air_density_proxy"] * out["ws50"] ** 3

    if source == "gfs":
        if {"heightAboveGround_80_u", "heightAboveGround_80_v"}.issubset(out.columns):
            out["ws80"] = vector_speed(out["heightAboveGround_80_u"], out["heightAboveGround_80_v"])
            out["ws80_pow2"] = out["ws80"] ** 2
            out["ws80_pow3"] = np.clip(out["ws80"], 0, 25) ** 3
            add_direction_features(out, "heightAboveGround_80_u", "heightAboveGround_80_v", "wd80")
            add_high_wind_columns(out, "ws80")

        if {"heightAboveGround_100_100u", "heightAboveGround_100_100v"}.issubset(out.columns):
            out["ws100"] = vector_speed(out["heightAboveGround_100_100u"], out["heightAboveGround_100_100v"])
            out["ws100_pow2"] = out["ws100"] ** 2
            out["ws100_pow3"] = np.clip(out["ws100"], 0, 25) ** 3
            add_direction_features(out, "heightAboveGround_100_100u", "heightAboveGround_100_100v", "wd100")
            add_high_wind_columns(out, "ws100")
            if "ws10" in out.columns:
                out["shear_100_10"] = out["ws100"] - out["ws10"]
            if "ws80" in out.columns:
                out["shear_100_80"] = out["ws100"] - out["ws80"]
                out["shear_ratio_100_80"] = out["ws100"] / (out["ws80"] + EPS)
            if "surface_0_gust" in out.columns:
                out["gust_minus_ws100"] = out["surface_0_gust"].astype(float) - out["ws100"]
                out["gust_ratio_ws100"] = out["surface_0_gust"].astype(float) / (out["ws100"] + EPS)

        if "surface_0_gust" in out.columns:
            add_high_wind_columns(out, "surface_0_gust")

        if {"surface_0_sp", "heightAboveGround_2_2t"}.issubset(out.columns):
            out["air_density_proxy"] = out["surface_0_sp"].astype(float) / (
                out["heightAboveGround_2_2t"].astype(float) + EPS
            )
            if "ws100" in out.columns:
                out["wind_power_density_proxy"] = out["air_density_proxy"] * out["ws100"] ** 3

    return out


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if col in RAW_DROP_COLS:
            continue
        if col == "forecast_horizon_h":
            continue
        if col == "surface_0_lsm":
            continue
        if col == "surface_0_h":
            continue
        if "direction_degrees" in col or "speed_check" in col:
            continue
        if "_high_wind_flag_" in col or "_high_wind_excess_" in col:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def flatten_agg_columns(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    columns = []
    for col in frame.columns:
        if isinstance(col, tuple):
            if col[0] == "forecast_kst_dtm":
                columns.append("forecast_kst_dtm")
            else:
                columns.append(f"{prefix}_{col[0]}_{col[1]}")
        else:
            columns.append(col)
    frame.columns = columns
    return frame


def aggregate_numeric_global(weather: pd.DataFrame, prefix: str) -> pd.DataFrame:
    value_cols = numeric_feature_columns(weather)
    if not value_cols:
        return pd.DataFrame({"forecast_kst_dtm": sorted(weather["forecast_kst_dtm"].unique())})
    grouped = weather.groupby("forecast_kst_dtm", sort=True)[value_cols]
    core = grouped.agg(["mean", "std", "min", "max"])
    quant = grouped.quantile([0.10, 0.90]).unstack(level=-1)
    quant.columns = pd.MultiIndex.from_tuples(
        [(col, "p10" if abs(float(q) - 0.10) < 1e-9 else "p90") for col, q in quant.columns]
    )
    agg = pd.concat([core, quant], axis=1).sort_index(axis=1).copy()
    return flatten_agg_columns(agg.reset_index(), prefix)


def aggregate_high_wind(weather: pd.DataFrame, prefix: str) -> pd.DataFrame:
    grouped = weather.groupby("forecast_kst_dtm", sort=True)
    frames = []
    flag_cols = [col for col in weather.columns if "_high_wind_flag_" in col]
    for flag_col in flag_cols:
        base = flag_col.replace("_high_wind_flag_", "_high_wind_excess_")
        threshold = flag_col.rsplit("_", 1)[-1]
        stem = flag_col[: -len(f"_high_wind_flag_{threshold}")]
        excess_col = f"{stem}_high_wind_excess_{threshold}"
        if excess_col not in weather.columns:
            continue
        stats = grouped.agg(
            **{
                f"{prefix}_{stem}_high_wind_ratio_{threshold}": (flag_col, "mean"),
                f"{prefix}_{stem}_high_wind_any_{threshold}": (flag_col, "max"),
                f"{prefix}_{stem}_high_wind_excess_max_{threshold}": (excess_col, "max"),
            }
        )
        conditional_sum = grouped[excess_col].sum(min_count=1)
        flag_sum = grouped[flag_col].sum(min_count=1)
        conditional_mean = conditional_sum / flag_sum.replace(0, np.nan)
        stats[f"{prefix}_{stem}_high_wind_conditional_excess_mean_{threshold}"] = conditional_mean
        stats[f"{prefix}_{stem}_cutout_risk_score_{threshold}"] = (
            stats[f"{prefix}_{stem}_high_wind_ratio_{threshold}"] * conditional_mean
        )
        frames.append(stats)
    if not frames:
        return pd.DataFrame({"forecast_kst_dtm": sorted(weather["forecast_kst_dtm"].unique())})
    return pd.concat(frames, axis=1).reset_index()


def aggregate_forecast_horizon(weather: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if "forecast_horizon_h" not in weather.columns:
        return pd.DataFrame({"forecast_kst_dtm": sorted(weather["forecast_kst_dtm"].unique())})
    horizon = (
        weather.groupby("forecast_kst_dtm", sort=True)["forecast_horizon_h"]
        .mean()
        .rename(f"{prefix}_forecast_horizon_h")
        .reset_index()
    )
    return horizon


def prepare_weather(df: pd.DataFrame, source: str, interpolate: bool = False) -> pd.DataFrame:
    weather = interpolate_weather_by_grid(df) if interpolate else df.copy()
    return add_weather_derived_features(weather, source)


def aggregate_weather_global_from_prepared(weather: pd.DataFrame, prefix: str) -> pd.DataFrame:
    global_features = aggregate_numeric_global(weather, prefix)
    high_wind = aggregate_high_wind(weather, prefix)
    horizon = aggregate_forecast_horizon(weather, prefix)
    return (
        global_features.merge(high_wind, on="forecast_kst_dtm", how="left")
        .merge(horizon, on="forecast_kst_dtm", how="left")
    )


def aggregate_weather_global(df: pd.DataFrame, source: str, prefix: str, interpolate: bool = False) -> pd.DataFrame:
    return aggregate_weather_global_from_prepared(prepare_weather(df, source, interpolate=interpolate), prefix)


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    earth_radius_km = 6371.0
    lat1_rad = np.deg2rad(lat1.astype(float))
    lon1_rad = np.deg2rad(lon1.astype(float))
    lat2_rad = np.deg2rad(lat2)
    lon2_rad = np.deg2rad(lon2)
    dlat = lat1_rad - lat2_rad
    dlon = lon1_rad - lon2_rad
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    return earth_radius_km * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def grid_distance_table(weather: pd.DataFrame, source: str, turbine_info: pd.DataFrame) -> pd.DataFrame:
    grid = weather[["grid_id", "latitude", "longitude"]].drop_duplicates("grid_id").copy()
    rows = []
    for target in TARGET_COLS:
        turbines = turbine_info[turbine_info["target"].eq(target)]
        centroid_lat = float(turbines["turbine_latitude"].mean())
        centroid_lon = float(turbines["turbine_longitude"].mean())
        distances = haversine_km(
            grid["latitude"].to_numpy(dtype=float),
            grid["longitude"].to_numpy(dtype=float),
            centroid_lat,
            centroid_lon,
        )
        tmp = grid.copy()
        tmp["target"] = target
        tmp["source"] = source
        tmp["distance_km"] = distances
        tmp["rank"] = tmp["distance_km"].rank(method="first").astype(int)
        rows.append(tmp)
    return pd.concat(rows, ignore_index=True).sort_values(["target", "source", "rank"]).reset_index(drop=True)


def spatial_value_columns(weather: pd.DataFrame) -> list[str]:
    return [col for col in SPATIAL_VALUE_COLS if col in weather.columns and pd.api.types.is_numeric_dtype(weather[col])]


def weighted_group_average(part: pd.DataFrame, cols: list[str], weight_col: str) -> pd.DataFrame:
    index = pd.Index(sorted(part["forecast_kst_dtm"].unique()), name="forecast_kst_dtm")
    result = pd.DataFrame(index=index)
    weights = part[weight_col].astype(float)
    for col in cols:
        values = part[col].astype(float)
        valid = values.notna() & weights.notna()
        weighted_values = values.where(valid) * weights.where(valid)
        numerator = weighted_values.groupby(part["forecast_kst_dtm"], sort=True).sum(min_count=1)
        denominator = weights.where(valid).groupby(part["forecast_kst_dtm"], sort=True).sum(min_count=1)
        result[col] = numerator.reindex(index) / denominator.reindex(index).replace(0, np.nan)
    return result


def aggregate_weather_spatial_from_prepared(
    weather: pd.DataFrame,
    source: str,
    prefix: str,
    target: str,
    turbine_info: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    distances = grid_distance_table(weather, source, turbine_info)
    target_dist = distances[distances["target"].eq(target)].sort_values("rank")
    cols = spatial_value_columns(weather)
    if not cols:
        return pd.DataFrame({"forecast_kst_dtm": sorted(weather["forecast_kst_dtm"].unique())}), {}

    nearest_ids = target_dist["grid_id"].astype(int).tolist()
    all_grid = weather[weather["grid_id"].isin(nearest_ids)].merge(
        target_dist[["grid_id", "distance_km", "rank"]], on="grid_id", how="left"
    )
    weights = 1.0 / (all_grid["distance_km"].astype(float) + 0.05)

    all_grid["_distance_weight"] = weights
    dw = weighted_group_average(all_grid, cols, "_distance_weight")
    dw.columns = [f"{prefix}_local_{col}_dw" for col in dw.columns]
    out = dw.reset_index()

    for n in [1, 3, 4]:
        selected = nearest_ids[: min(n, len(nearest_ids))]
        part = weather[weather["grid_id"].isin(selected)]
        stats = part.groupby("forecast_kst_dtm", sort=True)[cols].agg(["mean", "std", "min", "max"])
        stats = flatten_agg_columns(stats.reset_index(), f"{prefix}_local_nearest{n}")
        out = out.merge(stats, on="forecast_kst_dtm", how="left")

    pivot_cols = [col for col in cols if col.startswith(("ws", "shear", "surface_0_gust", "gust_"))][:12]
    top_pivot_ids = nearest_ids[: min(4, len(nearest_ids))]
    for col in pivot_cols:
        part = weather[weather["grid_id"].isin(top_pivot_ids)]
        pivot = part.pivot_table(index="forecast_kst_dtm", columns="grid_id", values=col, aggfunc="mean")
        pivot = pivot.rename(columns={grid: f"{prefix}_local_grid{int(grid)}_{col}" for grid in pivot.columns})
        out = out.merge(pivot.reset_index(), on="forecast_kst_dtm", how="left")

    for col in ["ws50", "ws80", "ws100", "surface_0_gust"]:
        nearest_col = f"{prefix}_local_grid{nearest_ids[0]}_{col}"
        if nearest_col in out.columns and col in weather.columns:
            source_mean = weather.groupby("forecast_kst_dtm", sort=True)[col].mean().rename("_global_mean")
            out = out.merge(source_mean.reset_index(), on="forecast_kst_dtm", how="left")
            out[f"{prefix}_local_grid{nearest_ids[0]}_minus_global_mean_{col}"] = (
                out[nearest_col] - out["_global_mean"]
            )
            out = out.drop(columns=["_global_mean"])

    metadata = {
        "target": target,
        "source": source,
        "nearest_grids": ",".join(str(value) for value in nearest_ids[:4]),
        "nearest_distances_km": ",".join(f"{value:.3f}" for value in target_dist["distance_km"].head(4)),
        "local_feature_count": int(len(out.columns) - 1),
    }
    return out, metadata


def aggregate_weather_spatial(
    df: pd.DataFrame,
    source: str,
    prefix: str,
    target: str,
    turbine_info: pd.DataFrame,
    interpolate: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    weather = prepare_weather(df, source, interpolate=interpolate)
    return aggregate_weather_spatial_from_prepared(weather, source, prefix, target, turbine_info)


def calendar_features(dt_series: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(dt_series)
    out = pd.DataFrame(index=dt.index)
    out["month"] = dt.dt.month
    out["day"] = dt.dt.day
    out["hour"] = dt.dt.hour
    out["dayofweek"] = dt.dt.dayofweek
    out["dayofyear"] = dt.dt.dayofyear
    out["season"] = ((out["month"] % 12) // 3 + 1).astype(int)
    out["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(int)
    out["is_winter"] = dt.dt.month.isin([12, 1, 2]).astype(int)
    out["is_jan_or_dec"] = dt.dt.month.isin([1, 12]).astype(int)
    out["is_daytime_10_19"] = dt.dt.hour.between(10, 19, inclusive="both").astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 366)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 366)
    return out


def add_disagreement_features(weather: pd.DataFrame) -> pd.DataFrame:
    out = weather.copy()
    dt = pd.to_datetime(out["forecast_kst_dtm"])
    month = dt.dt.month

    pairs = [
        ("gfs_ws100_mean", "ldaps_ws50_mean", "gfs_ldaps_ws"),
        ("gfs_ws100_p90", "ldaps_ws50_p90", "gfs_ldaps_ws_p90"),
        ("gfs_ws100_max", "ldaps_ws50_max", "gfs_ldaps_ws_max"),
    ]
    for left, right, name in pairs:
        if left in out.columns and right in out.columns:
            out[f"{name}_diff"] = out[left] - out[right]
            out[f"{name}_abs_diff"] = out[f"{name}_diff"].abs()
            out[f"{name}_ratio"] = out[left] / (out[right] + EPS)

    if {"gfs_heightAboveGround_100_100u_mean", "ldaps_u50_mid_mean"}.issubset(out.columns):
        out["gfs_ldaps_u_diff"] = out["gfs_heightAboveGround_100_100u_mean"] - out["ldaps_u50_mid_mean"]
    if {"gfs_heightAboveGround_100_100v_mean", "ldaps_v50_mid_mean"}.issubset(out.columns):
        out["gfs_ldaps_v_diff"] = out["gfs_heightAboveGround_100_100v_mean"] - out["ldaps_v50_mid_mean"]
    if {"gfs_ldaps_u_diff", "gfs_ldaps_v_diff"}.issubset(out.columns):
        out["gfs_ldaps_vector_diff"] = vector_speed(out["gfs_ldaps_u_diff"], out["gfs_ldaps_v_diff"])

    if {"gfs_wd100_sin_mean", "gfs_wd100_cos_mean", "ldaps_wd50_sin_mean", "ldaps_wd50_cos_mean"}.issubset(
        out.columns
    ):
        gfs_direction = (np.degrees(np.arctan2(out["gfs_wd100_sin_mean"], out["gfs_wd100_cos_mean"])) + 360) % 360
        ldaps_direction = (
            np.degrees(np.arctan2(out["ldaps_wd50_sin_mean"], out["ldaps_wd50_cos_mean"])) + 360
        ) % 360
        out["gfs_ldaps_direction_diff"] = angle_diff_degrees(gfs_direction, ldaps_direction)

    components = []
    for col in ["gfs_ldaps_ws_abs_diff", "gfs_ldaps_vector_diff"]:
        if col in out.columns:
            components.append(out[col])
    if "gfs_ldaps_direction_diff" in out.columns and {"gfs_ws100_mean", "ldaps_ws50_mean"}.issubset(out.columns):
        mean_speed = (out["gfs_ws100_mean"] + out["ldaps_ws50_mean"]) / 2.0
        components.append((out["gfs_ldaps_direction_diff"] / 180.0) * mean_speed)
    if components:
        out["forecast_disagreement_index"] = sum(components)
        out["is_high_disagreement_month"] = month.isin(HIGH_DISAGREEMENT_MONTHS).astype(int)
        out["is_extreme_disagreement_month"] = month.isin(EXTREME_DISAGREEMENT_MONTHS).astype(int)
        out["is_any_disagreement_month"] = (
            out["is_high_disagreement_month"] | out["is_extreme_disagreement_month"]
        ).astype(int)
        out["forecast_disagreement_index_weighted"] = out["forecast_disagreement_index"] * np.select(
            [month.isin(EXTREME_DISAGREEMENT_MONTHS), month.isin(HIGH_DISAGREEMENT_MONTHS)],
            [4.0, 2.0],
            default=1.0,
        )
        out["month_x_disagreement"] = month.astype(float) * out["forecast_disagreement_index"]
        out["high_month_x_disagreement"] = out["is_high_disagreement_month"] * out["forecast_disagreement_index"]
        out["extreme_month_x_disagreement"] = (
            out["is_extreme_disagreement_month"] * out["forecast_disagreement_index"]
        )

    return out


def add_low_cost_interaction_features(weather: pd.DataFrame) -> pd.DataFrame:
    out = weather.copy()
    dt = pd.to_datetime(out["forecast_kst_dtm"])
    daytime = dt.dt.hour.between(10, 19, inclusive="both").astype(float)

    for col in ["gfs_ws100_mean", "gfs_ws80_mean", "ldaps_ws50_mean", "forecast_disagreement_index"]:
        if col in out.columns:
            out[f"{col}_x_daytime_10_19"] = out[col].astype(float) * daytime

    interaction_pairs = [
        ("gfs_ws100_mean", "gfs_wd100_sector_W_mean", "gfs_ws100_mean_x_sector_W"),
        ("gfs_ws100_mean", "gfs_wd100_sector_SW_mean", "gfs_ws100_mean_x_sector_SW"),
        ("gfs_ws100_mean", "gfs_wd100_sin_mean", "gfs_ws100_mean_x_wd_sin"),
        ("gfs_ws100_mean", "gfs_wd100_cos_mean", "gfs_ws100_mean_x_wd_cos"),
        ("ldaps_ws50_mean", "ldaps_wd50_sector_W_mean", "ldaps_ws50_mean_x_sector_W"),
        ("ldaps_ws50_mean", "ldaps_wd50_sector_SW_mean", "ldaps_ws50_mean_x_sector_SW"),
        ("ldaps_ws50_mean", "ldaps_wd50_sin_mean", "ldaps_ws50_mean_x_wd_sin"),
        ("ldaps_ws50_mean", "ldaps_wd50_cos_mean", "ldaps_ws50_mean_x_wd_cos"),
    ]
    for left, right, name in interaction_pairs:
        if left in out.columns and right in out.columns:
            out[name] = out[left].astype(float) * out[right].astype(float)

    return out


def add_generic_aliases(weather: pd.DataFrame) -> pd.DataFrame:
    out = weather.copy()
    aliases = {
        "wind_dir_sin": "gfs_wd100_sin_mean",
        "wind_dir_cos": "gfs_wd100_cos_mean",
        "sector_W": "gfs_wd100_sector_W_mean",
        "sector_SW": "gfs_wd100_sector_SW_mean",
        "sector_NW": "gfs_wd100_sector_NW_mean",
        "is_favorable_wind_dir": "gfs_wd100_is_favorable_wind_dir_mean",
        "high_wind_grid_ratio_18": "gfs_ws100_high_wind_ratio_18",
        "high_wind_grid_ratio_20": "gfs_ws100_high_wind_ratio_20",
        "high_wind_grid_ratio_21": "gfs_ws100_high_wind_ratio_21",
        "high_wind_grid_ratio_22": "gfs_ws100_high_wind_ratio_22",
        "cutout_risk_score_18": "gfs_ws100_cutout_risk_score_18",
        "cutout_risk_score_21": "gfs_ws100_cutout_risk_score_21",
        "gust_high_flag_18": "gfs_surface_0_gust_high_wind_any_18",
    }
    for alias, source in aliases.items():
        if source in out.columns:
            out[alias] = out[source]
    return out


def build_weather_frames(raw: RawData, interpolate: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    ldaps_train = prepare_weather(raw.ldaps_train, "ldaps", interpolate=interpolate)
    gfs_train = prepare_weather(raw.gfs_train, "gfs", interpolate=interpolate)
    ldaps_test = prepare_weather(raw.ldaps_test, "ldaps", interpolate=interpolate)
    gfs_test = prepare_weather(raw.gfs_test, "gfs", interpolate=interpolate)

    train_weather = aggregate_weather_global_from_prepared(ldaps_train, "ldaps").merge(
        aggregate_weather_global_from_prepared(gfs_train, "gfs"),
        on="forecast_kst_dtm",
        how="inner",
    )
    test_weather = aggregate_weather_global_from_prepared(ldaps_test, "ldaps").merge(
        aggregate_weather_global_from_prepared(gfs_test, "gfs"),
        on="forecast_kst_dtm",
        how="inner",
    )
    train_weather = add_disagreement_features(train_weather)
    test_weather = add_disagreement_features(test_weather)
    train_weather = add_low_cost_interaction_features(train_weather)
    test_weather = add_low_cost_interaction_features(test_weather)
    return train_weather, test_weather


def build_base_frames(
    data_dir: Path = DATA_DIR,
    interpolate: bool = False,
    *,
    train_key_only: bool = False,
) -> BaseFeatureFrames:
    raw = load_raw_data(data_dir, train_key_only=train_key_only)
    ldaps_train = prepare_weather(raw.ldaps_train, "ldaps", interpolate=interpolate)
    gfs_train = prepare_weather(raw.gfs_train, "gfs", interpolate=interpolate)
    ldaps_test = prepare_weather(raw.ldaps_test, "ldaps", interpolate=interpolate)
    gfs_test = prepare_weather(raw.gfs_test, "gfs", interpolate=interpolate)

    train_weather = aggregate_weather_global_from_prepared(ldaps_train, "ldaps").merge(
        aggregate_weather_global_from_prepared(gfs_train, "gfs"), on="forecast_kst_dtm", how="inner"
    )
    test_weather = aggregate_weather_global_from_prepared(ldaps_test, "ldaps").merge(
        aggregate_weather_global_from_prepared(gfs_test, "gfs"), on="forecast_kst_dtm", how="inner"
    )
    train_weather = add_disagreement_features(train_weather)
    test_weather = add_disagreement_features(test_weather)
    train_weather = add_low_cost_interaction_features(train_weather)
    test_weather = add_low_cost_interaction_features(test_weather)

    train_df = raw.train_labels.merge(train_weather, on="forecast_kst_dtm", how="left")
    test_df = raw.sample_submission[["forecast_id", "forecast_kst_dtm"]].merge(
        test_weather, on="forecast_kst_dtm", how="left"
    )
    if train_df.drop(columns=["forecast_kst_dtm", *TARGET_COLS]).isna().all(axis=1).any():
        raise ValueError("Some training timestamps did not match v2 weather features.")
    if test_df.drop(columns=["forecast_id", "forecast_kst_dtm"]).isna().all(axis=1).any():
        raise ValueError("Some test timestamps did not match v2 weather features.")

    train_spatial: dict[str, pd.DataFrame] = {}
    test_spatial: dict[str, pd.DataFrame] = {}
    metadata_rows = []
    for target in TARGET_COLS:
        ldaps_train_spatial, ldaps_train_meta = aggregate_weather_spatial_from_prepared(
            ldaps_train, "ldaps", "ldaps", target, raw.turbine_info
        )
        gfs_train_spatial, gfs_train_meta = aggregate_weather_spatial_from_prepared(
            gfs_train, "gfs", "gfs", target, raw.turbine_info
        )
        train_spatial[target] = ldaps_train_spatial.merge(gfs_train_spatial, on="forecast_kst_dtm", how="left")

        ldaps_test_spatial, ldaps_test_meta = aggregate_weather_spatial_from_prepared(
            ldaps_test, "ldaps", "ldaps", target, raw.turbine_info
        )
        gfs_test_spatial, gfs_test_meta = aggregate_weather_spatial_from_prepared(
            gfs_test, "gfs", "gfs", target, raw.turbine_info
        )
        test_spatial[target] = ldaps_test_spatial.merge(gfs_test_spatial, on="forecast_kst_dtm", how="left")

        for meta in [ldaps_train_meta, gfs_train_meta]:
            if meta:
                metadata_rows.append(meta)

    return BaseFeatureFrames(
        train_df=train_df,
        test_df=test_df,
        train_spatial=train_spatial,
        test_spatial=test_spatial,
        spatial_metadata=pd.DataFrame(metadata_rows),
    )


def target_features(base: BaseFeatureFrames, target: str, is_test: bool) -> pd.DataFrame:
    source = base.test_df if is_test else base.train_df
    spatial = base.test_spatial[target] if is_test else base.train_spatial[target]
    frame = source.merge(spatial, on="forecast_kst_dtm", how="left")
    drop_cols = ["forecast_kst_dtm", *TARGET_COLS]
    if is_test:
        drop_cols = ["forecast_id", "forecast_kst_dtm", *TARGET_COLS]
    features = pd.concat(
        [
            calendar_features(frame["forecast_kst_dtm"]),
            frame.drop(columns=[col for col in drop_cols if col in frame.columns]),
        ],
        axis=1,
    )
    features = add_group_local_wind_features(features, target)
    return features.copy()


def wind_columns_for_prefix(frame: pd.DataFrame, prefix: str, wind_name: str) -> list[str]:
    tokens = (
        f"{prefix}_local_{wind_name}_dw",
        f"{prefix}_local_nearest1_{wind_name}_mean",
        f"{prefix}_local_nearest3_{wind_name}_mean",
        f"{prefix}_local_nearest4_{wind_name}_mean",
        f"{prefix}_local_grid",
    )
    return [
        col
        for col in frame.columns
        if any(col.startswith(token) for token in tokens)
        and col.endswith(wind_name)
        or col in {
            f"{prefix}_local_{wind_name}_dw",
            f"{prefix}_local_nearest1_{wind_name}_mean",
            f"{prefix}_local_nearest3_{wind_name}_mean",
            f"{prefix}_local_nearest4_{wind_name}_mean",
        }
    ]


def add_group_local_wind_features(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    out = frame.copy()
    group_id = TARGET_COLS.index(target) + 1
    group_prefix = f"g{group_id}"
    sources = {
        "gfs_ws100": wind_columns_for_prefix(out, "gfs", "ws100"),
        "gfs_ws80": wind_columns_for_prefix(out, "gfs", "ws80"),
        "ldaps_ws50": wind_columns_for_prefix(out, "ldaps", "ws50"),
    }

    low_thresholds = [3.0, 4.0, 5.0]
    high_thresholds = [18.0, 20.0, 21.0, 22.0]
    source_low_ratios: dict[float, list[pd.Series]] = {threshold: [] for threshold in low_thresholds}
    source_low_deficits: dict[float, list[pd.Series]] = {threshold: [] for threshold in low_thresholds}
    source_high_ratios: dict[float, list[pd.Series]] = {threshold: [] for threshold in high_thresholds}
    source_high_excess: dict[float, list[pd.Series]] = {threshold: [] for threshold in high_thresholds}

    for source_name, cols in sources.items():
        if not cols:
            continue
        values = out[cols].astype(float)
        valid_count = values.notna().sum(axis=1).replace(0, np.nan)
        for threshold in low_thresholds:
            below = values.lt(threshold).where(values.notna())
            ratio = below.sum(axis=1, min_count=1) / valid_count
            deficit = (threshold - values).clip(lower=0).sum(axis=1, min_count=1) / valid_count
            out[f"{group_prefix}_{source_name}_low_wind_grid_ratio_{int(threshold)}"] = ratio
            out[f"{group_prefix}_{source_name}_low_wind_deficit_{int(threshold)}"] = deficit
            source_low_ratios[threshold].append(ratio)
            source_low_deficits[threshold].append(deficit)

        for threshold in high_thresholds:
            above = values.ge(threshold).where(values.notna())
            ratio = above.sum(axis=1, min_count=1) / valid_count
            excess = (values - threshold).clip(lower=0).sum(axis=1, min_count=1) / valid_count
            out[f"{group_prefix}_{source_name}_highwind_grid_ratio_{int(threshold)}"] = ratio
            out[f"{group_prefix}_{source_name}_highwind_excess_{int(threshold)}"] = excess
            out[f"{group_prefix}_{source_name}_cutout_risk_{int(threshold)}"] = ratio * excess
            source_high_ratios[threshold].append(ratio)
            source_high_excess[threshold].append(excess)

    for threshold in low_thresholds:
        if source_low_ratios[threshold]:
            ratio_frame = pd.concat(source_low_ratios[threshold], axis=1)
            deficit_frame = pd.concat(source_low_deficits[threshold], axis=1)
            out[f"{group_prefix}_low_wind_grid_ratio_{int(threshold)}"] = ratio_frame.max(axis=1, skipna=True)
            out[f"{group_prefix}_low_wind_flag_{int(threshold)}"] = (
                out[f"{group_prefix}_low_wind_grid_ratio_{int(threshold)}"] > 0
            ).astype(float)
            out[f"{group_prefix}_low_wind_deficit_{int(threshold)}"] = deficit_frame.max(axis=1, skipna=True)

    for threshold in high_thresholds:
        if source_high_ratios[threshold]:
            ratio_frame = pd.concat(source_high_ratios[threshold], axis=1)
            excess_frame = pd.concat(source_high_excess[threshold], axis=1)
            out[f"{group_prefix}_highwind_grid_ratio_{int(threshold)}"] = ratio_frame.max(axis=1, skipna=True)
            out[f"{group_prefix}_highwind_excess_{int(threshold)}"] = excess_frame.max(axis=1, skipna=True)
            out[f"{group_prefix}_cutout_risk_{int(threshold)}"] = (
                out[f"{group_prefix}_highwind_grid_ratio_{int(threshold)}"]
                * out[f"{group_prefix}_highwind_excess_{int(threshold)}"]
            )

    if group_id == 1:
        out[f"{group_prefix}_preferred_highwind_risk"] = out.get(f"{group_prefix}_cutout_risk_18", np.nan)
    elif group_id == 2:
        out[f"{group_prefix}_preferred_highwind_risk"] = out.get(f"{group_prefix}_cutout_risk_20", np.nan)
    else:
        out[f"{group_prefix}_preferred_highwind_risk"] = out.get(f"{group_prefix}_cutout_risk_21", np.nan)
        if f"{group_prefix}_cutout_risk_21" in out.columns and f"{group_prefix}_cutout_risk_18" in out.columns:
            out[f"{group_prefix}_cutout_risk_21_minus_18"] = (
                out[f"{group_prefix}_cutout_risk_21"] - out[f"{group_prefix}_cutout_risk_18"]
            )
    return out


def feature_digest(series: pd.Series) -> str:
    values = pd.util.hash_pandas_object(series, index=False).to_numpy(dtype=np.uint64, copy=False)
    missing = series.isna().to_numpy(dtype=np.uint8, copy=False)
    digest = hashlib.sha1()
    digest.update(values.tobytes())
    digest.update(missing.tobytes())
    return digest.hexdigest()


def clean_feature_pair(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train = train.replace([np.inf, -np.inf], np.nan).copy()
    test = test.replace([np.inf, -np.inf], np.nan).copy()
    duplicate_name_count = int(train.columns.duplicated().sum() + test.columns.duplicated().sum())
    if train.columns.duplicated().any():
        train = train.loc[:, ~train.columns.duplicated()].copy()
    if test.columns.duplicated().any():
        test = test.loc[:, ~test.columns.duplicated()].copy()
    schema_mismatch = list(train.columns) != list(test.columns)
    if schema_mismatch:
        if set(train.columns) != set(test.columns):
            missing_train = sorted(set(test.columns) - set(train.columns))
            missing_test = sorted(set(train.columns) - set(test.columns))
            raise ValueError(f"Train/test schema mismatch. train missing={missing_train[:10]}, test missing={missing_test[:10]}")
        test = test.loc[:, train.columns].copy()

    seen: dict[str, str] = {}
    keep_cols: list[str] = []
    dropped_exact_duplicates: list[dict[str, str]] = []
    combined_index = pd.RangeIndex(len(train) + len(test))
    for col in train.columns:
        combined = pd.concat([train[col], test[col]], ignore_index=True)
        combined.index = combined_index
        digest = feature_digest(combined)
        if digest in seen:
            dropped_exact_duplicates.append({"dropped": col, "kept": seen[digest]})
            continue
        seen[digest] = col
        keep_cols.append(col)

    cleaned_train = train[keep_cols].copy()
    cleaned_test = test[keep_cols].copy()
    report = {
        "duplicate_name_count_before": duplicate_name_count,
        "schema_mismatch_before_align": bool(schema_mismatch),
        "exact_duplicate_dropped_count": int(len(dropped_exact_duplicates)),
        "exact_duplicate_dropped_examples": dropped_exact_duplicates[:30],
    }
    return cleaned_train, cleaned_test, report


def build_feature_bundle(
    data_dir: Path = DATA_DIR,
    interpolate: bool = False,
    *,
    train_key_only: bool = False,
) -> FeatureBundle:
    base = build_base_frames(
        data_dir=data_dir,
        interpolate=interpolate,
        train_key_only=train_key_only,
    )
    x_train = {target: target_features(base, target, is_test=False) for target in TARGET_COLS}
    x_test = {target: target_features(base, target, is_test=True) for target in TARGET_COLS}
    cleaning_reports = {}
    for target in TARGET_COLS:
        x_train[target], x_test[target], cleaning_reports[target] = clean_feature_pair(x_train[target], x_test[target])
    feature_columns = {target: list(x_train[target].columns) for target in TARGET_COLS}
    audit = build_feature_audit(base, x_train, x_test, cleaning_reports)
    return FeatureBundle(base=base, x_train=x_train, x_test=x_test, feature_columns=feature_columns, audit=audit)


def build_feature_audit(
    base: BaseFeatureFrames,
    x_train: dict[str, pd.DataFrame],
    x_test: dict[str, pd.DataFrame],
    cleaning_reports: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cleaning_reports = cleaning_reports or {}
    target_summary = []
    forbidden_checks = []
    all_columns = sorted(set().union(*[set(frame.columns) for frame in x_train.values()]))
    for pattern in FORBIDDEN_FEATURE_PATTERNS:
        matched = [col for col in all_columns if pattern in col]
        forbidden_checks.append({"check": pattern, "matched_count": len(matched), "matched_columns": matched[:10]})

    schema_checks = []
    duplicate_checks = []
    constant_checks = []
    inf_checks = []
    dtype_checks = []
    for target in TARGET_COLS:
        train = x_train[target]
        test = x_test[target]
        duplicate_names = int(train.columns.duplicated().sum() + test.columns.duplicated().sum())
        schema_mismatch = list(train.columns) != list(test.columns)
        dtype_mismatch = int(sum(str(train[col].dtype) != str(test[col].dtype) for col in train.columns))
        inf_cells = int(np.isinf(train.select_dtypes(include=[np.number])).sum().sum()) + int(
            np.isinf(test.select_dtypes(include=[np.number])).sum().sum()
        )
        combined = pd.concat([train, test], ignore_index=True)
        constant_count = int(sum(combined[col].nunique(dropna=False) <= 1 for col in combined.columns))
        cleaning = cleaning_reports.get(target, {})
        target_summary.append(
            {
                "target": target,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "feature_count": int(train.shape[1]),
                "train_all_na_rows": int(train.isna().all(axis=1).sum()),
                "test_all_na_rows": int(test.isna().all(axis=1).sum()),
                "train_missing_cells": int(train.isna().sum().sum()),
                "test_missing_cells": int(test.isna().sum().sum()),
                "spatial_feature_count": int(
                    sum(col.startswith(("ldaps_local_", "gfs_local_")) for col in train.columns)
                ),
                "global_feature_count": int(train.shape[1])
                - int(sum(col.startswith(("ldaps_local_", "gfs_local_")) for col in train.columns)),
                "constant_feature_count": constant_count,
                "exact_duplicate_dropped_count": int(cleaning.get("exact_duplicate_dropped_count", 0)),
            }
        )
        schema_checks.append(
            {
                "target": target,
                "train_test_schema_match": not schema_mismatch,
                "duplicate_column_names": duplicate_names,
                "dtype_mismatch_count": dtype_mismatch,
                "feature_count": int(train.shape[1]),
            }
        )
        duplicate_checks.append(
            {
                "target": target,
                "duplicate_column_names": duplicate_names,
                "exact_duplicate_dropped_count": int(cleaning.get("exact_duplicate_dropped_count", 0)),
                "remaining_exact_duplicate_count": 0,
                "examples": cleaning.get("exact_duplicate_dropped_examples", []),
            }
        )
        constant_checks.append({"target": target, "constant_feature_count": constant_count})
        inf_checks.append({"target": target, "inf_cell_count": inf_cells})
        dtype_checks.append({"target": target, "dtype_mismatch_count": dtype_mismatch})

    family_counts = []
    for family in ["calendar", "ldaps_global", "gfs_global", "ldaps_local", "gfs_local", "high_wind", "disagreement"]:
        if family == "calendar":
            prefixes = ("month", "day", "hour", "season", "is_winter", "is_daytime", "doy_", "hour_", "month_")
            count = sum(col.startswith(prefixes) for col in all_columns)
        elif family == "ldaps_global":
            count = sum(col.startswith("ldaps_") and not col.startswith("ldaps_local_") for col in all_columns)
        elif family == "gfs_global":
            count = sum(col.startswith("gfs_") and not col.startswith("gfs_local_") for col in all_columns)
        elif family == "ldaps_local":
            count = sum(col.startswith("ldaps_local_") for col in all_columns)
        elif family == "gfs_local":
            count = sum(col.startswith("gfs_local_") for col in all_columns)
        elif family == "high_wind":
            count = sum("high_wind" in col or "cutout_risk" in col or "gust_high" in col for col in all_columns)
        else:
            count = sum("disagreement" in col or "gfs_ldaps" in col for col in all_columns)
        family_counts.append({"family": family, "feature_count": int(count)})

    hardening_checks = [
        {
            "check": "forbidden_features",
            "passed": all(row["matched_count"] == 0 for row in forbidden_checks),
            "count": int(sum(row["matched_count"] for row in forbidden_checks)),
        },
        {
            "check": "schema_match",
            "passed": all(row["train_test_schema_match"] for row in schema_checks),
            "count": int(sum(not row["train_test_schema_match"] for row in schema_checks)),
        },
        {
            "check": "duplicate_column_names",
            "passed": all(row["duplicate_column_names"] == 0 for row in duplicate_checks),
            "count": int(sum(row["duplicate_column_names"] for row in duplicate_checks)),
        },
        {
            "check": "remaining_exact_duplicates",
            "passed": all(row["remaining_exact_duplicate_count"] == 0 for row in duplicate_checks),
            "count": int(sum(row["remaining_exact_duplicate_count"] for row in duplicate_checks)),
        },
        {
            "check": "inf_cells",
            "passed": all(row["inf_cell_count"] == 0 for row in inf_checks),
            "count": int(sum(row["inf_cell_count"] for row in inf_checks)),
        },
    ]

    return {
        "target_feature_summary": target_summary,
        "forbidden_feature_checks": forbidden_checks,
        "feature_family_counts": family_counts,
        "spatial_metadata": base.spatial_metadata.to_dict(orient="records"),
        "schema_checks": schema_checks,
        "duplicate_feature_checks": duplicate_checks,
        "constant_feature_checks": constant_checks,
        "inf_checks": inf_checks,
        "dtype_checks": dtype_checks,
        "hardening_checks": hardening_checks,
    }


def raw_high_wind_missing_check(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    raw = load_raw_data(data_dir)
    rows = []
    for source, df in [
        ("ldaps_test_raw", raw.ldaps_test),
        ("gfs_test_raw", raw.gfs_test),
    ]:
        for weather_source in ["ldaps", "gfs"]:
            if not source.startswith(weather_source):
                continue
            derived = add_weather_derived_features(df, weather_source)
            for ws_col in ["ws50", "ws80", "ws100", "surface_0_gust"]:
                flag_col = f"{ws_col}_high_wind_flag_18"
                if ws_col in derived.columns and flag_col in derived.columns:
                    rows.append(
                        {
                            "source": source,
                            "wind_column": ws_col,
                            "raw_missing_rows": int(derived[ws_col].isna().sum()),
                            "flag_nan_rows": int(derived[flag_col].isna().sum()),
                            "flag_zero_rows": int((derived[flag_col] == 0).sum()),
                            "missing_to_zero_rows": int((derived[ws_col].isna() & (derived[flag_col] == 0)).sum()),
                        }
                    )
    return pd.DataFrame(rows)


def smoke_test(data_dir: Path = DATA_DIR, interpolate: bool = False) -> dict[str, Any]:
    bundle = build_feature_bundle(data_dir=data_dir, interpolate=interpolate)
    raw_missing = raw_high_wind_missing_check(data_dir)
    audit = dict(bundle.audit)
    audit["raw_high_wind_missing_checks"] = raw_missing.to_dict(orient="records")
    high_wind_missing_to_zero = int(raw_missing["missing_to_zero_rows"].sum()) if not raw_missing.empty else 0
    audit["hardening_checks"] = list(audit.get("hardening_checks", [])) + [
        {
            "check": "high_wind_missing_to_zero",
            "passed": high_wind_missing_to_zero == 0,
            "count": high_wind_missing_to_zero,
        }
    ]
    audit["passed"] = (
        all(row["passed"] for row in audit["hardening_checks"])
        and all(row["train_all_na_rows"] == 0 and row["test_all_na_rows"] == 0 for row in audit["target_feature_summary"])
        and all(row["feature_count"] > 0 for row in audit["target_feature_summary"])
    )
    return audit


if __name__ == "__main__":
    result = smoke_test()
    print(pd.DataFrame(result["target_feature_summary"]).to_string(index=False))
    print(pd.DataFrame(result["forbidden_feature_checks"]).to_string(index=False))
    print(f"passed={result['passed']}")

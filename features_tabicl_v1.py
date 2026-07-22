from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


# This catalogue is deliberately physics/schema based.  It was frozen before any
# TabICL result was observed and must not be rewritten from feature importance.
TABICL_COMPACT_V1_COLUMNS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_winter",
    "ldaps_forecast_horizon_h",
    "ldaps_ws10_mean",
    "ldaps_ws10_std",
    "ldaps_ws10_p10",
    "ldaps_ws10_p90",
    "ldaps_ws50_mean",
    "ldaps_ws50_std",
    "ldaps_ws50_p10",
    "ldaps_ws50_p90",
    "ldaps_heightAboveGround_10_10u_mean",
    "ldaps_heightAboveGround_10_10v_mean",
    "ldaps_u50_mid_mean",
    "ldaps_v50_mid_mean",
    "ldaps_shear_50_10_mean",
    "ldaps_shear_50_10_std",
    "ldaps_wind_component_spread_50_mean",
    "ldaps_heightAboveGround_2_t_mean",
    "ldaps_surface_0_sp_mean",
    "ldaps_meanSea_0_prmsl_mean",
    "ldaps_etc_0_blh_mean",
    "ldaps_air_density_proxy_mean",
    "ldaps_wind_power_density_proxy_mean",
    "gfs_ws10_mean",
    "gfs_ws10_std",
    "gfs_ws10_p10",
    "gfs_ws10_p90",
    "gfs_ws80_mean",
    "gfs_ws80_std",
    "gfs_ws80_p10",
    "gfs_ws80_p90",
    "gfs_ws100_mean",
    "gfs_ws100_std",
    "gfs_ws100_p10",
    "gfs_ws100_p90",
    "gfs_heightAboveGround_10_10u_mean",
    "gfs_heightAboveGround_10_10v_mean",
    "gfs_heightAboveGround_80_u_mean",
    "gfs_heightAboveGround_80_v_mean",
    "gfs_heightAboveGround_100_100u_mean",
    "gfs_heightAboveGround_100_100v_mean",
    "gfs_shear_100_10_mean",
    "gfs_shear_100_10_std",
    "gfs_shear_100_80_mean",
    "gfs_shear_100_80_std",
    "gfs_surface_0_gust_mean",
    "gfs_surface_0_gust_std",
    "gfs_surface_0_gust_p90",
    "gfs_gust_minus_ws100_mean",
    "gfs_gust_ratio_ws100_mean",
    "gfs_heightAboveGround_2_2t_mean",
    "gfs_surface_0_sp_mean",
    "gfs_meanSea_0_prmsl_mean",
    "gfs_air_density_proxy_mean",
    "gfs_wind_power_density_proxy_mean",
    "ldaps_local_ws10_dw",
    "ldaps_local_ws50_dw",
    "ldaps_local_ws50_pow3_dw",
    "ldaps_local_wd50_sin_dw",
    "ldaps_local_wd50_cos_dw",
    "ldaps_local_shear_50_10_dw",
    "ldaps_local_wind_component_spread_50_dw",
    "ldaps_local_surface_0_sp_dw",
    "ldaps_local_meanSea_0_prmsl_dw",
    "ldaps_local_etc_0_blh_dw",
    "ldaps_local_air_density_proxy_dw",
    "ldaps_local_wind_power_density_proxy_dw",
    "gfs_local_ws10_dw",
    "gfs_local_ws80_dw",
    "gfs_local_ws100_dw",
    "gfs_local_ws80_pow3_dw",
    "gfs_local_ws100_pow3_dw",
    "gfs_local_wd80_sin_dw",
    "gfs_local_wd80_cos_dw",
    "gfs_local_wd100_sin_dw",
    "gfs_local_wd100_cos_dw",
    "gfs_local_shear_100_10_dw",
    "gfs_local_shear_100_80_dw",
    "gfs_local_shear_ratio_100_80_dw",
    "gfs_local_surface_0_gust_dw",
    "gfs_local_gust_minus_ws100_dw",
    "gfs_local_gust_ratio_ws100_dw",
    "gfs_local_surface_0_sp_dw",
    "gfs_local_meanSea_0_prmsl_dw",
    "gfs_local_air_density_proxy_dw",
    "gfs_local_wind_power_density_proxy_dw",
    "ldaps_local_nearest1_ws10_mean",
    "ldaps_local_nearest1_ws50_mean",
    "ldaps_local_nearest1_ws50_pow3_mean",
    "ldaps_local_nearest1_wd50_sin_mean",
    "ldaps_local_nearest1_wd50_cos_mean",
    "ldaps_local_nearest1_shear_50_10_mean",
    "ldaps_local_nearest1_wind_component_spread_50_mean",
    "ldaps_local_nearest1_air_density_proxy_mean",
    "ldaps_local_nearest1_wind_power_density_proxy_mean",
    "gfs_local_nearest1_ws10_mean",
    "gfs_local_nearest1_ws80_mean",
    "gfs_local_nearest1_ws100_mean",
    "gfs_local_nearest1_wd80_sin_mean",
    "gfs_local_nearest1_wd80_cos_mean",
    "gfs_local_nearest1_wd100_sin_mean",
    "gfs_local_nearest1_wd100_cos_mean",
    "gfs_local_nearest1_shear_100_10_mean",
    "gfs_local_nearest1_shear_100_80_mean",
    "gfs_local_nearest1_surface_0_gust_mean",
    "gfs_local_nearest1_gust_minus_ws100_mean",
    "gfs_local_nearest1_gust_ratio_ws100_mean",
    "gfs_local_nearest1_air_density_proxy_mean",
    "gfs_local_nearest1_wind_power_density_proxy_mean",
    "gfs_ldaps_ws_diff",
    "gfs_ldaps_ws_abs_diff",
    "gfs_ldaps_ws_ratio",
    "gfs_ldaps_ws_p90_abs_diff",
    "gfs_ldaps_ws_max_abs_diff",
    "gfs_ldaps_u_diff",
    "gfs_ldaps_v_diff",
    "gfs_ldaps_vector_diff",
    "gfs_ldaps_direction_diff",
    "forecast_disagreement_index",
)

TABICL_FEATURE_FAMILIES = frozenset({"tabicl_compact_v1", "spatial_full"})


def select_tabicl_feature_frame(
    frame: pd.DataFrame, feature_family: str
) -> pd.DataFrame:
    if feature_family not in TABICL_FEATURE_FAMILIES:
        raise ValueError(f"unknown TabICL feature family: {feature_family}")
    if feature_family == "spatial_full":
        selected = frame.copy()
    else:
        missing = [
            column
            for column in TABICL_COMPACT_V1_COLUMNS
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(f"compact feature catalogue is missing columns: {missing}")
        selected = frame.loc[:, list(TABICL_COMPACT_V1_COLUMNS)].copy()
    non_numeric = [
        column
        for column in selected.columns
        if not pd.api.types.is_numeric_dtype(selected[column])
    ]
    if non_numeric:
        raise ValueError(f"non-numeric TabICL features: {non_numeric}")
    return selected


@dataclass(frozen=True)
class FoldFiniteContract:
    input_columns: tuple[str, ...]
    output_columns: tuple[str, ...]
    dropped_no_finite: tuple[str, ...]
    dropped_constant: tuple[str, ...]

    @classmethod
    def fit(cls, outer_train: pd.DataFrame) -> "FoldFiniteContract":
        _validate_exact_numeric_frame(outer_train)
        sanitized = _replace_infinity(outer_train)
        dropped_no_finite: list[str] = []
        dropped_constant: list[str] = []
        output_columns: list[str] = []
        for column in sanitized.columns:
            finite = sanitized[column].dropna()
            if finite.empty:
                dropped_no_finite.append(str(column))
            elif finite.nunique(dropna=True) <= 1:
                dropped_constant.append(str(column))
            else:
                output_columns.append(str(column))
        if not output_columns:
            raise ValueError("fold-local finite contract removed every feature")
        return cls(
            input_columns=tuple(str(column) for column in sanitized.columns),
            output_columns=tuple(output_columns),
            dropped_no_finite=tuple(dropped_no_finite),
            dropped_constant=tuple(dropped_constant),
        )

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        _validate_exact_numeric_frame(frame)
        actual = tuple(str(column) for column in frame.columns)
        if actual != self.input_columns:
            raise ValueError("TabICL fold-local input schema mismatch")
        sanitized = _replace_infinity(frame)
        result = sanitized.loc[:, list(self.output_columns)].astype(np.float32)
        if np.isinf(result.to_numpy(dtype=np.float32, copy=False)).any():
            raise ValueError("TabICL features still contain infinity")
        return result

    def metadata(self) -> dict[str, Any]:
        return {
            "input_feature_count": len(self.input_columns),
            "output_feature_count": len(self.output_columns),
            "dropped_no_finite_count": len(self.dropped_no_finite),
            "dropped_no_finite": list(self.dropped_no_finite),
            "dropped_constant_count": len(self.dropped_constant),
            "dropped_constant": list(self.dropped_constant),
            "infinity_policy": "replace_with_nan_before_fold_fit_and_transform",
            "validation_new_all_nan_policy": "retain_column",
            "external_x_scaling": "disabled",
            "tabicl_internal_feature_normalization": "enabled",
            "tabicl_internal_y_standard_scaler": "enabled",
        }


def _validate_exact_numeric_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("TabICL features must be a non-empty DataFrame")
    if frame.columns.duplicated().any():
        raise ValueError("TabICL features contain duplicate columns")
    non_numeric = [
        str(column)
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(f"non-numeric TabICL features: {non_numeric}")


def _replace_infinity(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace([np.inf, -np.inf], np.nan)


__all__ = [
    "FoldFiniteContract",
    "TABICL_COMPACT_V1_COLUMNS",
    "TABICL_FEATURE_FAMILIES",
    "select_tabicl_feature_frame",
]

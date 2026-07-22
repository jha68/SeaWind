from __future__ import annotations

import pandas as pd


NEURAL_COMPACT_V1_TIME_FEATURES = frozenset(
    {
        "month",
        "day",
        "hour",
        "dayofweek",
        "dayofyear",
        "season",
        "is_weekend",
        "is_winter",
        "is_jan_or_dec",
        "is_daytime_10_19",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "doy_sin",
        "doy_cos",
        "ldaps_forecast_horizon_h",
    }
)
NEURAL_COMPACT_V1_SOURCE_TOKENS = (
    "ws10",
    "ws50",
    "ws80",
    "ws100",
    "wd10_sin",
    "wd10_cos",
    "wd50_sin",
    "wd50_cos",
    "wd80_sin",
    "wd80_cos",
    "wd100_sin",
    "wd100_cos",
    "shear",
    "surface_0_gust",
    "gust_minus",
    "gust_ratio",
    "surface_0_sp",
    "meanSea_0_prmsl",
    "etc_0_blh",
    "air_density",
    "wind_power_density",
    "heightAboveGround_100_100u",
    "heightAboveGround_100_100v",
    "heightAboveGround_80_u",
    "heightAboveGround_80_v",
    "heightAboveGround_10_10u",
    "heightAboveGround_10_10v",
    "heightAboveGround_2_t",
    "heightAboveGround_2_2t",
    "u50_mid",
    "v50_mid",
    "wind_component_spread",
)
NEURAL_COMPACT_V1_SPATIAL_TOKENS = (
    "ws10",
    "ws50",
    "ws80",
    "ws100",
    "wd80_sin",
    "wd80_cos",
    "wd100_sin",
    "wd100_cos",
    "shear",
    "surface_0_gust",
    "gust_minus",
    "gust_ratio",
    "air_density",
    "wind_power_density",
)


def neural_compact_v1_block(column: str) -> str | None:
    """Return the fixed domain block for a compact TabM feature."""
    if column in NEURAL_COMPACT_V1_TIME_FEATURES:
        return "base_time"
    if (
        column.startswith(("gfs_", "ldaps_"))
        and "_local_" not in column
        and not column.startswith("gfs_ldaps_")
        and any(token in column for token in NEURAL_COMPACT_V1_SOURCE_TOKENS)
        and column.endswith(("_mean", "_std", "_max", "_p90"))
    ):
        return "source_summary"
    if (
        "_local_nearest3_" in column
        and any(token in column for token in NEURAL_COMPACT_V1_SPATIAL_TOKENS)
        and column.endswith(("_mean", "_std", "_max"))
    ):
        return "spatial_summary"
    if "_local_grid" in column and any(
        token in column
        for token in (
            "ws10",
            "ws50",
            "ws80",
            "ws100",
            "shear",
            "surface_0_gust",
            "gust_minus",
            "gust_ratio",
        )
    ):
        return "raw_nwp_core"
    if column.startswith("gfs_ldaps_") or "disagreement" in column:
        return "forecast_disagreement"
    if (
        column.startswith(("g1_", "g2_", "g3_"))
        and any(token in column for token in ("low_wind", "highwind", "cutout_risk"))
        and column.endswith(("_3", "_5", "_18", "_22"))
    ):
        return "high_low_wind_regime"
    if "_x_" in column:
        return "limited_interactions"
    return None


def feature_family_blocks(columns: list[str], family: str) -> dict[str, str]:
    if family == "neural_compact_v1":
        blocks = {
            column: block
            for column in columns
            if (block := neural_compact_v1_block(column)) is not None
        }
        if not blocks:
            raise ValueError("Feature family neural_compact_v1 selected no columns")
        return blocks
    return {column: family for column in feature_family_columns(columns, family)}


def feature_family_columns(columns: list[str], family: str) -> list[str]:
    if family == "spatial_full":
        return columns

    if family == "neural_compact_v1":
        selected = [
            column for column in columns if neural_compact_v1_block(column) is not None
        ]
        if not selected:
            raise ValueError(f"Feature family {family} selected no columns")
        return selected

    stage1_tokens = (
        "_x_daytime_10_19",
        "_x_sector_W",
        "_x_sector_SW",
        "_x_wd_sin",
        "_x_wd_cos",
    )
    hard_weight_tokens = (
        "forecast_disagreement_index_weighted",
        "is_high_disagreement_month",
        "is_extreme_disagreement_month",
        "is_any_disagreement_month",
        "high_month_x_disagreement",
        "extreme_month_x_disagreement",
    )
    weak_direction_tokens = ("sector_NW", "is_favorable_wind_dir")
    if family == "spatial_full_hardened":
        return [
            col
            for col in columns
            if not any(token in col for token in stage1_tokens)
            and not col == "is_jan_or_dec"
        ]

    calendar_prefixes = (
        "month",
        "day",
        "hour",
        "dayofweek",
        "dayofyear",
        "season",
        "is_weekend",
        "is_winter",
        "is_jan_or_dec",
        "is_daytime_10_19",
        "doy_",
    )
    core_tokens = (
        "forecast_horizon_h",
        "ws10",
        "ws50",
        "ws80",
        "ws100",
        "wd10_",
        "wd50_",
        "wd80_",
        "wd100_",
        "shear",
        "gust",
        "surface_0_sp",
        "meanSea_0_prmsl",
        "etc_0_blh",
        "air_density",
        "wind_power_density",
        "heightAboveGround_100_100u",
        "heightAboveGround_100_100v",
        "heightAboveGround_80_u",
        "heightAboveGround_80_v",
        "heightAboveGround_10_10u",
        "heightAboveGround_10_10v",
        "heightAboveGround_2_t",
        "heightAboveGround_2_2t",
        "u50_mid",
        "v50_mid",
        "wind_component_spread",
        "local_",
    )
    highwind_tokens = ("high_wind", "cutout_risk", "gust_high")
    group_lowwind_tokens = ("low_wind",)
    group_highwind_tokens = (
        "_highwind_",
        "_cutout_risk_",
        "preferred_highwind_risk",
    )
    disagreement_tokens = (
        "disagreement",
        "gfs_ldaps",
        "is_high_disagreement",
        "is_extreme_disagreement",
    )
    time_interaction_tokens = ("is_jan_or_dec", "_x_daytime_10_19")
    direction_interaction_tokens = (
        "_x_sector_W",
        "_x_sector_SW",
        "_x_wd_sin",
        "_x_wd_cos",
    )

    selected = []
    for col in columns:
        is_stage1_interaction = any(token in col for token in stage1_tokens)
        is_calendar = col.startswith(calendar_prefixes)
        is_group_lowwind = any(token in col for token in group_lowwind_tokens)
        is_group_highwind = any(
            token in col for token in group_highwind_tokens
        ) and col.startswith(("g1_", "g2_", "g3_"))
        is_stage2_group_wind = is_group_lowwind or is_group_highwind
        is_disagreement = any(token in col for token in disagreement_tokens)
        is_core = (
            (
                (is_calendar and not is_disagreement)
                or any(token in col for token in core_tokens)
            )
            and not is_stage1_interaction
            and not is_stage2_group_wind
        )
        is_highwind = any(token in col for token in highwind_tokens)
        is_hard_weighted_disagreement = any(
            token in col for token in hard_weight_tokens
        )
        is_clean_base_disagreement = (
            is_disagreement
            and not is_hard_weighted_disagreement
            and not is_stage1_interaction
        )
        is_weak_direction = any(token in col for token in weak_direction_tokens)
        is_time_interaction = any(token in col for token in time_interaction_tokens)
        is_direction_interaction = any(
            token in col for token in direction_interaction_tokens
        )
        is_gfs = (
            col.startswith(("gfs_", "g1_gfs_", "g2_gfs_", "g3_gfs_")) or "_gfs_" in col
        )
        is_ldaps = (
            col.startswith(("ldaps_", "g1_ldaps_", "g2_ldaps_", "g3_ldaps_"))
            or "_ldaps_" in col
        )
        is_gfs_signal = is_gfs and not is_disagreement and not is_stage2_group_wind
        is_ldaps_signal = is_ldaps and not is_disagreement and not is_stage2_group_wind
        if family in {"spatial_core", "shared_capacity"} and is_core:
            selected.append(col)
        elif family == "highwind" and (is_core or is_highwind):
            selected.append(col)
        elif family == "disagreement" and (is_core or is_disagreement):
            selected.append(col)
        elif family == "gfs_only" and (
            (is_calendar and not is_disagreement) or is_gfs_signal
        ):
            selected.append(col)
        elif family == "ldaps_only" and (
            (is_calendar and not is_disagreement) or is_ldaps_signal
        ):
            selected.append(col)
        elif family == "gfs_plus_disagreement" and (
            is_calendar or is_gfs_signal or is_clean_base_disagreement
        ):
            selected.append(col)
        elif family == "lowwind" and (is_core or is_group_lowwind):
            selected.append(col)
        elif family == "group_highwind" and (is_core or is_group_highwind):
            selected.append(col)
        elif family == "time_interaction" and (
            (is_core and not is_weak_direction)
            or is_clean_base_disagreement
            or is_time_interaction
        ):
            selected.append(col)
        elif family == "direction_interaction" and (
            (is_core and not is_weak_direction)
            or is_clean_base_disagreement
            or is_direction_interaction
        ):
            selected.append(col)
    if not selected:
        raise ValueError(f"Feature family {family} selected no columns")
    return selected


def select_feature_frame(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    selected = frame.loc[:, feature_family_columns(list(frame.columns), family)].copy()
    return coerce_numeric_frame(selected)


def coerce_numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.copy()
    for col in selected.columns:
        if not pd.api.types.is_numeric_dtype(selected[col]):
            selected[col] = pd.to_numeric(selected[col], errors="coerce")
    return selected

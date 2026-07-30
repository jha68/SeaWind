"""Label-free alignment of frozen parent predictions and GEFS phase inputs."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


def _normalized_timestamp(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def align_phase_rows(
    parent_oof: pd.DataFrame,
    gefs: pd.DataFrame,
    *,
    gefs_columns: Mapping[str, str],
    capacities: Mapping[str, float],
) -> pd.DataFrame:
    parent_required = {
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "prediction",
    }
    missing_parent = sorted(parent_required - set(parent_oof.columns))
    if missing_parent:
        raise ValueError(f"parent OOF missing columns: {missing_parent}")
    if "forecast_kst_dtm" not in gefs:
        raise ValueError("GEFS source missing forecast_kst_dtm")
    parent = parent_oof.loc[:, sorted(parent_required)].copy()
    parent["forecast_kst_dtm"] = _normalized_timestamp(
        parent["forecast_kst_dtm"]
    )
    if parent.duplicated(["target", "fold_id", "forecast_kst_dtm"]).any():
        raise ValueError("parent OOF contains duplicate phase keys")
    available_targets = set(parent["target"].astype(str))
    missing_contract = sorted(
        target
        for target in available_targets
        if target not in gefs_columns or target not in capacities
    )
    if missing_contract:
        raise ValueError(
            f"phase source/capacity contract missing targets: {missing_contract}"
        )

    parts: list[pd.DataFrame] = []
    for target, group in parent.groupby("target", sort=False):
        source_column = str(gefs_columns[str(target)])
        if source_column not in gefs:
            raise ValueError(f"GEFS source missing column: {source_column}")
        source = gefs.loc[
            :, ["forecast_kst_dtm", source_column]
        ].copy()
        source["forecast_kst_dtm"] = _normalized_timestamp(
            source["forecast_kst_dtm"]
        )
        if source["forecast_kst_dtm"].duplicated().any():
            raise ValueError("GEFS source contains duplicate forecast timestamps")
        source = source.rename(columns={source_column: "gefs_wind_speed"})
        joined = group.merge(
            source,
            on="forecast_kst_dtm",
            how="left",
            validate="many_to_one",
        )
        if joined["gefs_wind_speed"].isna().any():
            raise ValueError(f"GEFS exact key coverage failed for {target}")
        joined["capacity"] = float(capacities[str(target)])
        parts.append(joined)

    aligned = pd.concat(parts, ignore_index=True)
    aligned = aligned.rename(columns={"prediction": "anchor_prediction"})
    aligned.insert(0, "protocol_id", "nested")
    numeric = aligned[
        ["anchor_prediction", "capacity", "gefs_wind_speed"]
    ].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or np.any(aligned["capacity"] <= 0.0):
        raise ValueError("aligned phase rows contain invalid numeric values")
    return (
        aligned.loc[
            :,
            [
                "protocol_id",
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "anchor_prediction",
                "capacity",
                "gefs_wind_speed",
            ],
        ]
        .sort_values(
            ["target", "fold_id", "forecast_kst_dtm"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

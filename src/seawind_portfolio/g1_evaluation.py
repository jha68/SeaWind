"""F1-only evaluation helpers for the G1 diversity graft."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _kst(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, errors="raise")
    if values.dt.tz is None:
        return values.dt.tz_localize("Asia/Seoul")
    return values.dt.tz_convert("Asia/Seoul")


def g1_f1_period_masks(
    g1_rows: pd.DataFrame,
    *,
    screen_day_count: int = 30,
) -> tuple[pd.Series, pd.Series]:
    """Return F1-internal screen/discovery masks using complete KST days."""

    required = {"target", "fold_id", "forecast_kst_dtm"}
    missing = sorted(required - set(g1_rows.columns))
    if missing:
        raise ValueError(f"G1 F1 period split missing columns: {missing}")
    if screen_day_count <= 0:
        raise ValueError("screen_day_count must be positive")
    if not g1_rows["target"].eq("kpx_group_1").all():
        raise ValueError("G1 period split accepts G1 rows only")
    if not g1_rows["fold_id"].astype(str).str.endswith("-F1").all():
        raise ValueError("G1 period split accepts F1 rows only")

    timestamp = _kst(g1_rows["forecast_kst_dtm"])
    shifted = timestamp - pd.Timedelta(hours=1)
    day_id = shifted.dt.strftime("%Y-%m-%d")
    hour_index = shifted.dt.hour
    working = pd.DataFrame(
        {
            "day_id": day_id.to_numpy(),
            "hour_index": hour_index.to_numpy(dtype=np.int64),
        },
        index=g1_rows.index,
    )
    complete_days = []
    for current_day, rows in working.groupby("day_id", sort=True):
        hours = rows["hour_index"].to_numpy(dtype=np.int64)
        if len(hours) == 24 and np.array_equal(
            np.sort(hours),
            np.arange(24, dtype=np.int64),
        ):
            complete_days.append(str(current_day))
    screen_days = set(complete_days[:screen_day_count])
    discovery_days = set(complete_days[screen_day_count:])
    screen = working["day_id"].isin(screen_days)
    discovery = working["day_id"].isin(discovery_days)
    return screen, discovery

"""Frozen nested, stability, and Stage-1 screening protocols."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .operational_days import KST_0100_TO_NEXT_0000_V1, map_operational_day


@dataclass(frozen=True)
class ProtocolWindow:
    protocol_id: str
    fold_id: str
    stage_id: str
    target: str | None
    train_start: pd.Timestamp | None
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    train_validation_gap_hours: int


@dataclass(frozen=True)
class Stage1Split:
    screen_keys: pd.DataFrame
    discovery_keys: pd.DataFrame
    score_enabled: bool
    reason: str


def _kst(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="Asia/Seoul")


def nested_protocol_windows() -> tuple[ProtocolWindow, ...]:
    windows: list[ProtocolWindow] = []
    for target in ("kpx_group_1", "kpx_group_2"):
        for stage_id, train_end, valid_start, valid_end in (
            ("F1", "2023-01-01", "2023-01-01", "2023-07-01"),
            ("F2", "2023-07-01", "2023-07-01", "2024-01-01"),
            ("F3", "2024-01-01", "2024-01-01", "2025-01-01"),
        ):
            windows.append(
                ProtocolWindow(
                    protocol_id="nested",
                    fold_id=f"G12-{stage_id}",
                    stage_id=stage_id,
                    target=target,
                    train_start=_kst("2022-01-01"),
                    train_end=_kst(train_end),
                    valid_start=_kst(valid_start),
                    valid_end=_kst(valid_end),
                    train_validation_gap_hours=0,
                )
            )
    for stage_id, train_end, valid_start, valid_end in (
        ("F1", "2023-07-01", "2023-07-01", "2024-01-01"),
        ("F2", "2024-01-01", "2024-01-01", "2024-07-01"),
        ("F3", "2024-07-01", "2024-07-01", "2025-01-01"),
    ):
        windows.append(
            ProtocolWindow(
                protocol_id="nested",
                fold_id=f"G3-{stage_id}",
                stage_id=stage_id,
                target="kpx_group_3",
                train_start=_kst("2023-01-01"),
                train_end=_kst(train_end),
                valid_start=_kst(valid_start),
                valid_end=_kst(valid_end),
                train_validation_gap_hours=0,
            )
        )
    return tuple(windows)


def dual_protocol_windows() -> tuple[ProtocolWindow, ...]:
    windows: list[ProtocolWindow] = []
    for fold_id, start, end in (
        ("C1", "2023-07-01", "2023-09-29"),
        ("C2", "2023-10-01", "2023-12-30"),
        ("C3", "2024-01-01", "2024-03-31"),
        ("C4", "2024-04-01", "2024-06-30"),
        ("C5", "2024-07-01", "2024-09-29"),
    ):
        valid_start = _kst(start)
        windows.append(
            ProtocolWindow(
                protocol_id="canonical",
                fold_id=fold_id,
                stage_id="STABILITY",
                target=None,
                train_start=None,
                train_end=valid_start,
                valid_start=valid_start,
                valid_end=_kst(end),
                train_validation_gap_hours=0,
            )
        )
    for fold_id, start, end in (
        ("R1", "2024-05-06", "2024-07-05"),
        ("R2", "2024-07-05", "2024-09-03"),
        ("R3", "2024-09-03", "2024-11-02"),
        ("R4", "2024-11-02", "2025-01-01"),
    ):
        valid_start = _kst(start)
        windows.append(
            ProtocolWindow(
                protocol_id="recent",
                fold_id=fold_id,
                stage_id="STABILITY",
                target=None,
                train_start=None,
                train_end=valid_start - pd.Timedelta(hours=24),
                valid_start=valid_start,
                valid_end=_kst(end),
                train_validation_gap_hours=24,
            )
        )
    return tuple(windows)


def validate_nested_protocol_parity() -> bool:
    from validation_gbdt_v3 import (
        FOLD_SCHEMA_VERSION,
        rolling_fold_definitions,
    )

    if FOLD_SCHEMA_VERSION != "rolling_3fold_v3_frozen":
        return False
    expected = {
        (
            fold.target,
            fold.fold_id,
            fold.train_start,
            fold.train_end,
            fold.valid_start,
            fold.valid_end,
        )
        for fold in rolling_fold_definitions()
    }
    actual = {
        (
            window.target,
            window.fold_id,
            window.train_start.tz_localize(None),
            window.train_end.tz_localize(None),
            window.valid_start.tz_localize(None),
            window.valid_end.tz_localize(None),
        )
        for window in nested_protocol_windows()
    }
    return actual == expected


def expected_nested_keys(labels: pd.DataFrame) -> pd.DataFrame:
    working = labels.copy()
    if "forecast_kst_dtm" not in working:
        aliases = [
            column
            for column in working.columns
            if str(column).lstrip("\ufeff") == "kst_dtm"
        ]
        if len(aliases) != 1:
            raise ValueError("labels missing unambiguous kst_dtm timestamp")
        working = working.rename(columns={aliases[0]: "forecast_kst_dtm"})
    timestamps = pd.to_datetime(working["forecast_kst_dtm"], errors="raise")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("Asia/Seoul")
    else:
        timestamps = timestamps.dt.tz_convert("Asia/Seoul")
    working["forecast_kst_dtm"] = timestamps
    rows: list[pd.DataFrame] = []
    for window in nested_protocol_windows():
        if window.target not in working:
            raise ValueError(f"labels missing target: {window.target}")
        mask = (
            working[window.target].notna()
            & working["forecast_kst_dtm"].ge(window.valid_start)
            & working["forecast_kst_dtm"].lt(window.valid_end)
        )
        part = working.loc[mask, ["forecast_kst_dtm"]].copy()
        part.insert(0, "fold_id", window.fold_id)
        part.insert(0, "target", window.target)
        rows.append(part)
    if not rows:
        return pd.DataFrame(columns=["target", "fold_id", "forecast_kst_dtm"])
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(["target", "fold_id", "forecast_kst_dtm"])
        .reset_index(drop=True)
    )


def stage1_f1_split(
    nested_keys: pd.DataFrame,
    *,
    screen_days: int = 30,
    minimum_discovery_days: int = 30,
) -> Stage1Split:
    required = {"target", "fold_id", "forecast_kst_dtm"}
    missing = sorted(required - set(nested_keys.columns))
    if missing:
        raise ValueError(f"nested key table missing columns: {missing}")
    f1 = nested_keys.loc[nested_keys["fold_id"].astype(str).str.endswith("-F1")]
    if f1.empty:
        raise ValueError("Stage 1 requires F1 keys")
    mapped = map_operational_day(f1, KST_0100_TO_NEXT_0000_V1)
    screen_parts: list[pd.DataFrame] = []
    discovery_parts: list[pd.DataFrame] = []
    sufficient = True
    group_columns = ["target", "fold_id"]
    for _, group in mapped.groupby(group_columns, sort=True):
        days = sorted(group["operational_day_id"].unique())
        if len(days) < screen_days + minimum_discovery_days:
            sufficient = False
        screen_set = set(days[:screen_days])
        screen_parts.append(
            group.loc[group["operational_day_id"].isin(screen_set)]
        )
        discovery_parts.append(
            group.loc[~group["operational_day_id"].isin(screen_set)]
        )
    return Stage1Split(
        screen_keys=pd.concat(screen_parts, ignore_index=True),
        discovery_keys=pd.concat(discovery_parts, ignore_index=True),
        score_enabled=sufficient,
        reason="F1_ONLY_DISJOINT_SCREEN"
        if sufficient
        else "INSUFFICIENT_F1_COMPLETE_DAYS",
    )

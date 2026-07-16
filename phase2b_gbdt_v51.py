from __future__ import annotations

from typing import Final

import pandas as pd


PEAK_CRITERIA: Final[dict[str, tuple[str, str]]] = {
    "nmae_peak": ("official_nmae", "max"),
    "ficr_peak": ("official_ficr", "min"),
    "score_peak": ("official_score", "min"),
}

PEAK_CATALOG_COLUMNS: Final[tuple[str, ...]] = (
    "target",
    "year",
    "criterion",
    "year_month",
    "official_rows",
    "official_nmae",
    "official_one_minus_nmae",
    "official_ficr",
    "official_score",
    "capacity_normalized_bias",
    "actual_mass",
)

ACTION_CATALOG_COLUMNS: Final[tuple[str, ...]] = (
    "target",
    "year",
    "year_month",
    "role",
    "source_criteria",
)


def derive_official_peak_catalog(
    year_month: pd.DataFrame,
    anchor_run_id: str,
) -> pd.DataFrame:
    required = {
        "run_id",
        "target",
        "year_month",
        "official_rows",
        "official_nmae",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
        "capacity_normalized_bias",
        "actual_mass",
    }
    missing = required.difference(year_month.columns)
    if missing:
        raise ValueError(f"Official year-month table is missing columns: {sorted(missing)}")
    source = year_month.loc[year_month["run_id"].eq(anchor_run_id)].copy()
    if source.empty:
        raise ValueError(f"Anchor run is missing from official year-month table: {anchor_run_id}")
    source["year"] = source["year_month"].astype(str).str.slice(0, 4).astype(int)
    rows: list[dict[str, object]] = []
    for (target, year), group in source.groupby(["target", "year"], sort=True):
        for criterion, (metric, direction) in PEAK_CRITERIA.items():
            index = group[metric].idxmax() if direction == "max" else group[metric].idxmin()
            selected = group.loc[index]
            rows.append(
                {
                    "target": target,
                    "year": int(year),
                    "criterion": criterion,
                    **{column: selected[column] for column in PEAK_CATALOG_COLUMNS[3:]},
                }
            )
    result = pd.DataFrame(rows, columns=PEAK_CATALOG_COLUMNS)
    return result.sort_values(["target", "year", "criterion"]).reset_index(drop=True)


def action_cohort_catalog(peak_catalog: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "year", "criterion", "year_month"}
    missing = required.difference(peak_catalog.columns)
    if missing:
        raise ValueError(f"Peak catalog is missing columns: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for (target, year), group in peak_catalog.groupby(["target", "year"], sort=True):
        score_month = str(group.loc[group["criterion"].eq("score_peak"), "year_month"].iloc[0])
        ficr_month = str(group.loc[group["criterion"].eq("ficr_peak"), "year_month"].iloc[0])
        rows.append(
            {
                "target": target,
                "year": int(year),
                "year_month": score_month,
                "role": "primary",
                "source_criteria": "score_peak" + ("|ficr_peak" if score_month == ficr_month else ""),
            }
        )
        if ficr_month != score_month:
            rows.append(
                {
                    "target": target,
                    "year": int(year),
                    "year_month": ficr_month,
                    "role": "secondary",
                    "source_criteria": "ficr_peak",
                }
            )
    result = pd.DataFrame(rows, columns=ACTION_CATALOG_COLUMNS)
    return result.sort_values(["target", "year", "role", "year_month"]).reset_index(drop=True)

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import ficr_class, summarize_official_metrics
from validation_gbdt_v2 import CAPACITY_KWH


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

PEAK_ACTIONABILITY_COLUMNS: Final[tuple[str, ...]] = (
    *ACTION_CATALOG_COLUMNS,
    "official_rows",
    "actual_mass",
    "target_year_actual_mass",
    "target_year_mass_share",
    "mass_status",
    "capacity_normalized_bias",
    "over_actual_mass",
    "under_actual_mass",
    "ficr_loss_value",
    "high_wind_actual_share",
    "high_wind_ficr_loss_share",
    "family_winner",
    "family_winner_score",
    "family_class_disagreement",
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


def _official_context(context: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "forecast_kst_dtm", "actual", "prediction"}
    missing = required.difference(context.columns)
    if missing:
        raise ValueError(f"Context is missing columns: {sorted(missing)}")
    result = context.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"])
    result["year"] = result["forecast_kst_dtm"].dt.year.astype(int)
    result["year_month"] = result["forecast_kst_dtm"].dt.strftime("%Y-%m")
    if "capacity" not in result:
        result["capacity"] = result["target"].map(CAPACITY_KWH).astype(float)
    if "is_official" not in result:
        result["is_official"] = result["actual"] >= 0.10 * result["capacity"]
    result = result.loc[result["is_official"]].copy()
    result["signed_error_rate"] = (result["prediction"] - result["actual"]) / result["capacity"]
    result["absolute_error_rate"] = result["signed_error_rate"].abs()
    result["ficr_class"] = ficr_class(result["absolute_error_rate"].to_numpy(dtype=float))
    result["ficr_loss_value"] = result["actual"] * (4 - result["ficr_class"])
    return result


def _family_cohort_diagnostics(
    core: pd.DataFrame,
    official: pd.DataFrame,
) -> tuple[object, float, float]:
    if official.empty or core.empty:
        return None, float("nan"), float("nan")
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    required = {*keys, "actual", "prediction", "family"}
    missing = required.difference(core.columns)
    if missing:
        raise ValueError(f"Core family predictions are missing columns: {sorted(missing)}")
    cohort_keys = official[keys + ["actual"]].drop_duplicates(keys)
    families = core.copy()
    families["forecast_kst_dtm"] = pd.to_datetime(families["forecast_kst_dtm"])
    families = families.merge(
        cohort_keys,
        on=keys,
        how="inner",
        suffixes=("_source", ""),
        validate="many_to_one",
    )
    if families.empty:
        return None, float("nan"), float("nan")
    if "actual_source" in families:
        delta = (families["actual_source"] - families["actual"]).abs().max()
        if pd.notna(delta) and float(delta) > 1e-9:
            raise ValueError("Core family actual values do not match the anchor cohort")
        families = families.drop(columns="actual_source")
    scores: list[tuple[str, float, float]] = []
    for family, family_rows in families.groupby("family", sort=True):
        metrics = summarize_official_metrics(family_rows)
        scores.append((str(family), float(metrics["official_score"]), float(metrics["official_ficr"])))
    scores.sort(key=lambda value: (value[1], value[2], value[0]), reverse=True)

    family_capacity = families["target"].map(CAPACITY_KWH).astype(float)
    families["family_class"] = ficr_class(
        ((families["prediction"] - families["actual"]).abs() / family_capacity).to_numpy(dtype=float)
    )
    pivot = families.pivot_table(index=keys, columns="family", values="family_class", aggfunc="first")
    actual = cohort_keys.set_index(keys)["actual"].reindex(pivot.index)
    disagreement = pivot.nunique(axis=1, dropna=False).gt(1)
    denominator = float(actual.sum())
    weighted_disagreement = float(actual.loc[disagreement].sum() / denominator) if denominator else 0.0
    return scores[0][0], scores[0][1], weighted_disagreement


def summarize_peak_actionability(
    context: pd.DataFrame,
    core: pd.DataFrame,
    action_catalog: pd.DataFrame,
) -> pd.DataFrame:
    missing = set(ACTION_CATALOG_COLUMNS).difference(action_catalog.columns)
    if missing:
        raise ValueError(f"Action catalog is missing columns: {sorted(missing)}")
    official_context = _official_context(context)
    target_year_mass = official_context.groupby(["target", "year"], sort=True)["actual"].sum()
    rows: list[dict[str, object]] = []
    for action in action_catalog.loc[:, ACTION_CATALOG_COLUMNS].to_dict("records"):
        target = str(action["target"])
        year = int(action["year"])
        cohort = official_context.loc[
            official_context["target"].eq(target)
            & official_context["year_month"].eq(str(action["year_month"]))
        ].copy()
        denominator = float(target_year_mass.get((target, year), 0.0))
        actual_mass = float(cohort["actual"].sum())
        mass_share = actual_mass / denominator if denominator else 0.0
        high_wind = cohort.get("high_scada_wind", pd.Series(False, index=cohort.index)).fillna(False).astype(bool)
        loss = cohort["ficr_loss_value"] if "ficr_loss_value" in cohort else pd.Series(dtype=float)
        loss_denominator = float(loss.sum())
        winner, winner_score, disagreement = _family_cohort_diagnostics(core, cohort)
        rows.append(
            {
                **action,
                "official_rows": int(len(cohort)),
                "actual_mass": actual_mass,
                "target_year_actual_mass": denominator,
                "target_year_mass_share": mass_share,
                "mass_status": "eligible" if len(cohort) >= 100 and mass_share >= 0.01 else "insufficient_mass",
                "capacity_normalized_bias": float(cohort["signed_error_rate"].mean()) if len(cohort) else float("nan"),
                "over_actual_mass": float(cohort.loc[cohort["signed_error_rate"].gt(0), "actual"].sum()),
                "under_actual_mass": float(cohort.loc[cohort["signed_error_rate"].lt(0), "actual"].sum()),
                "ficr_loss_value": loss_denominator,
                "high_wind_actual_share": float(cohort.loc[high_wind, "actual"].sum() / actual_mass) if actual_mass else 0.0,
                "high_wind_ficr_loss_share": float(loss.loc[high_wind].sum() / loss_denominator) if loss_denominator else 0.0,
                "family_winner": winner,
                "family_winner_score": winner_score,
                "family_class_disagreement": disagreement,
            }
        )
    return pd.DataFrame(rows, columns=PEAK_ACTIONABILITY_COLUMNS)

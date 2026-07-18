from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from g3_external_version_a import load_g3a_catalog
from metrics_gbdt_v5 import reconcile_migration_delta, summarize_official_metrics
from validation_gbdt_v2 import CAPACITY_KWH


G3_TARGET = "kpx_group_3"
OOF_KEYS = ("target", "fold_id", "forecast_kst_dtm")
HARD_MONTHS = ("2023-11", "2024-01", "2024-12")
CONFIRMATORY_HARD_COHORTS = (
    "g3_2024_01",
    "g3_2024_12",
    "g3_anchor_high_output",
    "g3_native_gap_q90",
)
HIGH_OUTPUT_LOWER = 0.70
NATIVE_GAP_COLUMN = "gfs_ldaps_physical_gap"
ECMWF_SELECTION_ORDER = ("det", "enfo", "thermo")
ECMWF_BLOCKS = {
    "det": "ecmwf_det_g3",
    "enfo": "ecmwf_enfo_g3",
    "thermo": "ecmwf_thermo_g3",
}
ECMWF_FEATURE_COUNTS = {"det": 16, "enfo": 13, "thermo": 5}
DEFAULT_COMPONENT_THRESHOLDS = {
    "component_score_delta_min": 0.001,
    "hard_cohort_delta_min": -0.002,
    "volume_shift_abs_max": 0.05,
}


def _normalized_timestamp(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return parsed.astype("datetime64[us]")


def _fold_label(values: pd.Series) -> pd.Series:
    return values.astype(str).str.extract(r"(F[123])$", expand=False)


def _validated_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame")
    result = frame.copy(deep=True)
    for canonical, artifact_column in (
        ("actual", "actual_kwh"),
        ("prediction", "prediction_kwh"),
    ):
        if canonical not in result and artifact_column in result:
            result.rename(columns={artifact_column: canonical}, inplace=True)
    required = {*OOF_KEYS, "actual", "prediction"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    if set(result["target"].astype(str)) != {G3_TARGET}:
        raise ValueError(f"{label} must contain G3 rows only")
    result["forecast_kst_dtm"] = _normalized_timestamp(
        result["forecast_kst_dtm"]
    )
    if result.duplicated(list(OOF_KEYS)).any():
        raise ValueError(f"{label} contains duplicate OOF keys")
    for column in ("actual", "prediction"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if not np.isfinite(result[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{label} contains non-finite {column}")
    if "capacity" not in result:
        result["capacity"] = result["target"].map(CAPACITY_KWH)
    result["capacity"] = pd.to_numeric(result["capacity"], errors="coerce")
    if (
        not np.isfinite(result["capacity"].to_numpy(dtype=float)).all()
        or result["capacity"].le(0.0).any()
    ):
        raise ValueError(f"{label} contains invalid capacity")
    if result["prediction"].lt(0.0).any() or result["prediction"].gt(
        result["capacity"]
    ).any():
        raise ValueError(f"{label} violates the frozen clipping range")
    if _fold_label(result["fold_id"]).isna().any():
        raise ValueError(f"{label} contains invalid fold IDs")
    return result


def _aligned_oof(
    candidate_oof: pd.DataFrame, anchor_oof: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate = _validated_oof(candidate_oof, "candidate")
    anchor = _validated_oof(anchor_oof, "anchor")
    candidate.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    anchor.sort_values(list(OOF_KEYS), kind="stable", inplace=True)
    candidate.reset_index(drop=True, inplace=True)
    anchor.reset_index(drop=True, inplace=True)
    if not candidate.loc[:, OOF_KEYS].equals(anchor.loc[:, OOF_KEYS]):
        raise ValueError("candidate and anchor OOF keys differ")
    for column in ("actual", "capacity"):
        if not np.array_equal(
            candidate[column].to_numpy(dtype=float),
            anchor[column].to_numpy(dtype=float),
        ):
            raise ValueError(f"candidate and anchor {column} values differ")
    return candidate, anchor


def _metric_delta(
    candidate: pd.DataFrame, anchor: pd.DataFrame
) -> dict[str, float | int]:
    candidate_metrics = summarize_official_metrics(candidate)
    anchor_metrics = summarize_official_metrics(anchor)
    anchor_volume = float(anchor["prediction"].sum())
    if anchor_volume == 0.0:
        raise ValueError("anchor prediction volume is zero")
    official = anchor["actual"].ge(0.10 * anchor["capacity"])
    candidate_residual = (
        candidate.loc[official, "prediction"].to_numpy(dtype=float)
        - candidate.loc[official, "actual"].to_numpy(dtype=float)
    )
    anchor_residual = (
        anchor.loc[official, "prediction"].to_numpy(dtype=float)
        - anchor.loc[official, "actual"].to_numpy(dtype=float)
    )
    residual_correlation = float("nan")
    if (
        len(candidate_residual) >= 2
        and np.std(candidate_residual) > 0.0
        and np.std(anchor_residual) > 0.0
    ):
        residual_correlation = float(
            np.corrcoef(candidate_residual, anchor_residual)[0, 1]
        )
    return {
        "official_rows": int(candidate_metrics["official_eval_rows"]),
        "official_score": float(candidate_metrics["official_score"]),
        "official_score_anchor": float(anchor_metrics["official_score"]),
        "official_score_delta": float(
            candidate_metrics["official_score"]
            - anchor_metrics["official_score"]
        ),
        "one_minus_nmae": float(candidate_metrics["official_one_minus_nmae"]),
        "one_minus_nmae_anchor": float(
            anchor_metrics["official_one_minus_nmae"]
        ),
        "one_minus_nmae_delta": float(
            candidate_metrics["official_one_minus_nmae"]
            - anchor_metrics["official_one_minus_nmae"]
        ),
        "ficr": float(candidate_metrics["official_ficr"]),
        "ficr_anchor": float(anchor_metrics["official_ficr"]),
        "ficr_delta": float(
            candidate_metrics["official_ficr"] - anchor_metrics["official_ficr"]
        ),
        "ficr_migration_delta": reconcile_migration_delta(anchor, candidate),
        "official_residual_correlation": residual_correlation,
        "prediction_volume_shift": float(
            candidate["prediction"].sum() / anchor_volume - 1.0
        ),
        "candidate_boundary_count": int(
            (
                candidate["prediction"].eq(0.0)
                | candidate["prediction"].eq(candidate["capacity"])
            ).sum()
        ),
        "anchor_boundary_count": int(
            (
                anchor["prediction"].eq(0.0)
                | anchor["prediction"].eq(anchor["capacity"])
            ).sum()
        ),
    }


def component_metrics(
    candidate_oof: pd.DataFrame, anchor_oof: pd.DataFrame
) -> pd.DataFrame:
    """Return descriptive per-fold deltas on an exact G3 OOF population."""

    candidate, anchor = _aligned_oof(candidate_oof, anchor_oof)
    rows: list[dict[str, object]] = []
    labels = _fold_label(candidate["fold_id"])
    for fold in ("F1", "F2", "F3"):
        mask = labels.eq(fold)
        if not mask.any():
            continue
        rows.append(
            {
                "fold_id": fold,
                **_metric_delta(candidate.loc[mask], anchor.loc[mask]),
            }
        )
    return pd.DataFrame(rows)


def pooled_metrics_on_folds(
    candidate_oof: pd.DataFrame,
    anchor_oof: pd.DataFrame,
    folds: Sequence[str],
) -> dict[str, float | int | list[str]]:
    """Recompute official metrics after concatenating the requested OOF rows."""

    requested = tuple(str(fold) for fold in folds)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("folds must be a non-empty unique sequence")
    if not set(requested).issubset({"F1", "F2", "F3"}):
        raise ValueError("folds contain an unsupported fold")
    candidate, anchor = _aligned_oof(candidate_oof, anchor_oof)
    labels = _fold_label(candidate["fold_id"])
    observed = set(labels)
    missing = sorted(set(requested).difference(observed))
    if missing:
        raise ValueError(f"evaluation rows are missing folds: {missing}")
    mask = labels.isin(requested)
    return {
        "folds": list(requested),
        **_metric_delta(candidate.loc[mask], anchor.loc[mask]),
    }


def hard_cohort_metrics(
    candidate_oof: pd.DataFrame,
    anchor_oof: pd.DataFrame,
    *,
    history_folds: Sequence[str],
    evaluation_folds: Sequence[str],
) -> pd.DataFrame:
    """Evaluate frozen G3 cohorts with the native-gap threshold fit on history."""

    history = tuple(str(fold) for fold in history_folds)
    evaluation = tuple(str(fold) for fold in evaluation_folds)
    if not history or not evaluation:
        raise ValueError("hard cohorts require history and evaluation folds")
    if set(history).intersection(evaluation):
        raise ValueError("hard-cohort history cannot include an evaluation fold")
    if not set((*history, *evaluation)).issubset({"F1", "F2", "F3"}):
        raise ValueError("hard cohorts contain an unsupported fold")
    candidate, anchor = _aligned_oof(candidate_oof, anchor_oof)
    labels = _fold_label(anchor["fold_id"])
    observed = set(labels)
    missing = sorted(set((*history, *evaluation)).difference(observed))
    if missing:
        raise ValueError(f"hard-cohort rows are missing folds: {missing}")
    evaluation_mask = labels.isin(evaluation)
    timestamps = pd.to_datetime(anchor["forecast_kst_dtm"], errors="raise")
    cohorts: list[tuple[str, str, pd.Series, dict[str, object]]] = []
    for year_month in HARD_MONTHS:
        month_mask = timestamps.dt.strftime("%Y-%m").eq(year_month)
        if year_month != "2023-11":
            month_mask &= evaluation_mask
        cohorts.append(
            (
                f"g3_{year_month.replace('-', '_')}",
                "year_month",
                month_mask,
                {"year_month": year_month},
            )
        )
    high_output = anchor["prediction"].div(anchor["capacity"]).ge(
        HIGH_OUTPUT_LOWER
    )
    cohorts.append(
        (
            "g3_anchor_high_output",
            "anchor_predicted_cf",
            evaluation_mask & high_output,
            {"lower": HIGH_OUTPUT_LOWER},
        )
    )
    if NATIVE_GAP_COLUMN not in anchor or NATIVE_GAP_COLUMN not in candidate:
        raise ValueError(f"hard cohorts require {NATIVE_GAP_COLUMN}")
    anchor_gap = pd.to_numeric(anchor[NATIVE_GAP_COLUMN], errors="coerce")
    candidate_gap = pd.to_numeric(candidate[NATIVE_GAP_COLUMN], errors="coerce")
    if (
        not np.isfinite(anchor_gap.to_numpy(dtype=float)).all()
        or not np.array_equal(
            anchor_gap.to_numpy(dtype=float), candidate_gap.to_numpy(dtype=float)
        )
    ):
        raise ValueError("candidate and anchor native-gap values differ")
    threshold = float(anchor_gap.loc[labels.isin(history)].quantile(0.90))
    if not np.isfinite(threshold):
        raise ValueError("native-gap history q90 is unavailable")
    cohorts.append(
        (
            "g3_native_gap_q90",
            "history_quantile",
            evaluation_mask & anchor_gap.ge(threshold),
            {"threshold": threshold, "quantile": 0.90},
        )
    )

    rows: list[dict[str, object]] = []
    for cohort_id, kind, mask, metadata in cohorts:
        selected_candidate = candidate.loc[mask]
        selected_anchor = anchor.loc[mask]
        metrics = (
            _metric_delta(selected_candidate, selected_anchor)
            if mask.any()
            else {
                "official_rows": 0,
                "official_score_delta": float("nan"),
                "ficr_delta": float("nan"),
                "one_minus_nmae_delta": float("nan"),
            }
        )
        rows.append(
            {
                "cohort_id": cohort_id,
                "kind": kind,
                "history_folds": "|".join(history),
                "evaluation_folds": "|".join(evaluation),
                "row_count": int(mask.sum()),
                **metadata,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def select_forward_ecmwf(
    candidate_oof: Mapping[str, pd.DataFrame],
    anchor_oof: pd.DataFrame,
    evaluation_fold: str,
    metadata: Mapping[str, Mapping[str, int]],
) -> str | None:
    """Select an ECMWF block using only the permitted pooled history rows."""

    history_by_stage = {
        "F2": ("F1",),
        "F3": ("F1", "F2"),
        "FINAL": ("F1", "F2", "F3"),
    }
    try:
        history = history_by_stage[str(evaluation_fold)]
    except KeyError as error:
        raise ValueError("evaluation_fold must be F2, F3, or FINAL") from error
    if set(candidate_oof) != set(ECMWF_SELECTION_ORDER):
        raise ValueError("ECMWF selection requires det, enfo, and thermo candidates")
    if set(metadata) != set(ECMWF_SELECTION_ORDER):
        raise ValueError("ECMWF selection metadata is incomplete")
    rows: list[dict[str, object]] = []
    for candidate_id in ECMWF_SELECTION_ORDER:
        candidate_metadata = metadata[candidate_id]
        if set(candidate_metadata) != {"feature_count", "catalog_order"}:
            raise ValueError(f"{candidate_id} selection metadata is invalid")
        metrics = pooled_metrics_on_folds(
            candidate_oof[candidate_id], anchor_oof, history
        )
        rows.append(
            {
                "candidate": candidate_id,
                "official_score_delta": metrics["official_score_delta"],
                "ficr_delta": metrics["ficr_delta"],
                "feature_count": int(candidate_metadata["feature_count"]),
                "catalog_order": int(candidate_metadata["catalog_order"]),
            }
        )
    pooled = pd.DataFrame(rows)
    selectable = pooled.loc[pooled["official_score_delta"].gt(0.0)].copy()
    if selectable.empty:
        return None
    ordered = selectable.sort_values(
        ["official_score_delta", "ficr_delta", "feature_count", "catalog_order"],
        ascending=[False, False, True, True],
        kind="stable",
    )
    return str(ordered.iloc[0]["candidate"])


def component_gate(
    row: Mapping[str, object],
    thresholds: Mapping[str, object] = DEFAULT_COMPONENT_THRESHOLDS,
) -> str:
    """Apply the frozen LGB atomic component gate in deterministic order."""

    required = (
        "pooled_score_delta",
        "pooled_ficr_delta",
        "f2_score_delta",
        "f3_score_delta",
        "worst_hard_cohort_delta",
        "volume_shift",
    )
    try:
        values = {key: float(row[key]) for key in required}
        score_min = float(thresholds["component_score_delta_min"])
        cohort_min = float(thresholds["hard_cohort_delta_min"])
        volume_max = float(thresholds["volume_shift_abs_max"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("component gate input is incomplete") from error
    if not np.isfinite([*values.values(), score_min, cohort_min, volume_max]).all():
        raise ValueError("component gate values must be finite")
    if values["pooled_score_delta"] < score_min:
        return "FAIL_POOLED_SCORE"
    if values["pooled_ficr_delta"] <= 0.0:
        return "FAIL_POOLED_FICR"
    if values["f2_score_delta"] < 0.0 or values["f3_score_delta"] < 0.0:
        return "FAIL_CONFIRMATORY_DIRECTION"
    if values["worst_hard_cohort_delta"] < cohort_min:
        return "FAIL_HARD_COHORT"
    if abs(values["volume_shift"]) > volume_max:
        return "FAIL_VOLUME_SHIFT"
    return "PASS"


def compare_replay_and_actual(
    candidate_oof: pd.DataFrame,
    replay_oof: pd.DataFrame,
    actual_anchor_oof: pd.DataFrame,
    *,
    folds: Sequence[str],
) -> dict[str, object]:
    """Compare one candidate against replay and the actual incumbent on one key set."""

    versus_actual = pooled_metrics_on_folds(candidate_oof, actual_anchor_oof, folds)
    versus_replay = pooled_metrics_on_folds(candidate_oof, replay_oof, folds)
    return {
        "folds": list(folds),
        **{
            f"vs_actual_{key}": value
            for key, value in versus_actual.items()
            if key != "folds"
        },
        **{
            f"vs_replay_{key}": value
            for key, value in versus_replay.items()
            if key != "folds"
        },
    }


def replay_actual_gate(
    comparison: Mapping[str, object], replay_state: str
) -> str:
    """Enforce the actual-incumbent floor and compatibility replay comparison."""

    state = str(replay_state)
    if state not in {"EXACT_REPLAY", "COMPATIBILITY_REPLAY"}:
        return "BLOCKED_REPLAY"
    try:
        actual_delta = float(comparison["vs_actual_official_score_delta"])
        replay_delta = float(comparison["vs_replay_official_score_delta"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("replay/actual comparison is incomplete") from error
    if not np.isfinite([actual_delta, replay_delta]).all():
        raise ValueError("replay/actual score deltas must be finite")
    if actual_delta <= 0.0:
        return "FAIL_ACTUAL_ANCHOR_COMPARISON"
    if state == "COMPATIBILITY_REPLAY" and replay_delta <= 0.0:
        return "FAIL_REPLAY_COMPARISON"
    return "PASS_EXACT_REPLAY" if state == "EXACT_REPLAY" else "COMPATIBILITY_ONLY"


def evaluate_atomic_phase(
    candidate_oof: Mapping[str, pd.DataFrame],
    replay_oof: pd.DataFrame,
    actual_anchor_oof: pd.DataFrame,
    *,
    candidate_blocks: Mapping[str, str],
    candidate_schema_hashes: Mapping[str, str],
    replay_state: str,
    output_root: Path,
    thresholds: Mapping[str, object] = DEFAULT_COMPONENT_THRESHOLDS,
) -> dict[str, Path]:
    """Evaluate all atomic candidates and publish forward selection evidence."""

    if set(candidate_oof) != set(candidate_blocks):
        raise ValueError("candidate OOF and block mappings differ")
    if set(candidate_oof) != set(candidate_schema_hashes):
        raise ValueError("candidate OOF and schema hash mappings differ")
    if len(candidate_oof) != 6 or len(set(candidate_blocks.values())) != 6:
        raise ValueError("atomic evaluation requires six disjoint candidates")
    atomic_rows: list[dict[str, object]] = []
    for catalog_order, (run_id, block_id) in enumerate(candidate_blocks.items()):
        candidate = candidate_oof[run_id]
        fold_metrics = component_metrics(candidate, actual_anchor_oof).set_index(
            "fold_id"
        )
        if not {"F1", "F2", "F3"}.issubset(fold_metrics.index):
            raise ValueError(f"{run_id} lacks the frozen three-fold OOF evidence")
        comparison = compare_replay_and_actual(
            candidate,
            replay_oof,
            actual_anchor_oof,
            folds=("F2", "F3"),
        )
        hard = pd.concat(
            [
                hard_cohort_metrics(
                    candidate,
                    actual_anchor_oof,
                    history_folds=("F1",),
                    evaluation_folds=("F2",),
                ).assign(stage="F2"),
                hard_cohort_metrics(
                    candidate,
                    actual_anchor_oof,
                    history_folds=("F1", "F2"),
                    evaluation_folds=("F3",),
                ).assign(stage="F3"),
            ],
            ignore_index=True,
        )
        confirmatory_hard = hard.loc[
            hard["cohort_id"].isin(CONFIRMATORY_HARD_COHORTS)
        ]
        hard_evidence = confirmatory_hard.groupby(
            "cohort_id", sort=True
        )["row_count"].sum()
        evidence_complete = bool(
            set(hard_evidence.index) == set(CONFIRMATORY_HARD_COHORTS)
            and hard_evidence.gt(0).all()
        )
        finite_hard = pd.to_numeric(
            confirmatory_hard.loc[
                confirmatory_hard["row_count"].gt(0), "official_score_delta"
            ],
            errors="coerce",
        )
        finite_hard = finite_hard.loc[np.isfinite(finite_hard)]
        worst_hard = (
            float(finite_hard.min())
            if evidence_complete and not finite_hard.empty
            else float("-inf")
        )
        gate_input = {
            "pooled_score_delta": comparison["vs_actual_official_score_delta"],
            "pooled_ficr_delta": comparison["vs_actual_ficr_delta"],
            "f2_score_delta": fold_metrics.loc["F2", "official_score_delta"],
            "f3_score_delta": fold_metrics.loc["F3", "official_score_delta"],
            "worst_hard_cohort_delta": worst_hard,
            "volume_shift": comparison["vs_actual_prediction_volume_shift"],
        }
        gate = (
            component_gate(gate_input, thresholds)
            if evidence_complete
            else "FAIL_HARD_COHORT_EVIDENCE"
        )
        replay_comparison = replay_actual_gate(comparison, replay_state)
        hard_delta_columns: dict[str, float] = {}
        for cohort_id, part in hard.loc[hard["row_count"].gt(0)].groupby(
            "cohort_id", sort=True
        ):
            values = pd.to_numeric(part["official_score_delta"], errors="coerce")
            values = values.loc[np.isfinite(values)]
            hard_delta_columns[f"hard_{cohort_id}_delta"] = (
                float(values.min()) if not values.empty else float("nan")
            )
        atomic_rows.append(
            {
                "run_id": run_id,
                "block_id": block_id,
                "catalog_order": catalog_order,
                "schema_hash": str(candidate_schema_hashes[run_id]),
                "replay_state": str(replay_state),
                "replay_comparison": replay_comparison,
                "component_gate": gate,
                "pooled_score_delta": gate_input["pooled_score_delta"],
                "pooled_ficr_delta": gate_input["pooled_ficr_delta"],
                "pooled_one_minus_nmae_delta": comparison[
                    "vs_actual_one_minus_nmae_delta"
                ],
                "f2_score_delta": gate_input["f2_score_delta"],
                "f3_score_delta": gate_input["f3_score_delta"],
                "worst_hard_cohort_delta": worst_hard,
                "hard_cohort_evidence_complete": evidence_complete,
                "volume_shift": gate_input["volume_shift"],
                "ficr_migration_delta": comparison[
                    "vs_actual_ficr_migration_delta"
                ],
                "official_residual_correlation": comparison[
                    "vs_actual_official_residual_correlation"
                ],
                "vs_replay_score_delta": comparison[
                    "vs_replay_official_score_delta"
                ],
                **hard_delta_columns,
            }
        )
    atomic = pd.DataFrame(atomic_rows)

    ecmwf_runs = {
        short_id: next(
            (
                run_id
                for run_id, block_id in candidate_blocks.items()
                if block_id == ECMWF_BLOCKS[short_id]
            ),
            None,
        )
        for short_id in ECMWF_SELECTION_ORDER
    }
    if any(run_id is None for run_id in ecmwf_runs.values()):
        raise ValueError("atomic evaluation lacks a frozen ECMWF block")
    eligible_to_open = atomic.loc[
        atomic["block_id"].isin(ECMWF_BLOCKS.values())
        & atomic["component_gate"].eq("PASS")
        & atomic["replay_comparison"].isin(
            ["PASS_EXACT_REPLAY", "COMPATIBILITY_ONLY"]
        )
    ]
    selection_rows: list[dict[str, object]] = []
    history_by_stage = {
        "F2": ("F1",),
        "F3": ("F1", "F2"),
        "FINAL": ("F1", "F2", "F3"),
    }
    for stage, history in history_by_stage.items():
        selected_short: str | None = None
        if not eligible_to_open.empty:
            selected_short = select_forward_ecmwf(
                {
                    short_id: candidate_oof[str(run_id)]
                    for short_id, run_id in ecmwf_runs.items()
                },
                actual_anchor_oof,
                stage,
                {
                    short_id: {
                        "feature_count": ECMWF_FEATURE_COUNTS[short_id],
                        "catalog_order": index,
                    }
                    for index, short_id in enumerate(ECMWF_SELECTION_ORDER)
                },
            )
        selected_run = (
            str(ecmwf_runs[selected_short]) if selected_short is not None else ""
        )
        selection_metrics = (
            pooled_metrics_on_folds(
                candidate_oof[selected_run], actual_anchor_oof, history
            )
            if selected_run
            else {}
        )
        selection_rows.append(
            {
                "evaluation_fold": stage,
                "history_folds": "|".join(history),
                "selected_candidate": selected_run,
                "selected_block": (
                    ECMWF_BLOCKS[selected_short] if selected_short else ""
                ),
                "selected_schema_hash": (
                    str(candidate_schema_hashes[selected_run]) if selected_run else ""
                ),
                "history_official_score_delta": selection_metrics.get(
                    "official_score_delta", float("nan")
                ),
                "history_ficr_delta": selection_metrics.get(
                    "ficr_delta", float("nan")
                ),
                "feature_count": (
                    ECMWF_FEATURE_COUNTS[selected_short] if selected_short else 0
                ),
                "catalog_order": (
                    ECMWF_SELECTION_ORDER.index(selected_short)
                    if selected_short
                    else -1
                ),
            }
        )
    selections = pd.DataFrame(selection_rows)
    analysis_root = Path(output_root) / "reports" / "analysis_runs"
    analysis_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "atomic_metrics": analysis_root
        / "gbdt_g3_version_a_atomic_metrics.csv",
        "forward_selection": analysis_root
        / "gbdt_g3_version_a_forward_selection.csv",
    }
    atomic.to_csv(paths["atomic_metrics"], index=False, lineterminator="\n")
    selections.to_csv(
        paths["forward_selection"], index=False, lineterminator="\n"
    )
    return paths


def _full_oof_hard_summary(
    candidate_oof: pd.DataFrame,
    actual_anchor_oof: pd.DataFrame,
) -> tuple[bool, float, dict[str, float]]:
    candidate, anchor = _aligned_oof(candidate_oof, actual_anchor_oof)
    candidate_eval = _fold_subset(candidate, ("F2", "F3"), "candidate")
    evidence_complete, worst, deltas = _interaction_hard_summary(
        candidate_eval, anchor
    )
    labels = _fold_label(anchor["fold_id"])
    timestamps = pd.to_datetime(anchor["forecast_kst_dtm"], errors="raise")
    discovery = labels.eq("F1") & timestamps.dt.strftime("%Y-%m").eq(
        "2023-11"
    )
    deltas["hard_g3_2023_11_delta"] = (
        float(
            _metric_delta(candidate.loc[discovery], anchor.loc[discovery])[
                "official_score_delta"
            ]
        )
        if discovery.any()
        else float("nan")
    )
    return evidence_complete, worst, deltas


def evaluate_package_phase(
    package_oof: Mapping[str, pd.DataFrame],
    replay_oof: pd.DataFrame,
    actual_anchor_oof: pd.DataFrame,
    enfo_survivor_oof: pd.DataFrame,
    *,
    package_blocks: Mapping[str, Sequence[str]],
    package_schema_hashes: Mapping[str, str],
    replay_state: str,
    output_root: Path,
    thresholds: Mapping[str, object] = DEFAULT_COMPONENT_THRESHOLDS,
) -> dict[str, Path]:
    """Evaluate the three predefined package controls on confirmation rows."""

    if set(package_oof) != set(package_blocks):
        raise ValueError("package OOF and block mappings differ")
    if set(package_oof) != set(package_schema_hashes):
        raise ValueError("package OOF and schema hash mappings differ")
    if len(package_oof) != 3:
        raise ValueError("package evaluation requires three predefined controls")
    rows: list[dict[str, object]] = []
    for catalog_order, (run_id, blocks) in enumerate(package_blocks.items()):
        candidate = package_oof[run_id]
        folds = component_metrics(candidate, actual_anchor_oof).set_index(
            "fold_id"
        )
        if set(folds.index) != {"F1", "F2", "F3"}:
            raise ValueError(f"{run_id} lacks the frozen three-fold OOF evidence")
        comparison = compare_replay_and_actual(
            candidate,
            replay_oof,
            actual_anchor_oof,
            folds=("F2", "F3"),
        )
        versus_enfo = pooled_metrics_on_folds(
            candidate,
            enfo_survivor_oof,
            ("F2", "F3"),
        )
        evidence_complete, worst_hard, hard_deltas = _full_oof_hard_summary(
            candidate, actual_anchor_oof
        )
        gate_input = {
            "pooled_score_delta": comparison[
                "vs_actual_official_score_delta"
            ],
            "pooled_ficr_delta": comparison["vs_actual_ficr_delta"],
            "f2_score_delta": folds.loc["F2", "official_score_delta"],
            "f3_score_delta": folds.loc["F3", "official_score_delta"],
            "worst_hard_cohort_delta": worst_hard,
            "volume_shift": comparison["vs_actual_prediction_volume_shift"],
        }
        package_gate = (
            component_gate(gate_input, thresholds)
            if evidence_complete
            else "FAIL_HARD_COHORT_EVIDENCE"
        )
        rows.append(
            {
                "run_id": run_id,
                "blocks": "|".join(str(block) for block in blocks),
                "catalog_order": catalog_order,
                "schema_hash": str(package_schema_hashes[run_id]),
                "replay_state": str(replay_state),
                "replay_comparison": replay_actual_gate(
                    comparison, replay_state
                ),
                "package_gate": package_gate,
                "pooled_score_delta": gate_input["pooled_score_delta"],
                "pooled_ficr_delta": gate_input["pooled_ficr_delta"],
                "pooled_one_minus_nmae_delta": comparison[
                    "vs_actual_one_minus_nmae_delta"
                ],
                "f2_score_delta": gate_input["f2_score_delta"],
                "f3_score_delta": gate_input["f3_score_delta"],
                "worst_hard_cohort_delta": worst_hard,
                "hard_cohort_evidence_complete": evidence_complete,
                "volume_shift": gate_input["volume_shift"],
                "ficr_migration_delta": comparison[
                    "vs_actual_ficr_migration_delta"
                ],
                "official_residual_correlation": comparison[
                    "vs_actual_official_residual_correlation"
                ],
                "vs_replay_score_delta": comparison[
                    "vs_replay_official_score_delta"
                ],
                "vs_enfo_score_delta": versus_enfo["official_score_delta"],
                "vs_enfo_ficr_delta": versus_enfo["ficr_delta"],
                "vs_enfo_one_minus_nmae_delta": versus_enfo[
                    "one_minus_nmae_delta"
                ],
                "vs_enfo_volume_shift": versus_enfo[
                    "prediction_volume_shift"
                ],
                **hard_deltas,
            }
        )
    analysis_root = Path(output_root) / "reports" / "analysis_runs"
    analysis_root.mkdir(parents=True, exist_ok=True)
    path = analysis_root / "gbdt_g3_version_a_package_metrics.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    return {"package_metrics": path}


def _fold_subset(frame: pd.DataFrame, folds: Sequence[str], label: str) -> pd.DataFrame:
    validated = _validated_oof(frame, label)
    mask = _fold_label(validated["fold_id"]).isin(tuple(folds))
    return validated.loc[mask].copy()


def _nested_interaction_evidence(
    nested_evidence: pd.DataFrame,
) -> pd.DataFrame:
    if not isinstance(nested_evidence, pd.DataFrame):
        raise TypeError("nested evidence must be a DataFrame")
    required = {
        "evaluation_fold",
        "history_folds",
        "selected_block",
        "selected_schema_hash",
    }
    missing = required.difference(nested_evidence.columns)
    if missing:
        raise ValueError(f"nested evidence is missing: {sorted(missing)}")
    selected = nested_evidence.loc[
        nested_evidence["evaluation_fold"].astype(str).isin(("F2", "F3"))
    ].copy()
    counts = selected["evaluation_fold"].astype(str).value_counts()
    if counts.to_dict() != {"F2": 1, "F3": 1}:
        raise ValueError("nested evidence requires exactly one F2 and F3 row")
    selected.set_index("evaluation_fold", inplace=True)
    expected_history = {"F2": "F1", "F3": "F1|F2"}
    for fold, expected in expected_history.items():
        observed = str(selected.loc[fold, "history_folds"])
        if observed != expected:
            suffix = "F1 only" if fold == "F2" else "pooled F1|F2 only"
            raise ValueError(f"{fold} interaction selection must use {suffix}")
        block = str(selected.loc[fold, "selected_block"])
        if block not in ECMWF_BLOCKS.values():
            raise ValueError(f"{fold} interaction selection block is invalid")
        schema_hash = str(selected.loc[fold, "selected_schema_hash"])
        if re.fullmatch(r"[0-9a-f]{64}", schema_hash) is None:
            raise ValueError(f"{fold} selected schema hash is invalid")
    return selected


def _interaction_hard_summary(
    candidate_oof: pd.DataFrame,
    actual_anchor_oof: pd.DataFrame,
) -> tuple[bool, float, dict[str, float]]:
    candidate = _validated_oof(candidate_oof, "interaction")
    anchor_full = _validated_oof(actual_anchor_oof, "anchor")
    anchor_eval = _fold_subset(anchor_full, ("F2", "F3"), "anchor")
    candidate, anchor_eval = _aligned_oof(candidate, anchor_eval)
    labels = _fold_label(anchor_eval["fold_id"])
    full_labels = _fold_label(anchor_full["fold_id"])
    timestamps = pd.to_datetime(anchor_eval["forecast_kst_dtm"], errors="raise")
    if NATIVE_GAP_COLUMN not in candidate or NATIVE_GAP_COLUMN not in anchor_full:
        raise ValueError(f"hard cohorts require {NATIVE_GAP_COLUMN}")
    candidate_gap = pd.to_numeric(candidate[NATIVE_GAP_COLUMN], errors="coerce")
    eval_gap = pd.to_numeric(anchor_eval[NATIVE_GAP_COLUMN], errors="coerce")
    full_gap = pd.to_numeric(anchor_full[NATIVE_GAP_COLUMN], errors="coerce")
    if (
        not np.isfinite(candidate_gap.to_numpy(dtype=float)).all()
        or not np.isfinite(full_gap.to_numpy(dtype=float)).all()
        or not np.array_equal(
            candidate_gap.to_numpy(dtype=float),
            eval_gap.to_numpy(dtype=float),
        )
    ):
        raise ValueError("candidate and anchor native-gap values differ")
    f2_threshold = float(full_gap.loc[full_labels.eq("F1")].quantile(0.90))
    f3_threshold = float(
        full_gap.loc[full_labels.isin(("F1", "F2"))].quantile(0.90)
    )
    if not np.isfinite([f2_threshold, f3_threshold]).all():
        raise ValueError("native-gap history q90 is unavailable")
    masks = {
        "g3_2024_01": labels.eq("F2")
        & timestamps.dt.strftime("%Y-%m").eq("2024-01"),
        "g3_2024_12": labels.eq("F3")
        & timestamps.dt.strftime("%Y-%m").eq("2024-12"),
        "g3_anchor_high_output": anchor_eval["prediction"]
        .div(anchor_eval["capacity"])
        .ge(HIGH_OUTPUT_LOWER),
        "g3_native_gap_q90": (
            (labels.eq("F2") & eval_gap.ge(f2_threshold))
            | (labels.eq("F3") & eval_gap.ge(f3_threshold))
        ),
    }
    deltas: dict[str, float] = {"hard_g3_2023_11_delta": float("nan")}
    complete = True
    finite: list[float] = []
    for cohort_id in CONFIRMATORY_HARD_COHORTS:
        mask = masks[cohort_id]
        complete = complete and bool(mask.any())
        value = float("nan")
        if mask.any():
            value = float(
                _metric_delta(candidate.loc[mask], anchor_eval.loc[mask])[
                    "official_score_delta"
                ]
            )
            if np.isfinite(value):
                finite.append(value)
        deltas[f"hard_{cohort_id}_delta"] = value
    evidence_complete = bool(complete and len(finite) == len(masks))
    worst = min(finite) if evidence_complete else float("-inf")
    return evidence_complete, float(worst), deltas


def evaluate_interaction_phase(
    interaction_oof: pd.DataFrame,
    replay_oof: pd.DataFrame,
    actual_anchor_oof: pd.DataFrame,
    enfo_survivor_oof: pd.DataFrame,
    *,
    run_id: str,
    schema_hash: str,
    nested_evidence: pd.DataFrame,
    replay_state: str,
    output_root: Path,
    thresholds: Mapping[str, object] = DEFAULT_COMPONENT_THRESHOLDS,
) -> dict[str, Path]:
    """Evaluate one forward-selected F2/F3 interaction artifact."""

    candidate = _validated_oof(interaction_oof, "interaction")
    candidate_folds = set(_fold_label(candidate["fold_id"]))
    if candidate_folds != {"F2", "F3"}:
        raise ValueError("interaction artifact must be F2/F3-only")
    if re.fullmatch(r"[0-9a-f]{64}", str(schema_hash)) is None:
        raise ValueError("interaction schema hash is invalid")
    nested = _nested_interaction_evidence(nested_evidence)
    anchor_eval = _fold_subset(actual_anchor_oof, ("F2", "F3"), "anchor")
    replay_eval = _fold_subset(replay_oof, ("F2", "F3"), "replay")
    enfo_eval = _fold_subset(
        enfo_survivor_oof, ("F2", "F3"), "ENFO survivor"
    )
    folds = component_metrics(candidate, anchor_eval).set_index("fold_id")
    if set(folds.index) != {"F2", "F3"}:
        raise ValueError("interaction artifact lacks F2/F3 evidence")
    comparison = compare_replay_and_actual(
        candidate,
        replay_eval,
        anchor_eval,
        folds=("F2", "F3"),
    )
    versus_enfo = pooled_metrics_on_folds(
        candidate,
        enfo_eval,
        ("F2", "F3"),
    )
    evidence_complete, worst_hard, hard_deltas = _interaction_hard_summary(
        candidate, actual_anchor_oof
    )
    gate_input = {
        "pooled_score_delta": comparison["vs_actual_official_score_delta"],
        "pooled_ficr_delta": comparison["vs_actual_ficr_delta"],
        "f2_score_delta": folds.loc["F2", "official_score_delta"],
        "f3_score_delta": folds.loc["F3", "official_score_delta"],
        "worst_hard_cohort_delta": worst_hard,
        "volume_shift": comparison["vs_actual_prediction_volume_shift"],
    }
    interaction_gate = (
        component_gate(gate_input, thresholds)
        if evidence_complete
        else "FAIL_HARD_COHORT_EVIDENCE"
    )
    row = {
        "run_id": str(run_id),
        "schema_hash": str(schema_hash),
        "replay_state": str(replay_state),
        "replay_comparison": replay_actual_gate(comparison, replay_state),
        "interaction_gate": interaction_gate,
        "pooled_score_delta": gate_input["pooled_score_delta"],
        "pooled_ficr_delta": gate_input["pooled_ficr_delta"],
        "pooled_one_minus_nmae_delta": comparison[
            "vs_actual_one_minus_nmae_delta"
        ],
        "f2_score_delta": gate_input["f2_score_delta"],
        "f3_score_delta": gate_input["f3_score_delta"],
        "worst_hard_cohort_delta": worst_hard,
        "hard_cohort_evidence_complete": evidence_complete,
        "volume_shift": gate_input["volume_shift"],
        "ficr_migration_delta": comparison["vs_actual_ficr_migration_delta"],
        "official_residual_correlation": comparison[
            "vs_actual_official_residual_correlation"
        ],
        "vs_replay_score_delta": comparison[
            "vs_replay_official_score_delta"
        ],
        "vs_enfo_score_delta": versus_enfo["official_score_delta"],
        "vs_enfo_ficr_delta": versus_enfo["ficr_delta"],
        "vs_enfo_one_minus_nmae_delta": versus_enfo[
            "one_minus_nmae_delta"
        ],
        "vs_enfo_volume_shift": versus_enfo["prediction_volume_shift"],
        **{
            f"{fold.lower()}_history_folds": str(
                nested.loc[fold, "history_folds"]
            )
            for fold in ("F2", "F3")
        },
        **{
            f"{fold.lower()}_selected_block": str(
                nested.loc[fold, "selected_block"]
            )
            for fold in ("F2", "F3")
        },
        **{
            f"{fold.lower()}_selected_schema_hash": str(
                nested.loc[fold, "selected_schema_hash"]
            )
            for fold in ("F2", "F3")
        },
        **hard_deltas,
    }
    analysis_root = Path(output_root) / "reports" / "analysis_runs"
    analysis_root.mkdir(parents=True, exist_ok=True)
    path = analysis_root / "gbdt_g3_version_a_interaction_metrics.csv"
    pd.DataFrame([row]).to_csv(path, index=False, lineterminator="\n")
    return {"interaction_metrics": path}


def attach_native_gap(oof: pd.DataFrame, gap_rows: pd.DataFrame) -> pd.DataFrame:
    """Attach the frozen physical GFS-LDAPS gap to OOF rows by exact stage keys."""

    if not isinstance(oof, pd.DataFrame) or not isinstance(gap_rows, pd.DataFrame):
        raise TypeError("OOF and native-gap rows must be DataFrames")
    required_oof = {"target", "fold_id", "forecast_kst_dtm"}
    missing_oof = required_oof.difference(oof.columns)
    if missing_oof:
        raise ValueError(f"OOF native-gap keys are missing: {sorted(missing_oof)}")
    gap = gap_rows.copy(deep=True)
    if "fold_id" not in gap and "fold" in gap:
        gap.rename(columns={"fold": "fold_id"}, inplace=True)
    if NATIVE_GAP_COLUMN not in gap:
        if "uv_gap" not in gap:
            raise ValueError(f"native-gap rows require {NATIVE_GAP_COLUMN}")
        gap.rename(columns={"uv_gap": NATIVE_GAP_COLUMN}, inplace=True)
    required_gap = {*required_oof, NATIVE_GAP_COLUMN}
    missing_gap = required_gap.difference(gap.columns)
    if missing_gap:
        raise ValueError(f"native-gap rows are missing: {sorted(missing_gap)}")
    working = oof.copy(deep=True)
    working["forecast_kst_dtm"] = _normalized_timestamp(
        working["forecast_kst_dtm"]
    )
    working["_fold_label"] = _fold_label(working["fold_id"])
    gap["forecast_kst_dtm"] = _normalized_timestamp(gap["forecast_kst_dtm"])
    gap["_fold_label"] = _fold_label(gap["fold_id"])
    gap = gap.loc[
        gap["target"].astype(str).eq(G3_TARGET),
        ["target", "forecast_kst_dtm", "_fold_label", NATIVE_GAP_COLUMN],
    ].copy()
    join_keys = ["target", "forecast_kst_dtm", "_fold_label"]
    if gap.duplicated(join_keys).any():
        raise ValueError("native-gap rows contain duplicate OOF keys")
    working.drop(columns=[NATIVE_GAP_COLUMN], errors="ignore", inplace=True)
    result = working.merge(
        gap,
        on=join_keys,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if result[NATIVE_GAP_COLUMN].isna().any():
        raise ValueError("native-gap rows do not cover every OOF key")
    result.drop(columns="_fold_label", inplace=True)
    return result


def _read_frame(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return (
        pd.read_parquet(path)
        if path.suffix.lower() == ".parquet"
        else pd.read_csv(path, encoding="utf-8-sig")
    )


def _candidate_schema_hash(path: Path) -> str:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must contain a config object")
    value: object = payload.get(
        "feature_schema_hash",
        payload.get("source_feature_schema_hash", payload.get("schema_hash")),
    )
    if value is None:
        hashes = payload.get("feature_schema_hashes")
        if isinstance(hashes, Mapping):
            value = hashes.get(G3_TARGET)
    result = str(value or "")
    if re.fullmatch(r"[0-9a-f]{64}", result) is None:
        raise ValueError(f"{path} lacks the G3 feature schema hash")
    return result


def _read_replay_state(path: Path) -> str:
    frame = _read_frame(path)
    if "family" in frame:
        frame = frame.loc[frame["family"].astype(str).str.lower().eq("lightgbm")]
    state_column = next(
        (
            column
            for column in ("replay_state", "state", "classification")
            if column in frame
        ),
        None,
    )
    if state_column is None or len(frame) != 1:
        raise ValueError("replay metrics lack one LightGBM replay state")
    return str(frame.iloc[0][state_column])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate G3 External Version A attribution"
    )
    parser.add_argument(
        "--phase",
        choices=("atomic", "packages", "interaction"),
        required=True,
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("configs/gbdt_g3_version_a_catalog.json"),
    )
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("reports/artifacts")
    )
    parser.add_argument(
        "--anchor-oof",
        type=Path,
        default=Path(
            "open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv"
        ),
    )
    parser.add_argument(
        "--native-gap",
        type=Path,
        default=Path("reports/analysis_runs/gbdt_v7_physical_gap_audit.csv"),
    )
    parser.add_argument(
        "--replay-metrics",
        type=Path,
        default=Path(
            "reports/analysis_runs/gbdt_g3_version_a_replay_metrics.csv"
        ),
    )
    parser.add_argument(
        "--replay-state",
        choices=("EXACT_REPLAY", "COMPATIBILITY_REPLAY", "REPLAY_FAILED"),
    )
    parser.add_argument(
        "--forward-selection",
        type=Path,
        default=Path(
            "reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv"
        ),
    )
    parser.add_argument(
        "--interaction-run-id",
        default="g3a_lgb_both_common_plus_selected_ecmwf",
    )
    parser.add_argument("--output-root", type=Path, default=Path("."))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    catalog = load_g3a_catalog(args.catalog)
    gap = _read_frame(args.native_gap)
    anchor = _read_frame(args.anchor_oof)
    anchor = anchor.loc[anchor["target"].astype(str).eq(G3_TARGET)].copy()
    anchor = attach_native_gap(anchor, gap)
    replay_candidate = catalog.native_replays["lightgbm"]
    replay = attach_native_gap(
        _read_frame(
            args.artifact_root
            / replay_candidate.run_id
            / "oof_predictions.parquet"
        ),
        gap,
    )
    replay_state = (
        args.replay_state
        if args.replay_state is not None
        else _read_replay_state(args.replay_metrics)
    )
    if args.phase == "atomic":
        candidates: dict[str, pd.DataFrame] = {}
        blocks: dict[str, str] = {}
        schema_hashes: dict[str, str] = {}
        for candidate in catalog.atomic_candidates:
            if candidate.family != "lightgbm" or len(candidate.blocks) != 1:
                raise ValueError(
                    "atomic catalog contains a non-LGB or non-atomic row"
                )
            run_root = args.artifact_root / candidate.run_id
            candidates[candidate.run_id] = attach_native_gap(
                _read_frame(run_root / "oof_predictions.parquet"), gap
            )
            blocks[candidate.run_id] = candidate.blocks[0]
            schema_hashes[candidate.run_id] = _candidate_schema_hash(
                run_root / "candidate_config.json"
            )
        paths = evaluate_atomic_phase(
            candidates,
            replay,
            anchor,
            candidate_blocks=blocks,
            candidate_schema_hashes=schema_hashes,
            replay_state=replay_state,
            output_root=args.output_root,
            thresholds=catalog.thresholds,
        )
    elif args.phase == "packages":
        package_oof: dict[str, pd.DataFrame] = {}
        package_blocks: dict[str, tuple[str, ...]] = {}
        package_schema_hashes: dict[str, str] = {}
        for candidate in catalog.package_candidates:
            if candidate.family != "lightgbm":
                raise ValueError("package catalog contains a non-LGB row")
            run_root = args.artifact_root / candidate.run_id
            package_oof[candidate.run_id] = attach_native_gap(
                _read_frame(run_root / "oof_predictions.parquet"), gap
            )
            package_blocks[candidate.run_id] = candidate.blocks
            package_schema_hashes[candidate.run_id] = _candidate_schema_hash(
                run_root / "candidate_config.json"
            )
        enfo_candidate = next(
            (
                candidate
                for candidate in catalog.atomic_candidates
                if candidate.blocks == ("ecmwf_enfo_g3",)
            ),
            None,
        )
        if enfo_candidate is None:
            raise ValueError("catalog lacks the ENFO atomic survivor")
        enfo = attach_native_gap(
            _read_frame(
                args.artifact_root
                / enfo_candidate.run_id
                / "oof_predictions.parquet"
            ),
            gap,
        )
        paths = evaluate_package_phase(
            package_oof,
            replay,
            anchor,
            enfo,
            package_blocks=package_blocks,
            package_schema_hashes=package_schema_hashes,
            replay_state=replay_state,
            output_root=args.output_root,
            thresholds=catalog.thresholds,
        )
    else:
        run_root = args.artifact_root / args.interaction_run_id
        interaction = attach_native_gap(
            _read_frame(run_root / "oof_predictions.parquet"), gap
        )
        nested_evidence = _read_frame(args.forward_selection)
        enfo_candidate = next(
            (
                candidate
                for candidate in catalog.atomic_candidates
                if candidate.blocks == ("ecmwf_enfo_g3",)
            ),
            None,
        )
        if enfo_candidate is None:
            raise ValueError("catalog lacks the ENFO atomic survivor")
        enfo = attach_native_gap(
            _read_frame(
                args.artifact_root
                / enfo_candidate.run_id
                / "oof_predictions.parquet"
            ),
            gap,
        )
        paths = evaluate_interaction_phase(
            interaction,
            replay,
            anchor,
            enfo,
            run_id=args.interaction_run_id,
            schema_hash=_candidate_schema_hash(
                run_root / "candidate_config.json"
            ),
            nested_evidence=nested_evidence,
            replay_state=replay_state,
            output_root=args.output_root,
            thresholds=catalog.thresholds,
        )
    print(
        json.dumps(
            {key: str(path) for key, path in paths.items()},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

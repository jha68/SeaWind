from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, read_csv
from train_gbdt_candidates_v2 import metrics_from_predictions
from train_gbdt_external_candidates_v6 import (
    ANCHOR_RUN_ID,
    Phase2Candidate,
    load_phase2_catalog,
)


OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]
LGB_SLOT_WEIGHTS = {
    "kpx_group_1": 0.20,
    "kpx_group_2": 0.50,
    "kpx_group_3": 0.05,
}
HARD_COHORTS = {
    "kpx_group_1": ("2023-12", "2024-01"),
    "kpx_group_2": ("2023-12", "2024-01"),
    "kpx_group_3": ("2023-11", "2024-01"),
}


def _normalized_keys(frame: pd.DataFrame) -> pd.DataFrame:
    keys = frame.loc[:, OOF_KEYS].copy()
    keys["forecast_kst_dtm"] = pd.to_datetime(
        keys["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[us]")
    return keys


def _assert_unique_keys(frame: pd.DataFrame, label: str) -> None:
    missing = [column for column in OOF_KEYS if column not in frame]
    if missing:
        raise ValueError(f"{label} missing OOF keys: {missing}")
    if _normalized_keys(frame).duplicated().any():
        raise ValueError(f"{label} contains duplicate OOF keys")


def component_delta(
    candidate_oof: pd.DataFrame,
    anchor_oof: pd.DataFrame,
) -> pd.DataFrame:
    _assert_unique_keys(candidate_oof, "candidate")
    _assert_unique_keys(anchor_oof, "anchor")
    candidate = candidate_oof.copy()
    anchor = anchor_oof.copy()
    for frame in (candidate, anchor):
        frame["forecast_kst_dtm"] = pd.to_datetime(
            frame["forecast_kst_dtm"]
        ).astype("datetime64[us]")
    anchor_scoped = anchor.merge(
        candidate.loc[:, OOF_KEYS], on=OOF_KEYS, how="inner", validate="one_to_one"
    )
    if len(anchor_scoped) != len(candidate):
        raise ValueError("Candidate and anchor OOF keys differ")
    merged = candidate.merge(
        anchor_scoped.loc[:, [*OOF_KEYS, "actual", "prediction"]],
        on=OOF_KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_candidate", "_anchor"),
    )
    if not np.allclose(
        merged["actual_candidate"], merged["actual_anchor"], atol=1e-12, rtol=0
    ):
        raise ValueError("Candidate and anchor actual values differ")
    rows: list[dict[str, Any]] = []
    for (target, fold_id), part in merged.groupby(
        ["target", "fold_id"], sort=False
    ):
        candidate_frame = pd.DataFrame(
            {
                "actual": part["actual_candidate"].to_numpy(dtype=float),
                "prediction": part["prediction_candidate"].to_numpy(dtype=float),
            }
        )
        anchor_frame = pd.DataFrame(
            {
                "actual": part["actual_anchor"].to_numpy(dtype=float),
                "prediction": part["prediction_anchor"].to_numpy(dtype=float),
            }
        )
        candidate_metrics = metrics_from_predictions(str(target), candidate_frame)
        anchor_metrics = metrics_from_predictions(str(target), anchor_frame)
        rows.append(
            {
                "target": str(target),
                "fold_id": str(fold_id),
                "official_score": candidate_metrics["official_score"],
                "official_score_anchor": anchor_metrics["official_score"],
                "official_score_delta": candidate_metrics["official_score"]
                - anchor_metrics["official_score"],
                "one_minus_nmae": candidate_metrics[
                    "official_one_minus_nmae"
                ],
                "one_minus_nmae_anchor": anchor_metrics[
                    "official_one_minus_nmae"
                ],
                "one_minus_nmae_delta": candidate_metrics[
                    "official_one_minus_nmae"
                ]
                - anchor_metrics["official_one_minus_nmae"],
                "ficr": candidate_metrics["official_ficr"],
                "ficr_anchor": anchor_metrics["official_ficr"],
                "ficr_delta": candidate_metrics["official_ficr"]
                - anchor_metrics["official_ficr"],
                "row_count": int(len(part)),
            }
        )
    return pd.DataFrame(rows)


def fixed_slot_predictions(
    ensemble_oof: pd.DataFrame,
    anchor_lgb_oof: pd.DataFrame,
    candidate_oof: pd.DataFrame,
    slot_weights: Mapping[str, float] = LGB_SLOT_WEIGHTS,
) -> pd.DataFrame:
    for label, frame in (
        ("ensemble", ensemble_oof),
        ("anchor_lgb", anchor_lgb_oof),
        ("candidate", candidate_oof),
    ):
        _assert_unique_keys(frame, label)
    result = ensemble_oof.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"]
    ).astype("datetime64[us]")
    anchor = anchor_lgb_oof.copy()
    candidate = candidate_oof.copy()
    for frame in (anchor, candidate):
        frame["forecast_kst_dtm"] = pd.to_datetime(
            frame["forecast_kst_dtm"]
        ).astype("datetime64[us]")
    deltas = candidate.loc[:, [*OOF_KEYS, "prediction"]].merge(
        anchor.loc[:, [*OOF_KEYS, "prediction"]],
        on=OOF_KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_candidate", "_anchor"),
    )
    if deltas["prediction_anchor"].isna().any():
        raise ValueError("Candidate OOF keys missing from LGB anchor")
    deltas["slot_delta"] = (
        deltas["prediction_candidate"] - deltas["prediction_anchor"]
    ) * deltas["target"].map(slot_weights)
    if deltas["slot_delta"].isna().any():
        raise ValueError("Missing LGB slot weight")
    merged = result.merge(
        deltas.loc[:, [*OOF_KEYS, "slot_delta"]],
        on=OOF_KEYS,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    merged["prediction"] = merged["prediction"] + merged[
        "slot_delta"
    ].fillna(0.0)
    merged.drop(columns="slot_delta", inplace=True)
    for target, capacity in CAPACITY_KWH.items():
        mask = merged["target"].eq(target)
        merged.loc[mask, "prediction"] = merged.loc[
            mask, "prediction"
        ].clip(0.0, float(capacity))
    return merged


def resolve_stage_catalog(
    metrics: pd.DataFrame,
    history_folds: tuple[str, ...],
    evaluation_fold: str,
) -> dict[str, Any]:
    if evaluation_fold in history_folds:
        raise ValueError("Evaluation fold cannot be part of selection history")
    history = metrics.loc[metrics["fold_id"].isin(history_folds)].copy()
    if history.empty:
        raise ValueError("Stage selection has no history rows")
    grouped = (
        history.groupby(
            ["candidate", "block_id", "target", "source_family"],
            as_index=False,
            sort=False,
        )
        .agg(
            official_score_delta=("official_score_delta", "mean"),
            ficr_delta=("ficr_delta", "mean"),
            integrity_pass=("integrity_pass", "all"),
            volume_guard_pass=("volume_guard_pass", "all"),
            catalog_order=("catalog_order", "min"),
        )
    )
    selectable = grouped.loc[
        grouped["integrity_pass"]
        & grouped["volume_guard_pass"]
        & (
            grouped["official_score_delta"].gt(0)
            | grouped["ficr_delta"].gt(0)
        )
    ].copy()
    selected: list[dict[str, Any]] = []
    for _, part in selectable.groupby(
        ["target", "source_family"], sort=False
    ):
        row = part.sort_values(
            ["official_score_delta", "ficr_delta", "catalog_order", "candidate"],
            ascending=[False, False, True, True],
        ).iloc[0]
        selected.append(
            {
                "candidate": str(row["candidate"]),
                "block_id": str(row["block_id"]),
                "target": str(row["target"]),
                "source_family": str(row["source_family"]),
                "history_official_score_delta": float(
                    row["official_score_delta"]
                ),
                "history_ficr_delta": float(row["ficr_delta"]),
                "catalog_order": int(row["catalog_order"]),
            }
        )
    selected.sort(
        key=lambda row: (
            row["target"], row["source_family"], row["catalog_order"]
        )
    )
    return {
        "evaluation_fold": evaluation_fold,
        "history_folds": list(history_folds),
        "selected": selected,
    }


def decide_promotion(row: Mapping[str, Any]) -> str:
    direct = bool(row["selected_f2"]) and bool(row["selected_f3"])
    direct &= float(row["f2_official_score_delta"]) > 0.0
    direct &= (
        float(row["f3_official_score_delta"]) >= 0.0003
        or float(row["f3_ficr_delta"]) >= 0.0006
    )
    direct &= float(row["f3_one_minus_nmae_delta"]) >= -0.0010
    direct &= float(row["f3_fixed_slot_score_delta"]) > 0.0
    direct &= float(row["worst_hard_cohort_delta"]) >= -0.0020
    direct &= abs(float(row["volume_shift"])) <= 0.10
    if direct:
        if str(row["source_state"]) == "WARN_SENSITIVE":
            return "WARN_SENSITIVE_LOCAL_ONLY"
        return "SURVIVE_DIRECT"
    diversity = (
        bool(row["selected_f3"])
        and float(row["f3_fixed_slot_score_delta"]) > 0.0
        and float(row["ficr_class_disagreement"]) > 0.0
        and abs(float(row["volume_shift"])) <= 0.10
        and str(row["source_state"]) != "WARN_SENSITIVE"
    )
    return "DIVERSITY_ONLY" if diversity else "STOP"


def classify_stage_role(selected_f2: bool, selected_f3: bool) -> str:
    """Describe the forward-nested selection role without implying promotion."""
    if selected_f2 and selected_f3:
        return "CONFIRMABLE_BLOCK"
    if selected_f2:
        return "F2_ONLY"
    if selected_f3:
        return "EXPLORATORY_NEXT_LINEAGE"
    return "NOT_SELECTED"


def _read_oof(root: Path, run_id: str) -> pd.DataFrame:
    path = root / "open" / f"{run_id}_models" / "oof_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = read_csv(path)
    frame["forecast_kst_dtm"] = pd.to_datetime(
        frame["forecast_kst_dtm"]
    ).astype("datetime64[us]")
    return frame


def _read_submit(root: Path, run_id: str) -> pd.DataFrame:
    path = root / "open" / f"{run_id}_submit.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return read_csv(path)


def _settlement_class(actual: np.ndarray, prediction: np.ndarray, capacity: float) -> np.ndarray:
    rate = np.abs(prediction - actual) / capacity
    return np.where(rate <= 0.06, 4.0, np.where(rate <= 0.08, 3.0, 0.0))


def _diversity_diagnostics(
    candidate: pd.DataFrame,
    anchor: pd.DataFrame,
    target: str,
) -> dict[str, float]:
    scoped_candidate = candidate.loc[candidate["target"].eq(target)].copy()
    scoped_anchor = anchor.loc[anchor["target"].eq(target)].copy()
    merged = scoped_candidate.loc[:, [*OOF_KEYS, "actual", "prediction"]].merge(
        scoped_anchor.loc[:, [*OOF_KEYS, "actual", "prediction"]],
        on=OOF_KEYS,
        how="inner",
        validate="one_to_one",
        suffixes=("_candidate", "_anchor"),
    )
    if len(merged) != len(scoped_candidate):
        raise ValueError(f"{target}: diversity key mismatch")
    capacity = float(CAPACITY_KWH[target])
    actual = merged["actual_candidate"].to_numpy(dtype=float)
    official = actual >= 0.10 * capacity
    if not official.any():
        raise ValueError(f"{target}: no official rows")
    candidate_prediction = merged["prediction_candidate"].to_numpy(dtype=float)
    anchor_prediction = merged["prediction_anchor"].to_numpy(dtype=float)
    candidate_class = _settlement_class(actual, candidate_prediction, capacity)
    anchor_class = _settlement_class(actual, anchor_prediction, capacity)
    denominator = float(actual[official].sum())
    disagreement = float(
        actual[official][candidate_class[official] != anchor_class[official]].sum()
        / denominator
    )
    migration_net = float(
        np.sum(actual[official] * (candidate_class[official] - anchor_class[official]))
        / (4.0 * denominator)
    )
    anchor_rate = np.abs(anchor_prediction - actual) / capacity
    near8 = official & (anchor_rate >= 0.06) & (anchor_rate <= 0.10)
    near8_denominator = float(actual[near8].sum())
    near8_disagreement = (
        float(
            actual[near8][candidate_class[near8] != anchor_class[near8]].sum()
            / near8_denominator
        )
        if near8_denominator > 0
        else 0.0
    )
    candidate_residual = candidate_prediction[official] - actual[official]
    anchor_residual = anchor_prediction[official] - actual[official]
    correlation = float(np.corrcoef(candidate_residual, anchor_residual)[0, 1])
    return {
        "ficr_class_disagreement": disagreement,
        "actual_weighted_migration_net": migration_net,
        "near8_ficr_class_disagreement": near8_disagreement,
        "official_residual_correlation": correlation,
    }


def _hard_cohort_deltas(
    candidate: pd.DataFrame,
    anchor: pd.DataFrame,
    target: str,
) -> dict[str, float]:
    candidate = candidate.loc[candidate["target"].eq(target)].copy()
    anchor = anchor.loc[anchor["target"].eq(target)].copy()
    candidate["year_month"] = candidate["forecast_kst_dtm"].dt.strftime("%Y-%m")
    anchor["year_month"] = anchor["forecast_kst_dtm"].dt.strftime("%Y-%m")
    deltas: dict[str, float] = {}
    for year_month in HARD_COHORTS[target]:
        candidate_part = candidate.loc[candidate["year_month"].eq(year_month)]
        anchor_part = anchor.loc[anchor["year_month"].eq(year_month)]
        if candidate_part.empty or len(candidate_part) != len(anchor_part):
            deltas[year_month] = float("nan")
            continue
        candidate_metrics = metrics_from_predictions(target, candidate_part)
        anchor_metrics = metrics_from_predictions(target, anchor_part)
        deltas[year_month] = float(
            candidate_metrics["official_score"]
            - anchor_metrics["official_score"]
        )
    finite = [value for value in deltas.values() if np.isfinite(value)]
    deltas["worst"] = min(finite) if finite else float("-inf")
    return deltas


def _volume_shift(
    candidate_submit: pd.DataFrame,
    anchor_submit: pd.DataFrame,
    target: str,
) -> float:
    anchor_sum = float(anchor_submit[target].sum())
    if anchor_sum == 0:
        return float("nan")
    return float(candidate_submit[target].sum() / anchor_sum - 1.0)


def _source_states(root: Path) -> dict[str, str]:
    source_audit = read_csv(
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv"
    )
    states = source_audit.set_index("source_id")["local_state"].astype(str).to_dict()
    sensitivity_path = (
        root / "reports/analysis_runs/gbdt_v6_external_safety_sensitivity.csv"
    )
    if sensitivity_path.exists():
        sensitivity = read_csv(sensitivity_path)
        for row in sensitivity.to_dict(orient="records"):
            if str(row.get("safety_state", "")) == "WARN_SENSITIVE":
                states[str(row["source_id"])] = "WARN_SENSITIVE"
    return states


def _catalog_with_hash(payload: dict[str, Any]) -> dict[str, Any]:
    canonical = dict(payload)
    canonical.pop("catalog_sha256", None)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        **payload,
        "catalog_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _selection_rows(
    stage: Mapping[str, Any], stage_name: str
) -> list[dict[str, Any]]:
    return [
        {
            "stage": stage_name,
            "evaluation_fold": stage["evaluation_fold"],
            "history_folds": "|".join(stage["history_folds"]),
            **row,
        }
        for row in stage["selected"]
    ]


def _ecmwf_sensitivity(
    root: Path,
    candidates: Sequence[Phase2Candidate],
    anchor_oof: pd.DataFrame,
) -> pd.DataFrame:
    control = next(
        candidate
        for candidate in candidates
        if candidate.training_mode == "matched_control"
    )
    control_oof = _read_oof(root, control.run_id)
    rows: list[pd.DataFrame] = []
    for candidate in candidates:
        if not candidate.block_id.startswith("ecmwf_") or candidate.training_mode != "full":
            continue
        comparisons = (
            ("full_vs_anchor", candidate.run_id, ANCHOR_RUN_ID),
            (
                "matched_candidate_vs_control",
                f"{candidate.run_id}__matched",
                control.run_id,
            ),
            (
                "availability_flag_included_vs_excluded",
                f"{candidate.run_id}__matched",
                f"{candidate.run_id}__matched_no_availability_flag",
            ),
        )
        for comparison, left_id, right_id in comparisons:
            left = _read_oof(root, left_id)
            right = anchor_oof if right_id == ANCHOR_RUN_ID else (
                control_oof if right_id == control.run_id else _read_oof(root, right_id)
            )
            delta = component_delta(left, right)
            delta.insert(0, "candidate", candidate.run_id)
            delta.insert(1, "block_id", candidate.block_id)
            delta.insert(2, "comparison", comparison)
            delta.insert(3, "left_run_id", left_id)
            delta.insert(4, "right_run_id", right_id)
            rows.append(delta)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def evaluate_phase2(root: Path) -> dict[str, Any]:
    root = root.resolve()
    catalog_path = root / "configs/gbdt_v6_phase2_execution_catalog.json"
    catalog_payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    candidates = load_phase2_catalog(
        catalog_path,
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv",
    )
    promotion_candidates = tuple(
        candidate for candidate in candidates if candidate.training_mode == "full"
    )
    anchor_oof = _read_oof(root, ANCHOR_RUN_ID)
    ensemble_oof = _read_oof(root, "gbdt_weighted_ensemble_v3")
    anchor_submit = _read_submit(root, ANCHOR_RUN_ID)
    source_states = _source_states(root)
    atomic_rows: list[pd.DataFrame] = []
    catalog_order = {
        candidate.run_id: index for index, candidate in enumerate(candidates)
    }
    candidate_diagnostics: dict[tuple[str, str], dict[str, Any]] = {}

    for candidate in promotion_candidates:
        candidate_oof = _read_oof(root, candidate.run_id)
        component = component_delta(candidate_oof, anchor_oof)
        fixed = fixed_slot_predictions(
            ensemble_oof, anchor_oof, candidate_oof, LGB_SLOT_WEIGHTS
        )
        scoped_fixed = fixed.loc[fixed["target"].isin(candidate.target_scope)]
        scoped_ensemble = ensemble_oof.loc[
            ensemble_oof["target"].isin(candidate.target_scope)
        ]
        fixed_delta = component_delta(scoped_fixed, scoped_ensemble).rename(
            columns={
                "official_score_delta": "fixed_slot_score_delta",
                "one_minus_nmae_delta": "fixed_slot_one_minus_nmae_delta",
                "ficr_delta": "fixed_slot_ficr_delta",
            }
        )
        component["fold_id"] = component["fold_id"].str.extract(r"(F[123])$")[0]
        fixed_delta["fold_id"] = fixed_delta["fold_id"].str.extract(r"(F[123])$")[0]
        component = component.merge(
            fixed_delta.loc[
                :,
                [
                    "target",
                    "fold_id",
                    "fixed_slot_score_delta",
                    "fixed_slot_one_minus_nmae_delta",
                    "fixed_slot_ficr_delta",
                ],
            ],
            on=["target", "fold_id"],
            how="left",
            validate="one_to_one",
        )
        candidate_submit = _read_submit(root, candidate.run_id)
        for target in candidate.target_scope:
            diversity = _diversity_diagnostics(
                candidate_oof, anchor_oof, target
            )
            hard = _hard_cohort_deltas(candidate_oof, anchor_oof, target)
            volume = _volume_shift(candidate_submit, anchor_submit, target)
            diagnostics = {
                **diversity,
                "worst_hard_cohort_delta": hard["worst"],
                "hard_cohort_deltas": hard,
                "volume_shift": volume,
                "source_state": source_states[candidate.source_id],
            }
            candidate_diagnostics[(candidate.run_id, target)] = diagnostics
            mask = component["target"].eq(target)
            for key, value in diagnostics.items():
                if key != "hard_cohort_deltas":
                    component.loc[mask, key] = value
        component.insert(0, "candidate", candidate.run_id)
        component.insert(1, "block_id", candidate.block_id)
        component.insert(2, "source_id", candidate.source_id)
        component.insert(3, "source_family", candidate.source_family)
        component["integrity_pass"] = True
        component["volume_guard_pass"] = component["volume_shift"].abs().le(0.10)
        component["catalog_order"] = catalog_order[candidate.run_id]
        atomic_rows.append(component)

    atomic = pd.concat(atomic_rows, ignore_index=True)
    stage_f2 = resolve_stage_catalog(atomic, ("F1",), "F2")
    stage_f3 = resolve_stage_catalog(atomic, ("F1", "F2"), "F3")
    generated_at = datetime.now(timezone.utc).isoformat()
    common_catalog = {
        "execution_catalog_sha256": catalog_payload["catalog_sha256"],
        "local_experiment_only": True,
        "submission_authorized": False,
        "generated_at_utc": generated_at,
    }
    f2_payload = _catalog_with_hash(
        {
            "version": "gbdt_v6_stage_f2_catalog_v1",
            **common_catalog,
            **stage_f2,
        }
    )
    f3_payload = _catalog_with_hash(
        {
            "version": "gbdt_v6_stage_f3_catalog_v1",
            **common_catalog,
            **stage_f3,
        }
    )
    _write_json(root / "configs/gbdt_v6_stage_f2_catalog.json", f2_payload)
    _write_json(root / "configs/gbdt_v6_stage_f3_catalog.json", f3_payload)

    selected_f2 = {
        (row["candidate"], row["target"]) for row in stage_f2["selected"]
    }
    selected_f3 = {
        (row["candidate"], row["target"]) for row in stage_f3["selected"]
    }
    decision_rows: list[dict[str, Any]] = []
    for candidate in promotion_candidates:
        for target in candidate.target_scope:
            part = atomic.loc[
                atomic["candidate"].eq(candidate.run_id)
                & atomic["target"].eq(target)
            ].set_index("fold_id")
            diagnostics = candidate_diagnostics[(candidate.run_id, target)]
            row = {
                "candidate": candidate.run_id,
                "block_id": candidate.block_id,
                "target": target,
                "source_family": candidate.source_family,
                "selected_f2": (candidate.run_id, target) in selected_f2,
                "selected_f3": (candidate.run_id, target) in selected_f3,
                "f2_official_score_delta": float(
                    part.loc["F2", "official_score_delta"]
                ),
                "f3_official_score_delta": float(
                    part.loc["F3", "official_score_delta"]
                ),
                "f3_ficr_delta": float(part.loc["F3", "ficr_delta"]),
                "f3_one_minus_nmae_delta": float(
                    part.loc["F3", "one_minus_nmae_delta"]
                ),
                "f3_fixed_slot_score_delta": float(
                    part.loc["F3", "fixed_slot_score_delta"]
                ),
                "worst_hard_cohort_delta": float(
                    diagnostics["worst_hard_cohort_delta"]
                ),
                "volume_shift": float(diagnostics["volume_shift"]),
                "ficr_class_disagreement": float(
                    diagnostics["ficr_class_disagreement"]
                ),
                "near8_ficr_class_disagreement": float(
                    diagnostics["near8_ficr_class_disagreement"]
                ),
                "actual_weighted_migration_net": float(
                    diagnostics["actual_weighted_migration_net"]
                ),
                "official_residual_correlation": float(
                    diagnostics["official_residual_correlation"]
                ),
                "source_state": str(diagnostics["source_state"]),
                "hard_cohort_deltas": diagnostics["hard_cohort_deltas"],
            }
            row["stage_role"] = classify_stage_role(
                bool(row["selected_f2"]), bool(row["selected_f3"])
            )
            row["decision"] = decide_promotion(row)
            decision_rows.append(row)

    sensitivity = _ecmwf_sensitivity(
        root, candidates, anchor_oof
    )
    analysis_dir = root / "reports/analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    atomic.to_csv(
        analysis_dir / "gbdt_v6_external_atomic_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    sensitivity.to_csv(
        analysis_dir / "gbdt_v6_external_ecmwf_training_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    selections = pd.DataFrame(
        _selection_rows(stage_f2, "F2") + _selection_rows(stage_f3, "F3")
    )
    selections.to_csv(
        analysis_dir / "gbdt_v6_external_stage_selections.csv",
        index=False,
        encoding="utf-8-sig",
    )
    direct_promotion_count = int(
        sum(
            row["decision"] in {"SURVIVE_DIRECT", "DIVERSITY_ONLY"}
            for row in decision_rows
        )
    )
    exploratory_next_lineage_count = int(
        sum(
            row["stage_role"] == "EXPLORATORY_NEXT_LINEAGE"
            for row in decision_rows
        )
    )
    decision_payload = {
        "version": "gbdt_v6_candidate_decisions_v1",
        "generated_at_utc": generated_at,
        "local_experiment_only": True,
        "submission_authorized": False,
        "phase3_authorized_count": direct_promotion_count,
        "direct_promotion_count": direct_promotion_count,
        "exploratory_next_lineage_count": exploratory_next_lineage_count,
        "stage_f2_mapping_count": len(stage_f2["selected"]),
        "stage_f3_mapping_count": len(stage_f3["selected"]),
        "decisions": decision_rows,
    }
    _write_json(root / "reports/gbdt_v6_candidate_decisions.json", decision_payload)

    decision_frame = pd.DataFrame(
        [{key: value for key, value in row.items() if key != "hard_cohort_deltas"} for row in decision_rows]
    )
    leaders = decision_frame.sort_values(
        ["f3_official_score_delta", "f3_ficr_delta"], ascending=False
    ).head(8)
    report_lines = [
        "# GBDT V6 Phase 2 결과",
        "",
        f"- 생성 시각(UTC): `{generated_at}`",
        f"- 평가 promotion key: **{len(decision_rows)}개**",
        f"- 원자 block 직접 승격: **{direct_promotion_count}개**",
        f"- F3 신규 탐색 lineage: **{exploratory_next_lineage_count}개**",
        f"- Stage mapping: **F2 {len(stage_f2['selected'])}개 / F3 {len(stage_f3['selected'])}개**",
        "- Submission authorization: **BLOCKED**",
        "",
        "## F3 상위 후보",
        "",
        "| Candidate | Target | F3 total Δ | F3 FiCR Δ | Fixed-slot Δ | Decision |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in leaders.to_dict(orient="records"):
        report_lines.append(
            f"| `{row['candidate']}` | {row['target']} | "
            f"{row['f3_official_score_delta']:+.6f} | "
            f"{row['f3_ficr_delta']:+.6f} | "
            f"{row['f3_fixed_slot_score_delta']:+.6f} | {row['decision']} |"
        )
    exploratory = decision_frame.loc[
        decision_frame["stage_role"].eq("EXPLORATORY_NEXT_LINEAGE")
    ]
    if not exploratory.empty:
        report_lines.extend(
            [
                "",
                "## F3 신규 탐색 lineage",
                "",
                "F1에서 F2 대상으로 선택되지 않았지만 F1+F2 history에서 F3 대상으로 처음 선택된 후보다. "
                "독립 block confirmation으로 간주하지 않고 다음 lineage의 탐색 근거로만 보관한다.",
                "",
                "| Candidate | Target | F3 total Δ | F3 FiCR Δ |",
                "|---|---|---:|---:|",
            ]
        )
        for row in exploratory.sort_values(
            "f3_official_score_delta", ascending=False
        ).to_dict(orient="records"):
            report_lines.append(
                f"| `{row['candidate']}` | {row['target']} | "
                f"{row['f3_official_score_delta']:+.6f} | "
                f"{row['f3_ficr_delta']:+.6f} |"
            )
    matched = sensitivity.loc[
        sensitivity["comparison"].eq("matched_candidate_vs_control")
    ]
    if not matched.empty:
        report_lines.extend(
            [
                "",
                "## ECMWF matched-training sensitivity",
                "",
                "동일 ECMWF 가용 training row의 base control과 비교한 결과다.",
                "",
                "| Candidate | Min fold total Δ | Mean total Δ | Mean FiCR Δ | All folds positive |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for candidate_id, part in matched.groupby("candidate", sort=False):
            score_delta = part["official_score_delta"].astype(float)
            ficr_delta = part["ficr_delta"].astype(float)
            report_lines.append(
                f"| `{candidate_id}` | {score_delta.min():+.6f} | "
                f"{score_delta.mean():+.6f} | {ficr_delta.mean():+.6f} | "
                f"{'YES' if score_delta.gt(0).all() else 'NO'} |"
            )
    report_lines.extend(
        [
            "",
            "`WARN_SENSITIVE_LOCAL_ONLY`와 모든 기타 외부 후보는 provenance gate가 해제되기 전까지 제출할 수 없다.",
            "",
        ]
    )
    report_text = "\n".join(report_lines)
    report_path = root / "reports/gbdt_v6_phase2_report_ko.md"
    report_path.write_text(report_text, encoding="utf-8")
    _write_json(
        analysis_dir / "gbdt_v6_phase2_review.json",
        {
            "run_id": "gbdt_v6_phase2_review",
            "run_name": "GBDT V6 Phase 2 External Atomic Screening",
            "run_type": "analysis",
            "analysis_type": "gbdt_v6_phase2_review",
            "created_at_utc": generated_at,
            "status": (
                "DIRECT_SURVIVOR_AVAILABLE"
                if direct_promotion_count
                else "NO_DIRECT_ATOMIC_SURVIVOR"
            ),
            "summary": {
                "promotion_key_count": len(decision_rows),
                "direct_promotion_count": direct_promotion_count,
                "exploratory_next_lineage_count": exploratory_next_lineage_count,
                "stage_f2_mapping_count": len(stage_f2["selected"]),
                "stage_f3_mapping_count": len(stage_f3["selected"]),
                "submission_authorized": False,
            },
            "artifacts": {
                "report_path": str(report_path.relative_to(root)),
                "decision_path": "reports/gbdt_v6_candidate_decisions.json",
                "atomic_metrics_path": "reports/analysis_runs/gbdt_v6_external_atomic_metrics.csv",
                "ecmwf_sensitivity_path": "reports/analysis_runs/gbdt_v6_external_ecmwf_training_sensitivity.csv",
                "stage_selections_path": "reports/analysis_runs/gbdt_v6_external_stage_selections.csv",
            },
            "report_path": str(report_path.relative_to(root)),
            "report_markdown_ko": report_text,
        },
    )
    return decision_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate GBDT V6 Phase 2 external candidates"
    )
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    result = evaluate_phase2(Path(args.root))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

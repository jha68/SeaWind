from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from regime_context_gbdt_v5 import validate_inference_columns


TARGET = "kpx_group_3"
ALLOWED_BLOCKS = {"ecmwf_enfo_g3", "ecmwf_det_g3"}
ALLOWED_DIRECTIONS = {"over", "under"}


@dataclass(frozen=True)
class PairedDetectorBranch:
    branch_id: str
    block_id: str
    source_id: str
    candidate_run_id: str
    direction: Literal["over", "under"]
    priority: int
    target: str
    anchor_run_id: str
    cap_fraction: float
    coverage_budget: float
    operating_budgets: tuple[float, ...]
    bootstrap_repetitions: int
    bootstrap_seed: int
    minimum_valid_bootstrap_repetitions: int


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def load_phase4a_catalog(
    path: Path,
    source_audit_path: Path,
    phase3_decisions_path: Path,
) -> tuple[PairedDetectorBranch, ...]:
    payload = _read_json(path)
    expected_hash = str(payload.get("catalog_sha256", ""))
    hash_payload = {key: value for key, value in payload.items() if key != "catalog_sha256"}
    if not expected_hash or canonical_sha256(hash_payload) != expected_hash:
        raise ValueError("Phase 4A catalog self-hash mismatch")
    if payload.get("local_experiment_only") is not True:
        raise ValueError("Phase 4A catalog must remain local-only")
    if payload.get("submission_authorized") is not False:
        raise ValueError("Phase 4A submission authorization must be false")
    if payload.get("target") != TARGET:
        raise ValueError("Phase 4A target must be kpx_group_3")
    if float(payload.get("cap_fraction", -1.0)) != 0.02:
        raise ValueError("Phase 4A cap must remain frozen at 0.02")
    if int(payload.get("bootstrap_repetitions", 0)) != 1_000:
        raise ValueError("Phase 4A bootstrap repetitions must equal 1000")
    if int(payload.get("bootstrap_seed", 0)) != 20260716:
        raise ValueError("Phase 4A bootstrap seed mismatch")

    source_audit = pd.read_csv(source_audit_path)
    source_states = source_audit.set_index("source_id")["local_state"].to_dict()
    phase3 = _read_json(phase3_decisions_path)
    phase3_states = {
        str(row["candidate"]): str(row["decision"])
        for row in phase3.get("decisions", [])
    }

    branches_raw = payload.get("branches")
    if not isinstance(branches_raw, list) or len(branches_raw) != 4:
        raise ValueError("Phase 4A catalog must contain exactly four branches")
    branches: list[PairedDetectorBranch] = []
    for row in branches_raw:
        if not isinstance(row, Mapping):
            raise ValueError("Phase 4A branch must be an object")
        block_id = str(row["block_id"])
        direction = str(row["direction"])
        source_id = str(row["source_id"])
        candidate = str(row["candidate_run_id"])
        if block_id not in ALLOWED_BLOCKS:
            raise ValueError(f"Unauthorized Phase 4A block: {block_id}")
        if direction not in ALLOWED_DIRECTIONS:
            raise ValueError(f"Unauthorized Phase 4A direction: {direction}")
        if source_states.get(source_id) != "ELIGIBLE_FOR_LOCAL_EXPERIMENT":
            raise ValueError(f"Phase 4A source is not locally eligible: {source_id}")
        if phase3_states.get(candidate) != "CONDITIONAL_ONLY":
            raise ValueError(f"Phase 4A candidate is not CONDITIONAL_ONLY: {candidate}")
        branches.append(
            PairedDetectorBranch(
                branch_id=str(row["branch_id"]),
                block_id=block_id,
                source_id=source_id,
                candidate_run_id=candidate,
                direction=direction,  # type: ignore[arg-type]
                priority=int(row["priority"]),
                target=str(payload["target"]),
                anchor_run_id=str(payload["anchor_run_id"]),
                cap_fraction=float(payload["cap_fraction"]),
                coverage_budget=float(payload["primary_operating_budget"]),
                operating_budgets=tuple(float(value) for value in payload["operating_budgets"]),
                bootstrap_repetitions=int(payload["bootstrap_repetitions"]),
                bootstrap_seed=int(payload["bootstrap_seed"]),
                minimum_valid_bootstrap_repetitions=int(
                    payload["minimum_valid_bootstrap_repetitions"]
                ),
            )
        )
    if len({branch.branch_id for branch in branches}) != len(branches):
        raise ValueError("Duplicate Phase 4A branch_id")
    expected = {
        ("ecmwf_enfo_g3", "over"),
        ("ecmwf_enfo_g3", "under"),
        ("ecmwf_det_g3", "over"),
        ("ecmwf_det_g3", "under"),
    }
    if {(branch.block_id, branch.direction) for branch in branches} != expected:
        raise ValueError("Phase 4A branch grid differs from the frozen design")
    return tuple(sorted(branches, key=lambda branch: branch.priority))


def ranked_operating_point(
    scores: Sequence[float] | np.ndarray,
    label: Sequence[bool] | np.ndarray,
    loss_value: Sequence[float] | np.ndarray,
    budget: float,
) -> dict[str, float | int]:
    scores_array = np.asarray(scores, dtype=float)
    label_array = np.asarray(label, dtype=bool)
    loss_array = np.clip(np.asarray(loss_value, dtype=float), 0.0, None)
    if not (len(scores_array) == len(label_array) == len(loss_array)):
        raise ValueError("Operating-point arrays must have equal length")
    if not 0.0 < float(budget) <= 1.0:
        raise ValueError("Operating-point budget must be in (0, 1]")
    take = max(1, int(np.ceil(len(scores_array) * float(budget)))) if len(scores_array) else 0
    positions = np.argsort(-scores_array, kind="stable")[:take]
    denominator = float(loss_array.sum())
    selected_loss = float(loss_array[positions].sum()) if take else 0.0
    return {
        "selected_rows": int(take),
        "precision": float(label_array[positions].mean()) if take else float("nan"),
        "recall": float(label_array[positions].sum() / label_array.sum())
        if label_array.sum()
        else 0.0,
        "loss_denominator": denominator,
        "loss_capture": selected_loss / denominator if denominator > 0.0 else 0.0,
        "operating_threshold": float(scores_array[positions[-1]]) if take else 1.0,
    }


def external_detector_features(columns: Sequence[str]) -> tuple[str, ...]:
    features = tuple(
        str(column)
        for column in columns
        if str(column) != "v6_ecmwf_available"
    )
    if not features:
        raise ValueError("External detector block selected no inference features")
    forbidden_tokens = ("actual", "residual", "error_rate", "ficr", "label", "scada")
    forbidden = sorted(
        feature
        for feature in features
        if any(token in feature.lower() for token in forbidden_tokens)
    )
    if forbidden:
        raise ValueError(
            f"External detector schema contains teacher-only columns: {forbidden}"
        )
    validate_inference_columns(features)
    return features


def summarize_binary_scores(
    scores: Sequence[float] | np.ndarray,
    label: Sequence[bool] | np.ndarray,
    loss_value: Sequence[float] | np.ndarray,
    budget: float,
) -> dict[str, float | int]:
    scores_array = np.asarray(scores, dtype=float)
    label_array = np.asarray(label, dtype=bool)
    if label_array.size and np.unique(label_array).size >= 2:
        roc_auc = float(roc_auc_score(label_array, scores_array))
        pr_auc = float(average_precision_score(label_array, scores_array))
    else:
        roc_auc = float("nan")
        pr_auc = float(label_array.mean()) if label_array.size else float("nan")
    prevalence = float(label_array.mean()) if label_array.size else 0.0
    ranked = ranked_operating_point(
        scores_array, label_array, loss_value, budget
    )
    return {
        "rows": int(label_array.size),
        "positive_rows": int(label_array.sum()),
        "prevalence": prevalence,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "pr_auc_lift": pr_auc / prevalence if prevalence > 0.0 else float("nan"),
        "precision_at_budget": float(ranked["precision"]),
        "precision_lift": float(ranked["precision"]) / prevalence
        if prevalence > 0.0
        else float("nan"),
        "recall_at_budget": float(ranked["recall"]),
        "recoverable_loss_denominator": float(ranked["loss_denominator"]),
        "recoverable_ficr_loss_capture": float(ranked["loss_capture"]),
        "operating_threshold": float(ranked["operating_threshold"]),
        "selected_rows": int(ranked["selected_rows"]),
    }


def paired_day_block_bootstrap(
    rows: pd.DataFrame,
    repetitions: int,
    seed: int,
    budget: float,
) -> dict[str, float | int]:
    required = {"block_key", "score_a", "score_b", "label", "loss_value"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Bootstrap rows are missing columns: {sorted(missing)}")
    block_keys = rows["block_key"].astype(str).drop_duplicates().to_numpy()
    if len(block_keys) < 2:
        raise ValueError("Paired bootstrap requires at least two date blocks")
    groups = {
        key: rows.loc[rows["block_key"].astype(str).eq(key)].copy()
        for key in block_keys
    }
    rng = np.random.default_rng(int(seed))
    deltas: list[float] = []
    for _ in range(int(repetitions)):
        sampled_keys = rng.choice(block_keys, size=len(block_keys), replace=True)
        sample = pd.concat([groups[str(key)] for key in sampled_keys], ignore_index=True)
        if float(pd.to_numeric(sample["loss_value"], errors="coerce").clip(lower=0).sum()) <= 0.0:
            continue
        a = ranked_operating_point(
            sample["score_a"], sample["label"], sample["loss_value"], budget
        )
        b = ranked_operating_point(
            sample["score_b"], sample["label"], sample["loss_value"], budget
        )
        deltas.append(float(b["loss_capture"]) - float(a["loss_capture"]))
    if not deltas:
        return {
            "requested_repetitions": int(repetitions),
            "valid_repetitions": 0,
            "mean_delta": float("nan"),
            "lower_95": float("nan"),
            "upper_95": float("nan"),
        }
    values = np.asarray(deltas, dtype=float)
    return {
        "requested_repetitions": int(repetitions),
        "valid_repetitions": int(len(values)),
        "mean_delta": float(values.mean()),
        "lower_95": float(np.quantile(values, 0.025)),
        "upper_95": float(np.quantile(values, 0.975)),
    }


def classify_paired_branch(
    operating_points: pd.DataFrame,
    bootstrap_summary: Mapping[str, Any],
) -> str:
    required = {
        "valid_fold",
        "detector_type",
        "coverage_budget",
        "roc_auc",
        "pr_auc_lift",
        "recoverable_ficr_loss_capture",
    }
    missing = required.difference(operating_points.columns)
    if missing:
        raise ValueError(f"Paired gate is missing columns: {sorted(missing)}")
    primary = operating_points.loc[
        np.isclose(pd.to_numeric(operating_points["coverage_budget"]), 0.10)
    ].copy()
    external = primary.loc[primary["detector_type"].eq("external")].set_index("valid_fold")
    base = primary.loc[primary["detector_type"].eq("base")].set_index("valid_fold")
    if set(external.index) != {"G3-F2", "G3-F3"} or set(base.index) != set(external.index):
        return "INTEGRITY_FAIL"
    metric_columns = ["roc_auc", "pr_auc_lift", "recoverable_ficr_loss_capture"]
    if external[metric_columns].apply(pd.to_numeric, errors="coerce").isna().any().any():
        return "INTEGRITY_FAIL"
    external_auc = pd.to_numeric(external["roc_auc"])
    external_pr_lift = pd.to_numeric(external["pr_auc_lift"])
    external_capture = pd.to_numeric(external["recoverable_ficr_loss_capture"])
    base_auc = pd.to_numeric(base["roc_auc"])
    base_capture = pd.to_numeric(base["recoverable_ficr_loss_capture"])
    capture_delta = external_capture - base_capture
    auc_delta = external_auc - base_auc
    valid_repetitions = int(bootstrap_summary.get("valid_repetitions", 0))
    lower = float(bootstrap_summary.get("lower_95", float("nan")))
    strong = (
        float(external_auc.mean()) >= 0.75
        and float(external_auc.min()) >= 0.65
        and bool((external_pr_lift >= 1.5).all())
        and bool((external_capture >= 0.25).all())
        and bool((capture_delta > 0.0).all())
        and (float(auc_delta.mean()) > 0.0 or float(capture_delta.mean()) > 0.0)
        and valid_repetitions >= 900
        and np.isfinite(lower)
        and lower > 0.0
    )
    if strong:
        return "STRONG_PASS"
    if float(external_auc.mean()) < 0.60 or float(external_auc.min()) < 0.60:
        return "CLOSED"
    return "EXPLORATORY_ONLY"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def evaluate_paired_split(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    base_features: Sequence[str],
    external_features: Sequence[str],
    branch: PairedDetectorBranch,
    *,
    train_folds: str,
    valid_fold: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from evaluate_gbdt_regime_detectability_v5 import (
        _recoverable_values,
        fit_operational_detector,
        make_recoverable_failure_label,
    )

    base_features = tuple(str(feature) for feature in base_features)
    external_features = external_detector_features(external_features)
    validate_inference_columns(base_features)
    combined_features = base_features + external_features
    if len(set(combined_features)) != len(combined_features):
        raise ValueError("Base/external detector feature collision")
    if train.empty or valid.empty:
        raise ValueError(f"{branch.branch_id}/{valid_fold}: empty train or valid frame")
    label_train = make_recoverable_failure_label(
        train, branch.cap_fraction, branch.direction
    )
    if label_train.nunique() < 2:
        raise ValueError(
            f"{branch.branch_id}/{valid_fold}: outer-train label has fewer than two classes"
        )
    detector_a = fit_operational_detector(train, label_train, base_features)
    detector_b = fit_operational_detector(train, label_train, combined_features)
    valid_label, recoverable_value = _recoverable_values(
        valid, branch.cap_fraction, branch.direction
    )
    score_a = detector_a.predict_probability(valid)
    score_b = detector_b.predict_probability(valid)

    operating_rows: list[dict[str, Any]] = []
    for detector_type, scores, features in (
        ("base", score_a, base_features),
        ("external", score_b, combined_features),
    ):
        for budget in branch.operating_budgets:
            metrics = summarize_binary_scores(
                scores, valid_label, recoverable_value, budget
            )
            operating_rows.append(
                {
                    "branch_id": branch.branch_id,
                    "block_id": branch.block_id,
                    "source_id": branch.source_id,
                    "candidate_run_id": branch.candidate_run_id,
                    "target": branch.target,
                    "cap_fraction": branch.cap_fraction,
                    "direction": branch.direction,
                    "train_folds": train_folds,
                    "valid_fold": valid_fold,
                    "detector_type": detector_type,
                    "coverage_budget": budget,
                    **metrics,
                    "feature_count": len(features),
                    "feature_columns": "|".join(features),
                }
            )

    timestamp = pd.to_datetime(valid["forecast_kst_dtm"])
    row_scores = valid.loc[
        :, ["target", "fold_id", "forecast_kst_dtm", "actual", "prediction"]
    ].copy()
    row_scores.insert(0, "branch_id", branch.branch_id)
    row_scores.insert(1, "block_id", branch.block_id)
    row_scores.insert(2, "direction", branch.direction)
    row_scores["valid_fold"] = valid_fold
    row_scores["block_key"] = valid_fold + ":" + timestamp.dt.strftime("%Y-%m-%d")
    row_scores["label"] = valid_label.to_numpy(dtype=bool)
    row_scores["loss_value"] = recoverable_value.to_numpy(dtype=float)
    row_scores["score_a"] = score_a
    row_scores["score_b"] = score_b
    return pd.DataFrame(operating_rows), row_scores


def _build_external_context(
    root: Path,
    base_context: pd.DataFrame,
    base_bundle: Any,
    contract: Mapping[str, Any],
    block_id: str,
) -> tuple[pd.DataFrame, tuple[str, ...], dict[str, Any]]:
    from external_features_gbdt_v6 import build_phase2_feature_block

    block = build_phase2_feature_block(base_bundle, block_id, TARGET, contract)
    external_features = external_detector_features(block.feature_columns)
    timestamps = pd.to_datetime(base_bundle.base.train_df["forecast_kst_dtm"])
    external = block.train.loc[:, list(block.feature_columns)].copy()
    external.insert(0, "forecast_kst_dtm", timestamps.to_numpy())
    external["phase4_external_available"] = np.asarray(
        block.availability_train, dtype=bool
    )
    if external["forecast_kst_dtm"].duplicated().any():
        raise ValueError(f"{block_id}: external train timestamps are not unique")

    before_keys = base_context[["target", "fold_id", "forecast_kst_dtm"]].copy()
    merged = base_context.merge(
        external,
        on="forecast_kst_dtm",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    after_keys = merged[["target", "fold_id", "forecast_kst_dtm"]]
    if not before_keys.reset_index(drop=True).equals(after_keys.reset_index(drop=True)):
        raise ValueError(f"{block_id}: external merge changed OOF keys or order")
    eligible = merged.loc[
        merged["is_official"]
        & merged["feature_ready"]
        & merged["phase4_external_available"].fillna(False)
    ].copy()
    if eligible.empty:
        raise ValueError(f"{block_id}: no eligible Phase 4A rows")
    audit = {
        **block.audit,
        "eligible_oof_rows": int(len(eligible)),
        "eligible_fold_rows": {
            str(fold): int(count)
            for fold, count in eligible.groupby("fold_id").size().items()
        },
        "external_feature_schema_sha256": canonical_sha256(external_features),
        "external_feature_columns": list(external_features),
    }
    return eligible, external_features, audit


def _decision_row(
    branch: PairedDetectorBranch,
    operating: pd.DataFrame,
    bootstrap: Mapping[str, Any],
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    primary = operating.loc[
        np.isclose(pd.to_numeric(operating["coverage_budget"]), branch.coverage_budget)
    ].copy()
    pivot = primary.pivot(
        index="valid_fold",
        columns="detector_type",
        values=["roc_auc", "pr_auc_lift", "recoverable_ficr_loss_capture"],
    )
    external_auc = pd.to_numeric(pivot["roc_auc"]["external"])
    base_auc = pd.to_numeric(pivot["roc_auc"]["base"])
    external_capture = pd.to_numeric(
        pivot["recoverable_ficr_loss_capture"]["external"]
    )
    base_capture = pd.to_numeric(
        pivot["recoverable_ficr_loss_capture"]["base"]
    )
    external_pr = pd.to_numeric(pivot["pr_auc_lift"]["external"])
    status = classify_paired_branch(operating, bootstrap)
    return {
        "branch_id": branch.branch_id,
        "block_id": branch.block_id,
        "source_id": branch.source_id,
        "candidate_run_id": branch.candidate_run_id,
        "target": branch.target,
        "cap_fraction": branch.cap_fraction,
        "direction": branch.direction,
        "primary_operating_budget": branch.coverage_budget,
        "external_mean_roc_auc": float(external_auc.mean()),
        "external_min_roc_auc": float(external_auc.min()),
        "external_min_pr_auc_lift": float(external_pr.min()),
        "base_mean_roc_auc": float(base_auc.mean()),
        "mean_auc_delta": float((external_auc - base_auc).mean()),
        "external_capture_by_fold": {
            str(key): float(value) for key, value in external_capture.items()
        },
        "base_capture_by_fold": {
            str(key): float(value) for key, value in base_capture.items()
        },
        "capture_delta_by_fold": {
            str(key): float(value)
            for key, value in (external_capture - base_capture).items()
        },
        "mean_capture_delta": float((external_capture - base_capture).mean()),
        "paired_bootstrap": dict(bootstrap),
        "eligible_oof_rows": int(audit["eligible_oof_rows"]),
        "external_feature_schema_sha256": str(
            audit["external_feature_schema_sha256"]
        ),
        "decision": status,
        "local_experiment_only": True,
        "submission_authorized": False,
    }


def _render_report(payload: Mapping[str, Any]) -> str:
    decisions = list(payload["decisions"])
    lines = [
        "# GBDT V6 Phase 4A Paired External-Regime Detector 결과",
        "",
        f"- 생성 시각(UTC): `{payload['generated_at_utc']}`",
        f"- Strong pass: **{payload['strong_pass_count']} / {len(decisions)}**",
        f"- Phase 5 status: **{payload['phase5_status']}**",
        "- Submission authorization: **BLOCKED**",
        "",
        "## Branch별 판정",
        "",
        "| Branch | Ext mean AUC | Δ AUC | F2 Δ capture | F3 Δ capture | Bootstrap 95% CI | Decision |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in decisions:
        deltas = row["capture_delta_by_fold"]
        bootstrap = row["paired_bootstrap"]
        lines.append(
            f"| `{row['branch_id']}` | {row['external_mean_roc_auc']:.4f} | "
            f"{row['mean_auc_delta']:+.4f} | {deltas.get('G3-F2', float('nan')):+.4f} | "
            f"{deltas.get('G3-F3', float('nan')):+.4f} | "
            f"[{bootstrap.get('lower_95', float('nan')):+.4f}, "
            f"{bootstrap.get('upper_95', float('nan')):+.4f}] | {row['decision']} |"
        )
    lines.extend(
        [
            "",
            "## 해석",
            "",
        ]
    )
    if int(payload["strong_pass_count"]) > 0:
        passing = ", ".join(
            f"`{row['branch_id']}`"
            for row in decisions
            if row["decision"] == "STRONG_PASS"
        )
        lines.extend(
            [
                f"- {passing}가 frozen strong gate를 통과했다.",
                "- 통과 branch만 사용해 Phase 5 forward-nested conditional composition을 연다.",
            ]
        )
    else:
        lines.extend(
            [
                "- ECMWF feature를 추가한 detector가 frozen strong gate를 통과하지 못했다.",
                "- 결과를 본 뒤 cap·label·feature를 추가하지 않고 Phase 5를 닫는다.",
            ]
        )
    lines.extend(
        [
            "- 모든 결과는 외부데이터 provenance 승인 전까지 local-only다.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_phase4a(root: Path) -> dict[str, Any]:
    from evaluate_gbdt_regime_detectability_v5 import (
        _detector_features,
        _forward_fold_splits,
        _phase2_context,
    )
    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import build_feature_bundle

    root = root.resolve()
    catalog_path = root / "configs/gbdt_v6_phase4a_detector_catalog.json"
    source_audit_path = (
        root / "reports/analysis_runs/gbdt_v6_external_source_audit.csv"
    )
    phase3_path = root / "reports/gbdt_v6_phase3a_decisions.json"
    branches = load_phase4a_catalog(catalog_path, source_audit_path, phase3_path)
    catalog_payload = _read_json(catalog_path)
    context, _, _ = _phase2_context(root)
    context = context.loc[context["target"].eq(TARGET)].copy()
    base_features = _detector_features(context)
    validate_inference_columns(base_features)
    contract = load_contract(root / "configs/gbdt_v6_external_data_contract.json")
    base_bundle = build_feature_bundle(root / "open", interpolate=False)

    block_contexts: dict[str, tuple[pd.DataFrame, tuple[str, ...], dict[str, Any]]] = {}
    for block_id in sorted({branch.block_id for branch in branches}):
        block_contexts[block_id] = _build_external_context(
            root, context, base_bundle, contract, block_id
        )

    operating_parts: list[pd.DataFrame] = []
    score_parts: list[pd.DataFrame] = []
    bootstrap_rows: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for branch in branches:
        branch_context, external_features, audit = block_contexts[branch.block_id]
        branch_operating: list[pd.DataFrame] = []
        branch_scores: list[pd.DataFrame] = []
        for train_folds, valid_fold, train, valid in _forward_fold_splits(
            branch_context
        ):
            operating, scores = evaluate_paired_split(
                train,
                valid,
                base_features,
                external_features,
                branch,
                train_folds=train_folds,
                valid_fold=valid_fold,
            )
            branch_operating.append(operating)
            branch_scores.append(scores)
        operating = pd.concat(branch_operating, ignore_index=True)
        scores = pd.concat(branch_scores, ignore_index=True)
        bootstrap = paired_day_block_bootstrap(
            scores,
            branch.bootstrap_repetitions,
            branch.bootstrap_seed,
            branch.coverage_budget,
        )
        bootstrap_row = {
            "branch_id": branch.branch_id,
            "block_id": branch.block_id,
            "direction": branch.direction,
            "cap_fraction": branch.cap_fraction,
            "coverage_budget": branch.coverage_budget,
            "seed": branch.bootstrap_seed,
            **bootstrap,
        }
        decision = _decision_row(branch, operating, bootstrap, audit)
        operating_parts.append(operating)
        score_parts.append(scores)
        bootstrap_rows.append(bootstrap_row)
        decisions.append(decision)

    operating_all = pd.concat(operating_parts, ignore_index=True)
    scores_all = pd.concat(score_parts, ignore_index=True)
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    analysis_dir = root / "reports/analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    operating_all.to_csv(
        analysis_dir / "gbdt_v6_phase4a_paired_operating_points.csv",
        index=False,
        encoding="utf-8-sig",
    )
    scores_all.to_csv(
        analysis_dir / "gbdt_v6_phase4a_paired_row_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bootstrap_frame.to_csv(
        analysis_dir / "gbdt_v6_phase4a_paired_bootstrap.csv",
        index=False,
        encoding="utf-8-sig",
    )
    strong_count = sum(row["decision"] == "STRONG_PASS" for row in decisions)
    payload = {
        "version": "gbdt_v6_phase4a_decisions_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_sha256": str(catalog_payload["catalog_sha256"]),
        "source_audit_sha256": _file_sha256(source_audit_path),
        "phase3_decisions_sha256": _file_sha256(phase3_path),
        "local_experiment_only": True,
        "submission_authorized": False,
        "branch_count": len(decisions),
        "strong_pass_count": int(strong_count),
        "phase5_status": "OPEN_PHASE5" if strong_count else "CLOSED_NO_DETECTABLE_REGIME",
        "base_feature_columns": list(base_features),
        "decisions": decisions,
    }
    _write_json(root / "reports/gbdt_v6_phase4a_decisions.json", payload)
    report_path = root / "reports/gbdt_v6_phase4a_report_ko.md"
    report_text = _render_report(payload)
    report_path.write_text(
        report_text, encoding="utf-8"
    )
    _write_json(
        analysis_dir / "gbdt_v6_phase4a_review.json",
        {
            "run_id": "gbdt_v6_phase4a_review",
            "run_name": "GBDT V6 Phase 4A Paired External-Regime Detector",
            "run_type": "analysis",
            "analysis_type": "gbdt_v6_phase4a_review",
            "created_at_utc": payload["generated_at_utc"],
            "status": payload["phase5_status"],
            "summary": {
                "branch_count": payload["branch_count"],
                "strong_pass_count": payload["strong_pass_count"],
                "phase5_status": payload["phase5_status"],
                "submission_authorized": False,
            },
            "decisions": decisions,
            "artifacts": {
                "report_path": "reports/gbdt_v6_phase4a_report_ko.md",
                "decision_path": "reports/gbdt_v6_phase4a_decisions.json",
                "operating_points_path": "reports/analysis_runs/gbdt_v6_phase4a_paired_operating_points.csv",
                "row_scores_path": "reports/analysis_runs/gbdt_v6_phase4a_paired_row_scores.csv",
                "bootstrap_path": "reports/analysis_runs/gbdt_v6_phase4a_paired_bootstrap.csv",
            },
            "report_path": "reports/gbdt_v6_phase4a_report_ko.md",
            "report_markdown_ko": report_text,
        },
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V6 Phase 4A paired external-regime detectors")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    payload = evaluate_phase4a(args.root)
    print(
        json.dumps(
            {
                "branch_count": payload["branch_count"],
                "strong_pass_count": payload["strong_pass_count"],
                "phase5_status": payload["phase5_status"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
